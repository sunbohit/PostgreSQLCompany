---
title: System Overview
description: One minimal shared PostgreSQL 17 core serving two physically decoupled consumer tracks, built on 8 universal primitives, 11 static boundary rules, and tiered storage.
---

# System Architecture Overview

PostgreSQLCompany reconciles two competing needs — a **lightweight, embeddable RLVR / evaluation sandbox** and a **full-featured long-horizon multi-agent simulation platform** — through a **single shared deterministic core** serving **two physically decoupled consumer tracks**.

![Figure 2: PostgreSQLCompany Architecture — Shared Deterministic Core and Decoupled Tracks](../assets/images/architecture-light.svg#only-light)
![Figure 2: PostgreSQLCompany Architecture — Shared Deterministic Core and Decoupled Tracks](../assets/images/architecture-dark.svg#only-dark)
<p class="pgc-caption">Figure 4. Shared deterministic PostgreSQL 17 core with decoupled Track A (<code>pgcompany[env]</code>) and Track B (<code>pgcompany[llm]</code> + <code>pgcompany[platform]</code>). Frozen companies produced by Track B can be consumed read-only by Track A with zero code coupling.</p>

---

## 1. One Core × Two Decoupled Tracks

Every PR tests `pgcompany[core]`, `pgcompany[env]`, and `pgcompany[llm]` inside **isolated wheel virtual environments** to guarantee zero dependency leakage:

- **Shared Core (`pgcompany[core]`)** — Zero HTTP, LLM, or web dependencies. Contains the bitemporal ACL store, 5-in-1 ACID commit kernel, 3 built-in Domain Packs (`knowledge_collab`, `software_eng`, `supply_chain`), 6-axis Latin Hypercube structure sampler, ParadeDB BM25 + `pgvector` hybrid retrieval, positioned `read_record_page()`, hash-bound `EvidenceBundle`, `WITH RECURSIVE` absence proofs, zero-copy `fork_company()`, packaged external `.md` prompts, `LocalEnvSession`, and triple `SQLTaskVerifier` + automated mutation calibration.
- **Optional Multi-Provider Transport (`pgcompany[llm]`)** — Pure `httpx`-only transport (`0` vendor SDKs) supporting 5 native wire dialects (`openai_responses`, `openai_chat`, `anthropic_messages`, `openai_embeddings`, `rerank`), budget/pinning/429-cooldown middleware, and `pgcompany-llm-probe`. Composes freely with `[core]` or `[env]`.
- **Track A (`pgcompany[env]`)** — Complete lightweight RLVR & evaluation gym with **zero Track B or HTTP/web dependencies** (adds only lazy-loaded `pyarrow` for Parquet export). Ships the 6-axis procedural synthesizer (`20` companies + `120` calibrated tasks in `8.86 s` at `$0`), paired single-factor counterfactual factory, read-only `extract_rl_tasks_from_company()`, 5-category cross-domain diagnostics, **pre-allocated 8-slot pooled `UNLOGGED` Overlay** (96 leaf partitions, 64-concurrency verified), **pure-stdlib `OpenEnvServer` (HTTP/WS) & `MCPToolGateway` (`2025-06-18`)** with dual-layer `SplitTagFirewall`, opt-in `search_records` / `read_record_page` (`POST /read_page`, `env_read_page`, honest `read_scope`), **`ToolShellRandomizer`**, and the **Parquet / RFT / single-prompt counterfactual DPO exporter**.
- **Track B (`pgcompany[platform]`)** — Long-horizon virtual-time simulation & evaluation platform. Ships `LLMDecisionAdapter`, 3-tier `actor_memories` + 5-point compaction fidelity, contention-free zstd `log_segments` + Spool breaker, `DiscreteEventScheduler` (0 ms gap skip) + 3-phase `DecisionBarrier`, 5-step atomic `bootstrap_company()`, zero-copy quarterly `continue_company()`, restricted 3-stage `Director`, Dual-Lens Read-Only `Inspector` (`explain_visibility_gap()`), and **Dual-Lens 4-path grounded task authoring** (byte-level slot rewrites, marginal + pairwise joint TV control, non-blocking 4-dim `QualityFacets`, paired blind shortcut probes, and `FOR UPDATE SKIP LOCKED` worker sharding).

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

Every commit runs `scripts/check_architecture.py` (fail-closed AST + transitive import graph check) to prevent architectural drift:

| Rule | Enforced Invariant |
|---|---|
| **`R1-CONTRACTS-PURE`** | `contracts/` has zero dependencies on any other `pgcompany.*` package |
| **`R2-AGENTS-NO-STORE` & `NO-TRANSPORT`** | `agents/` can never import `store/` write interfaces or raw HTTP/LLM/web SDKs (`httpx`, `openai`, `anthropic`, `fastapi`) |
| **`R3-EVAL-READONLY`** | `evaluation/` can never import `kernel/` or non-readonly `store/` modules |
| **`R4-OPERATIONS-VIA-KERNEL`** | `operations/` cannot bypass `kernel/` to mutate business tables directly |
| **`R5-DOMAINS-ISOLATED`** | `domains/` may depend only on `contracts/`, `kernel/`, and its own pack |
| **`R6-PACKAGE-DECOUPLING`** | Core and Track A (`env_adapters/`) can never import Track B simulation/Director modules or web frameworks |
| **`R7-NO-GITIGNORED-IO`** | Tracked runtime code never reads local-only gitignored folders |
| **`R8-LINE-LIMIT` / `R8-LINE-WARN`** | Single-file ceiling: `> 800` lines warns (`R8-LINE-WARN`), `> 1,200` lines fails CI (`R8-LINE-LIMIT`) |
| **`R9-LLM-PURE-TRANSPORT`** | `llm/` depends only on `contracts/` and `httpx` |
| **`R10-PROMPTS-PURE`** | Packaged `.md` prompt loader (`prompts/`) has zero internal layer imports |
| **`R11-DIRECTOR-NO-EVAL-SECRETS`** | Full-graph BFS firewall preventing Director / Inspector from transitively importing `evaluation/` or querying `task_cases` |
