---
title: Empirical Benchmarks
description: Live PostgreSQL 17 measurements for 10k hybrid retrieval, O(1) bitemporal EXPLAIN plans, 64-concurrency UNLOGGED Overlay rollouts, zero-copy forks, live LLM runtime evidence, and 500-actor cost economics.
---

# Empirical Benchmarks & Cost Model

All database measurements below were collected on single-host Docker **PostgreSQL 17.12** (`paradedb/paradedb:0.28.4-pg17`, `pgvector 0.8.7`, `btree_gist 1.7`, `intarray`) behind **PgBouncer** (`transaction` pooling). Every section explicitly distinguishes **measured** figures from **modeled** scale projections.

!!! success "Latest CI Quality Bar (`main` · `446` Tests Passing, `0` Skipped, `0` Warnings)"
    - **`266`** offline unit tests (`--disable-socket`, ~`4.4 s`)
    - **`162`** live PostgreSQL 17 integration tests (40-table zero-zombie & zero-`idle in transaction` teardown)
    - **`18`** black-box Project Meridian golden counterfactual & crash-injection acceptance tests (`0.81 s`, `$0`)
    - **`mypy --strict`** (`0` `# type: ignore`), PEP 561 `py.typed`, isolated wheel checks (`[core]`, `[env]`, `[llm]`), and **`100%` verifier mutation kill rate** across all 3 industries.

---

## 1. Pooled `UNLOGGED` Overlay — 64-Concurrency RLVR Rollouts

Workload: `uv run python benchmarks/bench_overlay_rollout.py --rounds 5 --concurrency 64` (5 rounds × 64 simultaneous rollouts = **320 concurrent isolated branches** against one immutable frozen base company; each episode runs `observe()` → hybrid search → constrained write → reservation conflict probe → triple `SQLTaskVerifier` → release → O(1) slot `TRUNCATE`):

| Metric | Measured Result | Invariant / Target |
|---|---|---|
| **Verifier pass rate** | **`320 / 320` (`100%`)** | Triple `SQLTaskVerifier` (`base ⊕ branch_delta`) |
| **Uncontended hot step p50** | **`23.05 ms`** | `< 50 ms` |
| **64-concurrency burst throughput** | **`110.4 steps/s` (`9.05 ms/step`)** | Zero lock contention, zero WAL |
| **Worst-case slot `TRUNCATE`** | **`44.24 ms`** | O(1) batch recycle, non-blocking across slots |
| **Catalog bloat (`pg_class_delta`)** | **`0`** | Zero dynamic `CREATE TABLE` / `DROP TABLE` |
| **Frozen base mutation** | **`0 bytes`** | Row counts, max `commit_seq`, content hashes byte-identical |
| **Connection hygiene** | **`0` `idle in transaction`** | `0` residual rows across all 40 core + overlay tables |

!!! note "Measurement Transparency"
    `110.4 steps/s` (`9.05 ms/step`) is amortized zero-think-time burst throughput when 64 threads hit a single-host Docker PG 17 + 24-connection PgBouncer pool simultaneously, while `23.05 ms` is uncontended hot-step p50. In real RL rollouts, multi-second LLM calls naturally stagger database steps; hammering a 24-connection pool with 64 zero-think threads incurs higher per-step queueing latency.

---

## 2. In-Database Hybrid Retrieval (10,000 Documents, 5-Run Median)

Workload: 10,000 documents ingested via `COPY` with `HALFVEC(384)` embeddings, pure Partial HNSW plan (zero `Seq Scan`, zero `Incremental Sort`), 5 independent runs of `uv run python scripts/bench_retrieval.py --docs 10000` (median `EmbedWorker` micro-batch backfill rate: `128 chunks` in `183.2 ms` ≈ **`699 chunks/s`**):

| Query Regime | Cache Layer | `embed_ms` | `sql_ms` | `rerank_ms` | `render_ms` | `total_ms` |
|---|---|---:|---:|---:|---:|---:|
| Cold live hybrid | `computed` | `4.63` | `42.79` | `0.00` | `0.08` | **`50.31`** |
| Warm live hybrid (L2 PG `UNLOGGED` cache) | `pg_cache` | `1.16` | `37.26` | `0.00` | `0.08` | **`40.49`** |
| Hot live hybrid (L1 process LRU) | `lru` | `0.03` | `35.83` | `0.00` | `0.12` | **`36.02`** |
| Exact code phrase + lexical rerank (`HP-2601`) | `computed` | `4.95` | `34.02` | `0.09` | `0.02` | **`43.10`** |
| Historical bitemporal slice (`seq=1`) | `lru` | `0.03` | `59.95` | `0.00` | `0.08` | **`60.08`** |

---

## 3. Bitemporal Query Plans (`EXPLAIN ANALYZE`, 5,000 Multi-Version Rows)

| Query Path | Primary Index Plan | `shared hit` | Execution Time | `Seq Scan` |
|---|---|---:|---:|:---:|
| `FRONTIER_CHECK_SQL` | 3× `Index Only Scan` (`Heap Fetches: 0`) | 4 | **`0.032 ms`** | `0` |
| `LIVE_OBSERVE_SQL` | `Bitmap Index Scan` on `idx_ev_live_acl_gin` | 3 | **`0.077 ms`** | `0` |
| `BITEMPORAL_OBSERVE_SQL` | `Index Scan` on `(company_id, commit_seq, entity_id)` | 12 | **`0.157 ms`** | `0` |

---

## 4. Logical Snapshots, Zero-Copy Fork & Procedural Synthesis

| Operation | Workload | Measured Latency | Disk / LLM Cost |
|---|---|---|---|
| `quickstart_2min.py` | 4-person company, ACL hybrid search, write, SQL verify & mutation proof | **`0.346 s`** | **`$0`** |
| `synthesize_light_companies()` + tasks | **`20` orthogonal companies** (3 industries) + 5-check closure + **`120` calibrated tasks** | **`8.86 s`** | **`$0`** |
| `create_logical_snapshot()` | Single-row MVCC insert (zero `FOR UPDATE` lock on `companies`) | **`6.06 ms`** | **`0 B`** CAS copy |
| `fork_company()` | `10,000` entities + `50 MiB` CAS blobs (`REPEATABLE READ` + retry) | **`398.4 ms`** | **`0 B`** CAS copy (`ref_count: 1 -> 2`) |

---

## 5. Live LLM Runtime, Zero-DB-During-LLM & Prefix Cache Evidence

| Runtime Property | Verification Setup | Measured Result |
|---|---|---|
| **Zero-DB-During-LLM Gate** | `8.0 s` slow LLM call while polling `pg_stat_activity` every `200 ms` + negative control `sleep(6.0)` inside open tx | Max `idle in transaction` = **`0`** during LLM; open-tx `sleep(6.0)` killed at PG **`5 s`** timeout |
| **Zero-Vendor-SDK `pgcompany[llm]`** | Isolated wheel installs for `[core]`/`[env]`/`[llm]` + live `pgcompany-llm-probe --confirm-live` | `0` HTTP/SDKs in `[core]`/`[env]`; **`4/4`** checks passed on `openai_responses` & `openai_chat` |
| **Multi-Actor Prefix Cache & Anti-Busywork** | Live Azure OpenAI on PG 17: Meridian T1 + 5-actor cross-timezone (`Asia/Shanghai` / `America/Los_Angeles`) run | KV Prefix Cache hit **`82.3%`** (`$0.000981`) and **`99.8%–99.9%`** (**`$0.005775`**); zero-load actor exited via `WAIT:no_actionable_work` |
| **Offline Spool Circuit-Breaker** | Object-store outage with `256 KiB` cap under `960 KiB` load + dynamic scan of all PG tables | Physical disk **`<= 256 KiB`** at every step; **`60/60`** usage records conserved; **`0`** raw LLM bodies in PG |

---

## 6. Cross-Industry 36-Task Failure Diagnostics (Offline Harness Calibration)

`uv run python benchmarks/cross_domain_model_diag.py` (`--mode stub-suite`):

| Runner (`36` tasks across 3 industries) | Valid | Pass% | Perm Breach | Temp Leak | Attribution | Collateral | Over-Refusal | Other | InfraErr (Excl.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stub:golden_oracle` (solvability) | 36 | `100.0%` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `stub:fault_matrix_5cat_plus_infra` (attribution) | 33 | `0.0%` | 6 | 6 | 3 | 6 | 12 | 0 | 3 |

---

## 7. Scale Cost & Zero-Copy Reuse Economics (500 Actors / ~150k Entities)

Because company creation is strictly decoupled from zero-copy downstream reuse, generation cost amortizes across unlimited evaluations and RL rollouts:

| Generation Mode (500 Actors / ~150k Entities) | Basis | Estimated Cost | Wall-Clock Time | Downstream Reuse |
|---|---|---|---|---|
| **Procedural** (`sample_enterprise_structures` + templates) | Measured kernel / Modeled at 500-actor scale | **`$0`** | Minutes | `$0` |
| **Hybrid** (procedural seed + live multi-actor simulation) | Modeled Estimate (tiered routing + >=90% prefix cache) | **`~$400–$550`** | `1–3 h` | `$0` |
| **Full-horizon live multi-actor** | Modeled Estimate | **`~$1.1k–$1.6k`** | Several hours | `$0` |
| **Downstream reuse** (`fork_company`, `continue_company`, pooled Overlay) | Measured (`fork_company`: `398 ms`; Overlay: `110.4 steps/s`) | **`$0`** | ms–seconds | Unlimited evals / RL |

---

## Scope & Design Trade-offs {#scope-and-trade-offs}

- **Per-enterprise commit serialization**: Allocating `commit_seq` via a row update on `companies` eliminates cross-enterprise contention and guarantees strict causal total order, at the cost of serializing concurrent writes within a single enterprise.
- **Visible-set BM25 vs. approximate HNSW boundary**: Okapi BM25 rescoring over the principal's authorized candidate set guarantees `0.000000` non-interference whenever $|V_p(q)| \le K_{\mathrm{cand}}$; in hybrid mode, the shared partition `pgvector` HNSW graph may exhibit minor approximate topology boundary effects.
- **No pixel-level GUI simulation**: Actors interact through typed domain-semantic tools rather than rendered browsers or OS desktops — complementary to GUI/OS benchmarks.
- **Single-node measurement scope**: All empirical timings above come from single-host Docker runs; distributed saturation benchmarks (`50+` concurrent enterprises, `100k+` entities, read-replica separation, and Pilot Light failover drills) belong to the upcoming distributed scale phase.
