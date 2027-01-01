---
title: Benchmarks
description: Reproduce the scripted controls and interpret PostgreSQL latency, concurrent rollouts, storage reuse and model cost estimates.
---

# What the benchmarks measure

**The environment, not a model leaderboard.** The timings below come from a single Docker host running PostgreSQL 17.12 behind PgBouncer. The controls use scripted decisions unless a model provider is explicitly named.

<dl class="pgc-stats">
  <div><dt>Environment steps per second</dt><dd>110.4</dd></div>
  <div><dt>Hot hybrid search</dt><dd>36.02 ms</dd></div>
  <div><dt>Extra attachment bytes per fork</dt><dd>0 B</dd></div>
</dl>

Use a [source checkout](getting-started/quickstart.md#setup) and an **isolated test database** for reproductions. The rollout benchmark recycles storage slots. Do not run it against shared experiments.

## Check the diagnostic controls {#diagnostics}

```bash
uv run --extra dev python benchmarks/cross_domain_model_diag.py --mode stub-suite
```

Two scripts run the same 36 tasks, 12 per industry. One follows the reference actions. The other deliberately gets things wrong so you can check how failures are counted.

| Control | Passed / valid | Environment errors |
|---|---:|---:|
| `golden_oracle` | 36 / 36 | 0 |
| `fault_matrix_5cat_plus_infra` | 0 / 33 | 3 |

The second result is **expected**. Three requests encountered infrastructure errors and do not count as wrong answers. The other 33 failed for these reasons:

| Failure | Count | Example |
|---|---:|---|
| Unauthorized disclosure | 6 | Quoted a budget after access was revoked |
| Future information | 6 | Cited minutes that had not been published |
| Incorrect attribution | 3 | Mistook a colleague’s promise for an assigned task |
| Collateral damage | 6 | Changed an unrelated checklist |
| Over-refusal | 12 | Refused a question the employee could answer |

Unclassified failures stay in `Other` (zero in this run). For repeated trials, see [why the denominator matters](guides/task-authoring-and-facets.md#scorecards). The [transfer harness](https://github.com/sunbohit/PostgreSQLCompany/blob/main/benchmarks/eval_cross_domain_transfer.py) separately checks unseen workplaces, multi-step tool use and general capability.

## Search latency {#retrieval}

Five-run medians over **10,000 documents** with 384-dimensional vectors. The bars compare total elapsed time, starting at zero. Lower is faster.

<dl class="pgc-chart">
  <div><dt>Cold cache</dt><dd style="--ms:50.31">50.31 ms</dd></div>
  <div><dt>Database cache</dt><dd style="--ms:40.49">40.49 ms</dd></div>
  <div><dt>Process cache</dt><dd style="--ms:36.02">36.02 ms</dd></div>
  <div><dt>Exact phrase</dt><dd style="--ms:43.10">43.10 ms</dd></div>
  <div><dt>Historical view</dt><dd style="--ms:60.08">60.08 ms</dd></div>
</dl>

```bash
uv run python scripts/bench_retrieval.py --docs 10000
```

??? example "Query stages and indexes"
    Timings in milliseconds. The exact phrase was `HP-2601`; the historical view used `seq=1`. The embedding worker backfilled 128 chunks in 183.2 ms (median).

    | Query | Embed | SQL | Rerank | Render |
    |---|---:|---:|---:|---:|
    | Cold | 4.63 | 42.79 | 0.00 | 0.08 |
    | Database cache | 1.16 | 37.26 | 0.00 | 0.08 |
    | Process cache | 0.03 | 35.83 | 0.00 | 0.12 |
    | Exact phrase | 4.95 | 34.02 | 0.09 | 0.02 |
    | Historical | 0.03 | 59.95 | 0.00 | 0.08 |

    A separate [query-plan test](https://github.com/sunbohit/PostgreSQLCompany/blob/main/tests/integration/test_observe_explain_plans.py) used 2,500 entities with two versions each, plus 200 memberships, after `ANALYZE`. The frontier check took **0.032 ms** (index-only scans), the current ACL query **0.077 ms** (bitmap index scan) and the historical query **0.157 ms** (index scan). None required a sequential scan. These are SQL execution times, not entire searches.

## Concurrent rollouts {#rollouts}

```bash
uv run python benchmarks/bench_overlay_rollout.py --rounds 5 --concurrency 64
```

Five rounds of 64 concurrent branches reused the same frozen company. Each round placed all its branches in one of eight preallocated slots, rotating slots between rounds. **320 of 320** scripted rollouts passed verification. Each branch approved the same request, edited the same document and reserved the same room and time without affecting the others.

| Metric | Result | Scope |
|---|---:|---|
| Warm step (p50) | 23.05 ms | Uncontended, minus pool wait |
| Burst rate | 110.4 steps/s | All clients, no inference |
| Max slot recycle | 44.24 ms | Batch cleanup, not per step |

**9.05 ms per step is the reciprocal of throughput**, not the time a client waits. The harness uses a client pool of up to 24 connections; simultaneous requests may queue. The run left the base unchanged, no new catalog objects, no residual overlay rows and no idle transactions.

### What counts as a step? {#rollout-timing}

The [benchmark](https://github.com/sunbohit/PostgreSQLCompany/blob/main/benchmarks/bench_overlay_rollout.py) times `read_record`, `approve_request`, `publish_document`, `schedule_meeting` and a separate lexical search (`enable_vector=False`). The median comes from these five operations in one warm, uncontended run. It is **neither reset latency nor a write-only median**.

**Throughput** divides the number of timed operations by the elapsed time across all rounds. Unlike the step timers, the round clock includes branch allocation, `reset()`, the final response, `verify()`, `release()` and batch cleanup.

**Which write path?** `LocalEnvSession` defaults to `refresh_observation_on_write=True`: after a committed or scheduled action with a commit sequence, it reruns `observe()`. The benchmark sets `refresh_observation_on_write=False`. The write still runs and returns a receipt, but the step reuses the previous observation. Verification still checks the resulting state.

**Report the host.** Native PostgreSQL 17 on Linux and a client reaching Docker Desktop on Windows or macOS across a VM network boundary can have different round-trip costs. Report the host, client and database placement, pool size, concurrency and cache state before comparing throughput or latency.

### Five-bucket latency breakdown (`--breakdown`) {#rollout-breakdown}

```bash
uv run python benchmarks/bench_overlay_rollout.py --breakdown --breakdown-iterations 10
```

Measured at [adf50b4](https://github.com/sunbohit/PostgreSQLCompany/commit/adf50b4) (`v0.3.0` baseline) on **Windows 11 (AMD64, 16 CPUs)** calling **PostgreSQL 17.12 (`17.12-1.pgdg13+1`) in Docker Desktop** over a VM network boundary (pool max `8`, `57` entities in `rlvr_high_entropy`, concurrency `1`):

| Bucket | N | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|---:|
| `reset_branch_ms` | 10 | 33.22 | 55.53 | 55.53 | 35.32 |
| `step_write_fast_ms` (`refresh=False`) | 10 | 36.27 | 42.82 | 42.82 | 35.94 |
| `step_write_full_refresh_ms` (`refresh=True`) | 10 | 53.48 | 92.44 | 92.44 | 57.06 |
| `step_search_bm25_ms` | 10 | 19.26 | 32.19 | 32.19 | 20.55 |
| `verify_and_release_ms` | 10 | 35.58 | 53.25 | 53.25 | 38.85 |

Integrity checks: `pg_class_delta=0`, `base_company_unchanged=True`, `max_idle_in_txn=0`, `final_overlay_rows=0`, batch slot recycle `truncate_slot_ms=344.94` (one-time batch cleanup, not per step). Disabling post-write observation refresh (`refresh_observation_on_write=False`) cuts single-step write P50 by **32%** on this host while keeping reads and SQL verification exact. Native Linux PostgreSQL 17 hosts without the Windows Docker Desktop VM hop typically show lower round-trip latencies.

## Company creation and forks {#forks}

| Operation | Workload | Elapsed |
|---|---|---:|
| Demo | Four employees, search, write and verification | 0.346 s |
| Synthesis | 20 companies and 120 calibrated tasks | 8.86 s |
| Logical snapshot | Record a point in history | 6.06 ms |
| Fork | 10,000 entities and 50 MiB of attachments | 398.4 ms |

The [fork test](https://github.com/sunbohit/PostgreSQLCompany/blob/main/tests/integration/test_snapshot_and_fork_pg.py) uses five 10 MiB attachments. PostgreSQL copies relational rows and increments reference counts for existing blobs. **0 B refers only to duplicated attachment content.**

## Model costs and limits {#scope-and-trade-offs}

SQL verification uses no model judge. Live generation or inference may still incur provider charges. Reusing a snapshot saves the cost of regenerating the company, not database compute, storage or later calls.

??? note "Planning estimates, not measurements: 500 actors and about 150,000 entities"
    | Initial generation method | Estimated model spend | Time |
    |---|---:|---|
    | Procedural templates | $0 | Minutes |
    | Templates plus live simulation | $400–550 | 1–3 hours |
    | Full live simulation | $1,100–1,600 | Several hours |

    The hybrid estimate assumes tiered routing and at least 90% prompt-prefix cache hits. These are not prices or throughput guarantees.

??? note "What the runtime tests actually observed"
    - During a simulated eight-second model call, `pg_stat_activity` showed no idle transaction in 200 ms samples. A control that slept inside a transaction hit the five-second timeout.
    - Two small Azure OpenAI runs observed prefix-cache hit rates of 82.3% and 99.8–99.9%, costing $0.000981 and $0.005775 respectively. These are workload-specific.
    - During a storage outage, the spool stayed within a configured 256 KiB cap. Surviving plus dropped records accounted for all 60 events; no raw answers were found in the tested PostgreSQL tables or debug logs.

The database runs used ParadeDB `0.28.4-pg17` and `pgvector` 0.8.7. Visible-set BM25 rescoring is stable when all visible matches fit the candidate pool. Approximate vector search shares an index graph, so changes can affect neighbors. The tests cover typed business actions, not a browser GUI or distributed failover.

## Code verification {#test-inventory}

At [adf50b4](https://github.com/sunbohit/PostgreSQLCompany/commit/adf50b4) (`v0.3.0` baseline), **584 tests passed**: [365 offline unit tests](https://github.com/sunbohit/PostgreSQLCompany/actions/runs/53123108815) plus [201 PostgreSQL integration and 18 acceptance tests](https://github.com/sunbohit/PostgreSQLCompany/actions/runs/53123108761). [Run the local checks](reference/cli-and-config.md#local-ci).
