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

Five rounds of 64 concurrent branches reused the same frozen company across eight storage slots. **320 of 320** scripted rollouts passed verification. Each exercised observation, search, a write, a reservation conflict and cleanup.

| Measurement | Result | Interpretation |
|---|---:|---|
| Uncontended step, median | 23.05 ms | Latency of a single hot step |
| Burst throughput | 110.4 steps/s | Combined work across all clients without model inference |
| Slowest observed slot recycle | 44.24 ms | Batch cleanup, not a per-step cost |

**9.05 ms per step is the reciprocal of throughput**, not the time a client waits. The harness uses a client pool of up to 24 connections; simultaneous requests may queue. The run left the base unchanged, no new catalog objects, no residual overlay rows and no idle transactions.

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

At [a36b090](https://github.com/sunbohit/PostgreSQLCompany/commit/a36b090), **499 tests passed**: [307 offline unit tests](https://github.com/sunbohit/PostgreSQLCompany/actions/runs/52949326056) plus [174 PostgreSQL integration and 18 acceptance tests](https://github.com/sunbohit/PostgreSQLCompany/actions/runs/52949326000). This is a source revision, not a test count for PyPI 0.1.1. [Run the local checks](reference/cli-and-config.md#local-ci).
