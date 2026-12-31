---
title: Track B — Simulation & Control Plane
description: Run long-horizon multi-agent companies with pgcompany[llm], discrete-event virtual time, 3-tier memory, atomic bootstrapping, zero-copy quarterly continuation, restricted Director, and Dual-Lens Inspector.
---

# Track B: Long-Horizon Simulation & Control Plane (`pgcompany[platform]`)

While Track A excels at high-throughput procedural sandboxes and RL rollouts, **Track B (`pgcompany[platform]`)** runs **rich, multi-quarter, multi-agent organizations** over the exact same PostgreSQL 17 kernel — and every frozen company it evolves can be handed straight to Track A for evaluation or RLVR training with zero conversion.

---

## 1. Zero-Vendor-SDK Multi-Provider LLM Layer (`pgcompany[llm]`)

Instead of locking into a single cloud SDK or dragging in heavy wrapper frameworks, `pgcompany[llm]` depends **only on `httpx`** and supports five native wire dialects:

| Dialect | Targets | Highlights |
|---|---|---|
| `openai_responses` | OpenAI / Azure Responses API | Multi-turn tool calls, reasoning effort, cached prompt telemetry |
| `openai_chat` | OpenAI / Azure / vLLM / Ollama / OpenRouter | Broad compatibility for frontier and local open-weight models |
| `anthropic_messages` | Anthropic Claude | Native system prefix caching & structured tool blocks |
| `openai_embeddings` | Embedding endpoints | Dynamic micro-batching shared with `EmbedWorker` |
| `rerank` | Rerank endpoints | Pluggable lexical / neural rerank middleware |

Built-in composable middleware enforces:

- **Fail-closed configuration**: Plaintext API keys in YAML are rejected at load time (environment variable references or Azure Entra ID only).
- **Hard per-company budget caps**: `CompanyBudgetGuardMiddleware` halts execution cleanly before exceeding configured USD or token ceilings.
- **Model pinning & 429 cooldown**: Shared `(provider, deployment)` jittered cooldown tracker + multi-hop fallback DAG + `pgcompany-llm-probe` 4-step protocol health CLI.

---

## 2. Virtual Time, Three-Phase `DecisionBarrier` & Real Work Supply

Organizations don't run on artificial round-robin chat turns — they run on **deadlines, schedules, timezones, and incoming work**:

- **`DiscreteEventScheduler`**: Pure discrete-event virtual clock that jumps across idle overnight/weekend gaps in **`0 ms`** while honoring every actor's real IANA timezone (`ZoneInfo` via `ActorLocalClock`).
- **Three-Phase `DecisionBarrier` (Zero-DB-During-LLM)**:
  1. **Phase 1 (Short Read Tx)**: Atomically claims due activations and builds read-only `ObservationEnvelope`s;
  2. **Phase 2 (`0` DB Connections)**: Invokes all parallel actor LLM calls concurrently without holding any database slot;
  3. **Phase 3 (Deterministic Commit)**: Commits proposals in strict causal order with pre-write conflict checks and receipt feedback.
- **Five-Layer Work Supply & Anti-Busywork**: Actors stay busy because of real obligations, recurring routines, inbound external arrivals (authored by external actors who have **zero internal visibility**), and peer collaborations. An actor with `load_ratio = 0.0` cleanly exits via `WAIT:no_actionable_work` instead of hallucinating fake chatter.
- **Three-Tier `actor_memories` & Prefix-Cache Context**: Separates immutable stable rules/profile prefixes from incremental turn tails — achieving **`82.3%`–`99.9%` KV Prefix Cache hit rates** on live multi-actor runs — with 5-point compaction fidelity and automatic `strict_revoke` invalidation when access is revoked.
- **Contention-Free Off-PG `log_segments`**: Raw transcripts stream to zstd-compressed segments with a `256 KiB` local Spool circuit-breaker — zero raw LLM bodies ever enter PostgreSQL tables or `DEBUG` logs.

---

## 3. Atomic Bootstrap & Zero-Copy Quarterly Continuation

- **5-Step Atomic `bootstrap_company()`**: Validates a typed `CompanyBootstrapSpec`, checks workload arithmetic before launch, and atomically writes `tick-0` state.
- **Zero-Copy `continue_company()`**: Extends any completed/frozen company into a new quarter (Q1 → Q2 → Q3) by forking from an immutable snapshot (`0 B` CAS copy), applying a `ContinuationDelta` (new hires, departures with atomic `@internal` revocation + `strict_revoke` memory purge, reassignments, new projects), carrying over unresolved `obligations`, and keeping parent quarter history **100% immutable and replayable**.

---

### Create and run a company (`main` only) {#create-company}

Install from the [source checkout](../getting-started/quickstart.md) and initialize PostgreSQL first. PyPI 0.1.1 includes the lower-level bootstrap and continuation APIs, but not the facade or `pgcompany-create`.

The [CLI](../reference/cli-and-config.md#pgcompany-create) has three modes: `light` synthesizes a small company, `bootstrap` creates initial state, and `simulate` also advances the clock. Supply explicit parameters or a validated YAML/JSON spec for the latter two modes. No natural-language setup or web console is required.

```bash
uv run pgcompany-create --mode simulate --days 2 --freeze-snapshot --json
```

The equivalent Python workflow uses a connection for creation and a **connection factory** for scheduling. With the default Compose settings:

```python
from psycopg_pool import ConnectionPool
from pgcompany.contracts import DatabaseConfig
from pgcompany.simulation.facade import create_company, run_company_simulation

with ConnectionPool(DatabaseConfig().pooled_dsn) as pool:
    with pool.connection() as conn:
        boot = create_company(conn, actors=4, days=2, seed="readme-demo")
    run = run_company_simulation(
        pool.connection, company_id=boot.company_id, freeze_snapshot=True
    )
    print(run.company_id, run.split_tag, run.frozen_snapshot)
```

Both paths persist a company. The default decider is deterministic and makes no model calls. A snapshot records a point in history; only `mark_finished=True` ends the simulation. The default `eval_holdout` split is excluded from training. Use a **separate** `train` company for training experiments.

## 4. Restricted Director & Dual-Lens Read-Only Inspector

To keep long-running simulations realistic without cheating on benchmarks, control-plane operations are strictly bounded:

### Restricted `Director` (`pgcompany.operations.director`)

- **Diagnose-only, never ghostwrite**: Runs pure `READ ONLY` 5-step blockage diagnostics (distinguishing healthy after-hours / single-approver `reasonable_wait` from genuine stalls).
- **Authorized stimuli only**: Can inject approved external work stimuli or adjust deadband/cooldown routing weights — **never** forge employee commits or fulfill obligations on an actor's behalf.
- **Immutable `control_interventions` audit**: Every intervention is logged with exact `commit_seq` and excluded from historical `fork_company()` slices before that point.
- **Hard Firewall (`R11-DIRECTOR-NO-EVAL-SECRETS`)**: Static full-graph BFS check guarantees the Director can never transitively import `evaluation/` or query `task_cases`.

### Dual-Lens Read-Only `Inspector` (`pgcompany.operations.inspector`)

Inspect any running or frozen PostgreSQL company through two cleanly separated lenses:

1. **Causal Audit Lens (`inspect_causal_timeline`)**: Operator-level global view of committed events, lineage, and interventions.
2. **Principal Slice Lens (`inspect_principal_slice`)**: Exact reproduction of what a specific employee saw at `(snapshot_seq, as_of)`.
3. **Deterministic Visibility Diff (`explain_visibility_gap`)**: Explains in pure read-only SQL *why* actor $p$ could not see entity $e$ at `(S, T)` — pinpointing revocation, future `available_at`, recursive sub-group removal, logical deletion, or departure with **zero LLM guesswork**.

```python
from pgcompany.operations import explain_visibility_gap, inspect_principal_slice

# Use the Meridian fixture's company and 14:30 UTC evaluation time.
gap = explain_visibility_gap(
    conn,
    company_id=company_id,
    principal_id="actor:maya",
    entity_id="doc:meridian_budget_cap",
    snapshot_seq=10,
    as_of=t_eval,
)
print(gap.reason, gap.explanation)
```

## 5. Is the company useful for evaluation? (`main` only) {#health}

After the Python example above, inspect the company **separately from the agent's score**:

```python
import psycopg
from pgcompany.evaluation.health_report import generate_company_health_report

with psycopg.connect(DatabaseConfig().pooled_dsn) as conn:
    report = generate_company_health_report(conn, company_id=run.company_id)
print(report.format_markdown())
```

`FiveDimHealthReport` keeps 20 metrics separate, with no composite score. Each metric identifies its population, time window, numerator, denominator, exclusions and instrument version.

| Dimension | Example check |
|---|---|
| Structure | Do reporting lines form a cycle? Are permissions and versions consistent? |
| Process causality | Is work blocked, or is the next approver off shift? |
| Behavioral realism | Are actors repeating actions without making progress? |
| Material usability | Are records substantive and do they change over time? |
| Task supply | How many independent evidence clusters support the verified tasks? |

Five additional RLVR indicators measure long documents, multiple versions or future records, revocations and departures, pending non-routine writes, and distractor density. All SQL reads share one read-only snapshot. Optional behavior classification runs **after** the transaction closes. Compare trends only across matching instrument versions; missing classifications are not negative labels.
