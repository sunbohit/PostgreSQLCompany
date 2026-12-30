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

- **5-Step Atomic `bootstrap_company()`**: Validates a strongly typed `CompanyBootstrapSpec` (which can be sampled via the 6-axis LHS `sample_enterprise_structures()` or compiled from natural language), verifies workload arithmetic before launch, and atomically writes `tick-0` state.
- **Zero-Copy `continue_company()`**: Extends any completed/frozen company into a new quarter (Q1 → Q2 → Q3) by forking from an immutable snapshot (`0 B` CAS copy), applying a `ContinuationDelta` (new hires, departures with atomic `@internal` revocation + `strict_revoke` memory purge, reassignments, new projects), carrying over unresolved `obligations`, and keeping parent quarter history **100% immutable and replayable**.

---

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

# Pure read-only SQL explanation of why Maya cannot see doc:budget_cap at (seq=10, 14:30)
gap = explain_visibility_gap(
    conn,
    company_id=company_id,
    principal_id="actor:maya",
    entity_id="doc:budget_cap",
    snapshot_seq=10,
    as_of=t_eval,
)
print(gap.reason, gap.explanation)
```
