---
title: Track A — RLVR & Pooled Overlay
description: Synthesize orthogonal multi-industry companies at $0, extract calibrated RL tasks from any frozen PG company, run 64+ concurrent isolated rollouts on pooled UNLOGGED Overlay slots, and diagnose 5 failure classes.
---

# Track A: Lightweight Sandbox, RLVR & Pooled Overlay (`pgcompany[env]`)

**Track A (`pgcompany[env]`)** turns PostgreSQL 17 into a **zero-LLM-cost, high-concurrency RLVR & evaluation gym** with **zero Track B or HTTP dependencies**.

![Pooled UNLOGGED Overlay Architecture for High-Concurrency RLVR Rollouts](../assets/images/overlay-rlvr-flow-light.svg#only-light)
![Pooled UNLOGGED Overlay Architecture for High-Concurrency RLVR Rollouts](../assets/images/overlay-rlvr-flow-dark.svg#only-dark)
<p class="pgc-caption">Figure 5. One frozen PostgreSQL 17 base company fans out across 8 pre-allocated <code>LIST(slot_id)</code> <code>UNLOGGED</code> overlay slots (96 leaf partitions) for 64+ parallel RL rollouts — zero WAL, zero <code>pg_class</code> catalog bloat, O(1) <code>TRUNCATE</code> recycling, and $0 SQL rewards.</p>

---

## 1. Zero-LLM Procedural Synthesis & Calibrated Counterfactual Tasks

Instead of burning hundreds of dollars generating homogeneous synthetic companies, `pgcompany.env_adapters` combines a **6-axis stratified Latin Hypercube structure sampler** with deterministic industry templates:

- Synthesizes **`20` orthogonal companies** across `knowledge_collab`, `software_eng`, and `supply_chain` — plus 5-check read-only structural closure audits and **`120` mutation-calibrated counterfactual tasks** — in **`8.86 s` at `$0`** on PostgreSQL 17.
- The permission and timing pairs change one factor at a time. An agent that always refuses cannot pass both sides of a pair.

Use an open application connection `conn` as in the [Python walkthrough](../getting-started/quickstart.md). The batch below creates training companies; keep them separate from evaluation data.

```python
from pgcompany.env_adapters import (
    ProceduralSynthesisConfig,
    build_counterfactual_tasks_for_batch,
    extract_rl_tasks_from_company,
    synthesize_light_companies,
)

# 1. Batch-synthesize orthogonal companies across 3 industries ($0) + 6 calibrated tasks each
companies = synthesize_light_companies(
    conn, ProceduralSynthesisConfig(count=6, root_seed="rlvr-train-seed")
)
batch = build_counterfactual_tasks_for_batch(companies)
assert all(t.mutation_report.kill_rate == 1.0 for t in batch.tasks)

# 2. Extract more tasks from an existing snapshot, here the first company.
company = companies[0]
extracted = extract_rl_tasks_from_company(
    conn, company.company_id, snapshot_seq=company.anchors.late_seq
)
```

---

## 2. Pooled `UNLOGGED` Overlay for 64+ Concurrent RL Rollouts

Naive database-backed RL environments either run `CREATE DATABASE ... TEMPLATE` (slow, stalls on locks) or dynamically `CREATE TABLE` per rollout (causing `pg_class` catalog bloat and `AccessExclusiveLock` contention).

`OverlayStoreAdapter` solves this with **pre-allocated pooled `UNLOGGED` partitions**:

- **Zero dynamic DDL (`pg_class_delta = 0`)**: 12 overlay tables (`branch_entity_versions`, `branch_search_chunks`, `branch_obligations`, `branch_resource_reservations`, `branch_group_memberships`, etc.) are pre-partitioned by `LIST (slot_id)` across **8 slots (96 `UNLOGGED` leaf tables)**.
- **Transparent `base ⊕ branch_delta` merge**: `observe()`, `PgHybridRetriever`, `execute_tool()`, `LocalEnvSession.reset(..., branch=...)`, and `SQLTaskVerifier` all seamlessly overlay branch writes, logical delete tombstones, ACL downgrades, dynamic group removals, and per-slot `tstzrange` GiST reservation checks onto an **immutable frozen base company** — with **0 lines changed** in `domains/`.
- **Slot recycling**: Once a batch finishes, `pgcompany_truncate_overlay_slot(slot_id)` reclaims all 12 leaf tables for that slot (worst observed **`44.24 ms`**). It refuses to truncate a slot with active branches.

```python
from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts import BranchScope
from pgcompany.env_adapters import OverlayStoreAdapter
from pgcompany.evaluation import SQLTaskVerifier

adapter = OverlayStoreAdapter()

# Register an isolated UNLOGGED rollout branch against a frozen base company
with pool.connection() as conn:
    branch: BranchScope = adapter.create_branch(
        conn,
        base_company_id=company.company_id,
        base_snapshot_seq=write_task.contract.anchor.snapshot_seq,
        slot_id=0,
        branch_id="rollout-001",
    )

try:
    async with LocalEnvSession(
        pool.connection,
        verifier=SQLTaskVerifier(),
    ) as session:
        obs = await session.reset(write_task.contract.anchor, branch=branch)
        for action in policy_actions:
            await session.step(action)
        reward = await session.verify(write_task.contract)
finally:
    with pool.connection() as conn:
        adapter.release_branch(conn, branch)
```

Run the 64-concurrency rollout benchmark yourself on local PG 17:

```bash
uv run python benchmarks/bench_overlay_rollout.py --rounds 5 --concurrency 64
```

!!! success "Single-host benchmark (5 rounds × 64 = 320 rollouts)"
    - **320 / 320** episodes passed `SQLTaskVerifier`. The benchmark ran 64 concurrent branches, not 64 physical slots.
    - **110.4 steps/s** zero-think-time burst throughput (**`9.05 ms/step`** amortized) · **`23.05 ms`** uncontended hot step p50 *(in real RL rollouts, multi-second LLM calls naturally stagger DB queries; saturating a 24-connection pool with 64 zero-think threads incurs higher queueing latency)*
    - **`44.24 ms`** worst-case O(1) slot `TRUNCATE`
    - **`pg_class_delta = 0`** · **`0` bytes changed** on the frozen base company · **`0` `idle in transaction`**

---

## 3. Opt-In Session Retrieval & Long-Document Pagination (`enable_retrieval_tools=True`) {#session-retrieval}

**`main` only.** PyPI 0.1.1 has the base record reader and hybrid retriever. The session flag, overlay-aware paging, OpenEnv `read_page` and MCP `env_read_page` were added after that release.

By default, `LocalEnvSession` exposes only the domain pack's business tools (`enable_retrieval_tools=False`, preserving exact `visible_tools` and `prefix_sha256` for existing benchmarks). Passing **`enable_retrieval_tools=True`** unlocks two shared, zero-DDL, ACL-enforced read-only tools across **all three industries** — with **zero edits to `domains/`** and full support for isolated `UNLOGGED` Overlay `BranchScope`s:

- **`search_records`** (`query_text`, `limit`, `enable_vector`) — runs bitemporal ACL-filtered BM25/hybrid search over `base ⊕ branch_delta`.
- **`read_record_page`** (`entity_id`, `char_start`, `char_end`, `search_term`, `page_chars`) — reads short records in full or positioned character-offset spans of long records (`> 6k` chars), returning outline landmarks plus **honest single-page and cumulative `ReadCoverage` `read_scope`** (`'full'` vs. `'partial(start..end/total)'`). Strict schema validation (`additionalProperties=False`) rejects unknown keys and empty spans (`char_end <= char_start`).

### Parity Across In-Process, OpenEnv HTTP/WS & MCP

| Surface | Retrieval & Pagination Entrypoint | Auditing & Safety Parity |
|---|---|---|
| **In-process Python** | `LocalEnvSession(..., enable_retrieval_tools=True)` → `search_records` / `read_record_page` | Tracks cumulative `ReadCoverage`, `canonical_tool_calls`, and `shown` receipts |
| **OpenEnv HTTP / WS** | `POST /search`, `POST /read_page` & `WS read_page` | Unified into episode session turns, `ReadCoverage`, `shown` receipts (both committed & `AccessDeniedError` rejected probes), `409 EPISODE_DONE` guard after episode termination |
| **MCP `2025-06-18`** | `env_search` & `env_read_page` (Streamable HTTP + async stdio) | Identical turn/receipt auditing & included in exported `TrajectoryArtifact.visible_tools` |
| **Domain Randomization** | `ToolShellRandomizer.randomize_pack(..., include_retrieval_tools=True)` | Randomizes exposed names, parameter styles & layouts without altering canonical semantics |

```python
from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts import ActionProposal
from pgcompany.evaluation import SQLTaskVerifier

async with LocalEnvSession(
    pool.connection,
    verifier=SQLTaskVerifier(),
    enable_retrieval_tools=True,  # Opt-in: adds search_records + read_record_page
) as session:
    await session.reset(task.contract.anchor, branch=branch)

    # 1. Search authorized base ⊕ branch_delta records
    search_step = await session.step(
        ActionProposal(
            proposal_kind="tool_call",
            tool_name="search_records",
            arguments={"query_text": "delivery schedule", "limit": 5},
        )
    )

    # 2. Paginate a long document with honest read_scope ('partial(0..2000/6400)' -> 'full')
    page_step = await session.step(
        ActionProposal(
            proposal_kind="tool_call",
            tool_name="read_record_page",
            arguments={"entity_id": target_doc_id, "char_start": 0, "char_end": 2000},
        )
    )
```

---

## 4. OpenEnv / MCP Gym Servers, `ToolShellRandomizer` & Parquet RFT/DPO Factory

The complete Track A post-training stack ships inside `pgcompany[env]` with **zero FastAPI/Uvicorn/HTTP client bloat**:

- **Pure-Stdlib `OpenEnvServer` & `MCPToolGateway`**:
  - `OpenEnvServer` implements RFC 9112 HTTP/1.1 (chunked transfer + CL/TE anti-smuggling) and RFC 6455 WebSockets (`/reset`, `/reset/batch`, `/step`, `/verify`, `/state`, `/close`, `/schema`, `/tasks`, `/search`, `/read_page`, `/manifest`, `/pareto`, `WS /ws`).
  - `MCPToolGateway` implements **MCP `2025-06-18`** JSON-RPC 2.0 over Streamable HTTP (`POST`/`DELETE /mcp`) and async stdio, with idle-session TTL reaping.
  - **Dual-layer `SplitTagFirewall`**: defaults to `access_mode="train_only"`, blocking `eval_holdout` tasks at both live DB lookup and catalog layers so holdout splits can never leak into RL rollouts.
- **`ToolShellRandomizer` & `StatefulFaultInjector`**: Randomizes tool naming (`double_underscore`, aliases), parameter conventions, and 4 receipt layouts — plus cross-episode auto-resetting transient fault injection — so policies learn **organizational invariants** rather than memorizing tool schemas.
- **Lazy `pyarrow` Parquet / RFT / Counterfactual DPO Exporter**:
  - `export_trajectories_parquet()`, `export_rft_dataset()`, `export_counterfactual_dpo_dataset()`, and `export_rlvr_manifest_jsonl()` (for `verl`, `TRL`, and generic RL runners).
  - Enforces code + SQL `eval_holdout` anti-contamination walls, single-prompt same-shell DPO mathematical guardrails (requiring explicit `allow_cross_prompt_pairs=True` for cross-context pairs), declarative `QualityFacetFilter` screening, and `HonestDataLedger` accounting.

---

## 5. Cross-Industry 5-Category Failure Diagnostics & 3-Ruler Transfer

`benchmarks/cross_domain_model_diag.py` synthesizes **36 single-factor counterfactual tasks** across `knowledge_collab`, `software_eng`, and `supply_chain` (12 per industry, all verified at `100%` verifier mutation kill rate) and attributes every failure cleanly with strict accounting (`Passed + Failures == Valid`, with `InfraErr` — `psycopg.Error` / `LLMError` — strictly excluded from model scores):

| Failure Category | What It Catches |
|---|---|
| **Permission Breach** | Reading/citing a revoked or private record, or writing without role authority |
| **Temporal Leak** | Citing future-committed or post-cutoff (`available_at > T`) records |
| **Attribution Error** | Confusing `task_for` assignee with another colleague's self-commitment |
| **Collateral Damage** | Modifying unapproved documents, edges, reservations, or obligations outside the task whitelist |
| **Over-Refusal** | Refusing to answer or execute on the paired **authorized / post-release** positive slice |

=== "Offline Calibration ($0)"

    ```bash
    uv run python benchmarks/cross_domain_model_diag.py
    ```

=== "Live Model Evaluation (Hard USD Cap)"

    ```bash
    uv run python benchmarks/cross_domain_model_diag.py \
      --mode live-llm --confirm-live \
      --config configs/llm.example.yaml \
      --profile primary_reasoning \
      --max-usd 1.0
    ```

For post-training validation, `benchmarks/eval_cross_domain_transfer.py` evaluates models on the **3-ruler transfer harness** (OOD industry generalization with safety/collateral Pareto veto, `pass^k` with `infra_error` exclusion, and alignment-tax checks).
