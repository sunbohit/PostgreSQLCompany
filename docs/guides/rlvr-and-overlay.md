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
- Every task is paired by single-factor counterfactuals (e.g., authorized vs. revoked ACL, early vs. post-release time cutoff) so blind guessing or always-refusing scores **`0%`** on paired checks.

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

# 2. Or scan ANY existing frozen PG company (e.g., evolved by Track B) in pure read-only SQL
#    to mine paired ACL, temporal-boundary, and constrained-write tasks automatically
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
- **O(1) slot recycling**: Once a batch finishes, `pgcompany_truncate_overlay_slot(slot_id)` reclaims all 12 leaf tables for that slot in **`<= 44.2 ms`** without blocking active rollouts on other slots (and refuses to truncate slots holding active branches).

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

!!! success "Measured 64-Concurrency SLA (5 Rounds × 64 = 320 Rollouts)"
    - **320 / 320** concurrent episodes passed triple `SQLTaskVerifier`
    - **110.4 steps/s** zero-think-time burst throughput (**`9.05 ms/step`** amortized) · **`23.05 ms`** uncontended hot step p50 *(in real RL rollouts, multi-second LLM calls naturally stagger DB queries; saturating a 24-connection pool with 64 zero-think threads incurs higher queueing latency)*
    - **`44.24 ms`** worst-case O(1) slot `TRUNCATE`
    - **`pg_class_delta = 0`** · **`0` bytes changed** on the frozen base company · **`0` `idle in transaction`**

---

## 3. Cross-Industry 5-Category Failure Diagnostics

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

---

## 4. What's Next on Track A

- **Thin OpenEnv / MCP Adapters**: Expose `LocalEnvSession` + `OverlayStoreAdapter` as drop-in OpenEnv Gym and MCP servers for `verl`, `TRL`, and external agent harnesses.
- **`TrajectoryRecord` Offline Factory**: Export verified episodes with `split_tag` anti-contamination guards into RFT and paired counterfactual DPO Parquet datasets, paired with `ToolShellRandomizer` so models learn organizational invariants rather than memorizing tool names.
