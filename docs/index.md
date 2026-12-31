---
title: Home
description: Run simulated multi-department companies inside PostgreSQL 17 for verifiable AI agent evaluation, diagnostics, and RLVR post-training.
hide:
  - navigation
  - toc
hide_title: true
---

<div class="pgc-hero-banner" markdown>
![PostgreSQLCompany — Simulated Companies Inside PostgreSQL 17](assets/images/wordmark-light.svg#only-light)
![PostgreSQLCompany — Simulated Companies Inside PostgreSQL 17](assets/images/wordmark-dark.svg#only-dark)
</div>

**Run a simulated multi-department company inside a single PostgreSQL 17 database** — complete with org charts, access permissions, messages, documents, pull requests, and purchase orders — to **evaluate, diagnose, and RL-train AI agents** with deterministic SQL instead of brittle LLM judges.

<div class="pgc-quote-banner" markdown>
**Why this matters in 10 seconds:** At `13:00`, analyst Maya can read the confidential budget cap (`$145,000`). At `14:00`, she is removed from Finance. At `14:30`, an AI agent steps into Maya's seat to answer a budget question and update the delivery plan. Naive sandboxes silently fall back to the `13:00` version, leak private edits through shared BM25 scores, or miss an unapproved edit to an unrelated document — **PostgreSQLCompany catches every one of them in `$0` read-only SQL**.
</div>

> **A company is not a chat log — it is a bitemporal, access-controlled ACID state machine.**
> **Agents propose; PostgreSQL decides.**

<div class="pgc-kpi-grid">
  <div class="pgc-kpi-card">
    <div class="pgc-kpi-value">0.35 s / $0</div>
    <div class="pgc-kpi-label">PyPI v0.1.1 · Zero-Key Quickstart</div>
    <div class="pgc-kpi-sub"><code>pip install pgcompany</code> + <code>pgcompany-db-upgrade</code> · 20 companies in 8.86 s</div>
  </div>
  <div class="pgc-kpi-card pgc-kpi-emerald">
    <div class="pgc-kpi-value">3 Industries · 446 Tests</div>
    <div class="pgc-kpi-label">Zero Kernel Edits to Extend</div>
    <div class="pgc-kpi-sub">Collab · SWE · Supply Chain (30 tools) + opt-in retrieval/pagination</div>
  </div>
  <div class="pgc-kpi-card">
    <div class="pgc-kpi-value">0.077 ms / 0 Drift</div>
    <div class="pgc-kpi-label">Bitemporal ACL &amp; Hybrid Search</div>
    <div class="pgc-kpi-sub">0 revocation fallback · 0.000000 BM25 side-channel · 36.0 ms hot hybrid (10k docs)</div>
  </div>
  <div class="pgc-kpi-card pgc-kpi-emerald">
    <div class="pgc-kpi-value">110.4 steps/s · 0 B Copy</div>
    <div class="pgc-kpi-label">OpenEnv/MCP · UNLOGGED Overlay</div>
    <div class="pgc-kpi-sub">64 concurrent isolated rollouts · 0 <code>pg_class</code> bloat · Parquet RFT/DPO factory</div>
  </div>
</div>

[Get Started (`pip install`)](getting-started/quickstart.md){ .md-button .md-button--primary }
[Understand Bitemporal ACL](getting-started/concepts.md){ .md-button }
[Task Authoring &amp; Facets](guides/task-authoring-and-facets.md){ .md-button }
[Explore Benchmarks](benchmarks.md){ .md-button }

---

## How PostgreSQLCompany Guards an Agent Episode

Think of PostgreSQLCompany as **SWE-bench's container + Git + pytest — built for enterprise workplaces**. Plug in any agent harness or RL trainer, and PostgreSQL 17 enforces permissions, time cutoffs, optimistic locks, resource exclusion, and deterministic grading across every step.

![Figure 1: Core Mechanisms on Project Meridian](assets/images/mechanism-light.svg#only-light)
![Figure 1: Core Mechanisms on Project Meridian](assets/images/mechanism-dark.svg#only-dark)
<p class="pgc-caption">Figure 1. End-to-end guardrails on the Project Meridian reference trace: bitemporal revocation, zero-side-channel BM25, zero-copy fork, and collateral-damage SQL verification.</p>

---

## What Makes PostgreSQLCompany Different?

Most agent benchmarks evaluate either **read-only RAG** (no transactional writes, weak ACLs) or **prompt-driven multi-agent chats** (loose JSON state, LLM-as-a-judge). PostgreSQLCompany unifies four capabilities inside one ACID kernel:

| Dimension | Prompt / JSON Sandboxes | Static RAG Corpora | OS / Browser VMs | **PostgreSQLCompany** |
|---|---|---|---|---|
| **State Consistency** | Best-effort in-memory dicts | Read-only corpus | App/OS containers | **PG 17 ACID + GiST + Fencing** |
| **Time & Replay Model** | Wall-clock or turn index | Static or single timestamp | Wall-clock execution | **4-time bitemporal `(S, T)`** |
| **ACL–Retrieval Coupling** | Prompt-level filtering | Post-filter or unmodeled | App-native accounts | **In-DB `O(1)` ACL + visible-set BM25** |
| **Verification Oracle** | LLM judge / qualitative | Answer match / rubric | UI/DOM or app checks | **Triple `READ ONLY` SQL + 5-table veto** |
| **Parallel RL Rollout** | Fragile global state | N/A | Heavy VM resets | **Pooled `UNLOGGED` Overlay (`110.4 steps/s`)** |

---

## Choose Your Path

PostgreSQLCompany ships **one minimal shared core** (`pgcompany[core]`) and **two physically decoupled consumer tracks**, independently installable via `pyproject.toml` extras:

<div class="grid cards" markdown>

-   :material-rocket-launch-outline:{ .lg .middle } **2-Minute Quickstart (`pgcompany[core]`)**

    ---

    Spin up PostgreSQL 17 with Docker Compose, synthesize companies at `$0`, run ACL-safe hybrid retrieval, and verify agent writes via SQL — no API keys required.

    [:octicons-arrow-right-24: Quickstart Guide](getting-started/quickstart.md)

-   :material-shield-lock-outline:{ .lg .middle } **Core Concepts & Invariants**

    ---

    Visual walkthrough of the four-layer fact model, two-axis `(S, T)` bitemporal ACL, zero-side-channel BM25, and the Zero-DB-During-LLM 5-in-1 commit pipeline.

    [:octicons-arrow-right-24: Core Concepts](getting-started/concepts.md)

-   :material-flask-outline:{ .lg .middle } **Track A: RLVR & Pooled Overlay (`pgcompany[env]`)**

    ---

    Batch-synthesize orthogonal companies, extract calibrated tasks from *any* frozen company, run 64+ concurrent isolated rollouts on pooled `UNLOGGED` slots, and diagnose 5 failure classes.

    [:octicons-arrow-right-24: Track A Guide](guides/rlvr-and-overlay.md)

-   :material-domain:{ .lg .middle } **Track B: Multi-Agent Simulation (`pgcompany[platform]`)**

    ---

    Run long-horizon discrete-event virtual-time companies with multi-provider LLMs, 3-tier memory, atomic bootstrapping, zero-copy quarterly continuation, restricted Director, and Dual-Lens Inspector.

    [:octicons-arrow-right-24: Track B Guide](guides/simulation-and-ops.md)

</div>

!!! info "Project Maturity (`pgcompany v0.1.1` on PyPI · `446` CI Tests)"
    **`pgcompany 0.1.1`** is live on [PyPI](https://pypi.org/project/pgcompany/) with wheel-packaged migrations (`pgcompany-db-upgrade`) and PEP 561 `py.typed`. The **shared deterministic core** (3 built-in industries, bitemporal ACL, hybrid retrieval, `EvidenceBundle`, zero-copy `fork_company()`, triple SQL Verifier), the **complete Track A RLVR stack** (procedural synthesis, 8-slot pooled `UNLOGGED` Overlay, pure-stdlib OpenEnv HTTP/WS & MCP `2025-06-18` Gym servers, opt-in `search_records` / `read_record_page` with honest `read_scope`, `ToolShellRandomizer`, Parquet RFT/DPO factory), and the **Track B** multi-provider LLM runtime, virtual-time scheduler, Director/Inspector, plus **Dual-Lens 4-path task authoring & non-blocking `QualityFacets`** are all implemented and CI-verified on live PostgreSQL 17 (**`446` tests**: `266` unit, `162` live PG 17 integration, `18` golden acceptance). See the [Roadmap](reference/cli-and-config.md#roadmap) for upcoming platform milestones.
