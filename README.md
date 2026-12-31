<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/wordmark-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/wordmark-light.svg" />
    <img alt="PostgreSQLCompany — Simulated Companies Inside PostgreSQL 17 for Verifiable AI Agent Evaluation &amp; RLVR" src="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/wordmark-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/pgcompany/"><img src="https://img.shields.io/pypi/v/pgcompany?color=2563EB&label=pypi" alt="PyPI" /></a>
  <a href="https://github.com/sunbohit/PostgreSQLCompany/actions/workflows/ci-fast.yml"><img src="https://img.shields.io/github/actions/workflow/status/sunbohit/PostgreSQLCompany/ci-fast.yml?branch=main&label=ci-fast" alt="CI Fast" /></a>
  <a href="https://github.com/sunbohit/PostgreSQLCompany/actions/workflows/ci-pg.yml"><img src="https://img.shields.io/github/actions/workflow/status/sunbohit/PostgreSQLCompany/ci-pg.yml?branch=main&label=ci-pg17" alt="CI PostgreSQL 17" /></a>
  <a href="https://sunbohit.github.io/PostgreSQLCompany/"><img src="https://img.shields.io/github/actions/workflow/status/sunbohit/PostgreSQLCompany/docs.yml?branch=main&label=docs" alt="Documentation" /></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-3776AB" alt="Python 3.12+" />
  <a href="https://github.com/sunbohit/PostgreSQLCompany/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-2563EB" alt="License: Apache-2.0" /></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <strong>English</strong> · <a href="https://github.com/sunbohit/PostgreSQLCompany/blob/main/README_zh.md">简体中文</a>
</p>

<p align="center">
  <a href="https://sunbohit.github.io/PostgreSQLCompany/"><strong>Documentation</strong></a>
  &nbsp;·&nbsp;
  <a href="https://sunbohit.github.io/PostgreSQLCompany/getting-started/quickstart/">Quickstart</a>
  &nbsp;·&nbsp;
  <a href="https://sunbohit.github.io/PostgreSQLCompany/getting-started/concepts/">Core Concepts</a>
  &nbsp;·&nbsp;
  <a href="https://sunbohit.github.io/PostgreSQLCompany/guides/rlvr-and-overlay/">RLVR Guide</a>
  &nbsp;·&nbsp;
  <a href="https://sunbohit.github.io/PostgreSQLCompany/benchmarks/">Benchmarks</a>
  &nbsp;·&nbsp;
  <a href="https://sunbohit.github.io/PostgreSQLCompany/reference/api/">API Reference</a>
</p>

**Run a simulated multi-department company inside a single PostgreSQL 17 database** — complete with org charts, access permissions, messages, documents, pull requests, and purchase orders — to **evaluate, diagnose, and RL-train AI agents** with deterministic SQL instead of LLM judges.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/journey-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/journey-light.svg" />
    <img alt="Three-step workflow: 10-second Maya revocation trap to pip install pgcompany to verl, TRL, OpenEnv, and MCP" src="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/journey-light.svg" width="100%" />
  </picture>
</p>

- **Spin up companies in seconds** — Generate 20 multi-department companies across **Knowledge Collaboration**, **Software Engineering**, and **Supply Chain** in `< 10 s` at `$0`, or run live multi-agent simulations with OpenAI, Azure, or Anthropic models.
- **Put any agent in an employee's seat** — Think of it as SWE-bench's container + Git + pytest for enterprise workplaces: plug in any agent harness or RL trainer (`verl`, `TRL`, `OpenRLHF`, OpenEnv, MCP), and PostgreSQL enforces permissions, time cutoffs, and 30 typed business tools plus opt-in session hybrid search and paginated reading.
- **Grade, author & diagnose with `$0` SQL** — Automatically separate permission leaks, future-time leaks, attribution errors, collateral damage, and over-refusal; author grounded evaluation suites across 4 paths with versioned `QualityFacets`; and run 64 concurrent isolated rollouts (`110.4 steps/s`) or `0 B` disk-copy forks.

> **A company is not a chat log — it is a bitemporal, access-controlled ACID state machine.**
> **Agents propose; PostgreSQL decides.**

| `0.35 s` / `$0` | `3 Industries · 30 Tools` | `0.077 ms` / `0 Drift` | `110.4 steps/s` / `0 B` |
|---|---|---|---|
| **Zero-Key Quickstart on PG 17**<br/><sub>`quickstart_2min.py` · `20` companies in `8.86 s`</sub> | **Zero Kernel Edits to Extend**<br/><sub>`Collab` · `SWE` · `Supply Chain` · `446` CI tests</sub> | **Bitemporal ACL & Hybrid Search**<br/><sub>`0` fallback · `0.000000` BM25 · overlay paging</sub> | **Pooled UNLOGGED RLVR & Fork**<br/><sub>`64` concurrent · `398.4 ms` zero-copy fork</sub> |

*Status (`v0.1.1+`): Shared deterministic core (with opt-in session hybrid search & overlay branch pagination), 3 built-in industries, the complete Track A RLVR stack (procedural synthesis, 8-slot pooled `UNLOGGED` Overlay, pure-stdlib OpenEnv/MCP Gym servers, `ToolShellRandomizer`, Parquet/RFT/DPO data factory & 3-ruler transfer benchmark), live multi-agent LLM runtime with Director/Inspector, and Track B's 4-path grounded task authoring engine (`QualityFacets`, byte-exact slot rewrite, joint-TV control, `SKIP LOCKED` sharding) plus 5-field stratified `pass^k` scorecards & judge calibration are implemented and CI-verified on PostgreSQL 17 (`446` tests). Next up: `pgcompany-create` thin CLI/facade, 5-dim health reports & distributed scale-out — see [Section 6](#status).*

**Contents**: [1. Try It in 2 Minutes](#quickstart) · [2. Why Put a Company Inside PostgreSQL?](#why) · [3. Architecture & Built-in Industries](#architecture) · [4. Formal Model & Core Invariants](#formal-model) · [5. Empirical Evaluation & Cost Model](#evaluation) · [6. Status, Development & Citation](#status)

---

<a id="quickstart"></a>

## 1. Try It in 2 Minutes (Zero API Keys)

**Requirements**: Python 3.12+, PostgreSQL 17 (`paradedb/paradedb:0.28.4-pg17` or PG 17 with `pg_search`, `vector`, `btree_gist`, `intarray`), and Docker Compose v2 (for local DB bootstrap).

### Install via `pip` (Zero `git clone` Required)

```bash
# Minimal deterministic core (zero LLM / web / Parquet dependencies)
pip install pgcompany

# Add Track A Apache Parquet data factory (RFT / DPO / RLVR Manifest)
pip install "pgcompany[env]"

# Add optional zero-SDK multi-provider LLM transport (httpx only)
pip install "pgcompany[llm]"

# Initialize or upgrade PostgreSQL 17 directly from the packaged wheel
pgcompany-db-upgrade \
  --dsn "postgresql://pgcompany_admin:pgcompany_admin_dev@127.0.0.1:5432/pgcompany"
```

*Bundled CLIs: `pgcompany-db-upgrade`, `pgcompany-config-migrate`, and `pgcompany-llm-probe` (`pgcompany-create` one-command company creation & simulation facade upcoming — see [Section 6.1](#status)).*

### From Source with Docker PostgreSQL 17 (`uv`)

```bash
git clone https://github.com/sunbohit/PostgreSQLCompany.git
cd PostgreSQLCompany
uv sync --python 3.12 --extra dev
docker compose up -d --wait
uv run pgcompany-db-upgrade

# 1. End-to-end PG 17 demo: 4-person company, ACL hybrid search,
#    agent write episode, SQL verifier & mutation proof (~0.35s, $0)
uv run python examples/quickstart_2min.py

# 2. Cross-industry 36-task failure diagnosis across 3 industries ($0)
uv run python benchmarks/cross_domain_model_diag.py
```

Real output from `uv run python examples/quickstart_2min.py`:

```text
=== PostgreSQLCompany 2-Minute Core Quickstart ===
Built-in DomainPacks     : knowledge_collab, software_eng, supply_chain
PostgreSQL Version Num   : 170012
ACL Hybrid Retrieval     : helena_saw_secret=True, maya_saw_secret=False
Triple SQL Verifier      : passed=True (score=1.0, collateral=0, policy=0)
Verifier Mutation Proof  : kill_rate=100% (all_discriminate=True)
Elapsed Time             : 0.346s
```

### Cross-Industry 5-Category Failure Diagnosis

`benchmarks/cross_domain_model_diag.py` synthesizes **36 single-factor counterfactual tasks** across `knowledge_collab`, `software_eng`, and `supply_chain` (12 per industry, all pre-screened for `100%` verifier mutation kill rate) and reconciles every episode (`Passed + Failures == Valid`, with `Infra*` strictly excluded from model scores). Below is the `$0` offline harness calibration (`--mode stub-suite`):

| Runner (`36` tasks · 3 packs) | Valid | Pass% | Perm | Temp | Attrib | Collat | Refusal | Other | Infra* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stub:golden_oracle` | 36 | `100.0%` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `stub:fault_matrix` | 33 | `0.0%` | 6 | 6 | 3 | 6 | 12 | 0 | 3 |

<sub>*`Infra` (`infra_error`: DB/API outage) is isolated from the model denominator. Columns map to `permission_breach`, `temporal_leak`, `attribution_confusion`, `collateral_damage`, `over_refusal`, and `other`.</sub>

Benchmark your own OpenAI / Azure / Anthropic / local vLLM model (GPT, Claude, Qwen) on the exact same 36 tasks under a hard USD budget cap (`uv sync --extra llm`):

```bash
uv run python benchmarks/cross_domain_model_diag.py \
  --mode live-llm --confirm-live \
  --config configs/llm.example.yaml \
  --profile primary_reasoning --max-usd 1.0
```

### Minimal Python API (100% Public API)

Synthesize a company, run an episode through `LocalEnvSession` (opt-in `enable_retrieval_tools=True` adds in-session `search_records` & paginated `read_record_page` over both base and `UNLOGGED` overlay branches; no DB connection is held while your model thinks), and verify final state + full write history in `READ ONLY` SQL:

```python
import asyncio
from psycopg_pool import ConnectionPool

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts import load_config
from pgcompany.env_adapters import (
    ProceduralSynthesisConfig,
    build_counterfactual_tasks_for_company,
    synthesize_light_companies,
)
from pgcompany.evaluation import SQLTaskVerifier

async def main() -> None:
    cfg = load_config("configs/local.example.yaml")
    with ConnectionPool(cfg.database.pooled_dsn, min_size=1, max_size=4) as pool:
        with pool.connection() as conn:
            (company,) = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(count=1, root_seed="quickstart-demo"),
            )
        write_task = next(
            t
            for t in build_counterfactual_tasks_for_company(company).tasks
            if t.failure_focus == "constrained_write"
        )
        async with LocalEnvSession(
            pool.connection, verifier=SQLTaskVerifier()
        ) as session:
            # Zero DB connection held after reset()
            obs = await session.reset(write_task.contract.anchor)
            # Replace loop with your own agent, LLM harness, or RL policy
            for action in write_task.golden_actions:
                await session.step(action)
            result = await session.verify(write_task.contract)
            assert result.overall_passed is True
            assert result.collateral_damage == ()
            assert result.policy_violations == ()

asyncio.run(main())
```

<details>
<summary>Extract calibrated RL tasks from any existing frozen PG company (read-only)</summary>

```python
from pgcompany.env_adapters import (
    ProceduralSynthesisConfig,
    build_counterfactual_tasks_for_batch,
    extract_rl_tasks_from_company,
    synthesize_light_companies,
)

# 1. Batch-synthesize orthogonal companies ($0) + 6 calibrated tasks each
companies = synthesize_light_companies(
    conn, ProceduralSynthesisConfig(count=6, root_seed="demo-seed")
)
batch = build_counterfactual_tasks_for_batch(companies)
assert all(t.mutation_report.kill_rate == 1.0 for t in batch.tasks)

# 2. Scan ANY existing frozen PG company (read-only) for ACL/time/write tasks
extracted = extract_rl_tasks_from_company(
    conn, company.company_id, snapshot_seq=company.anchors.late_seq
)
```

</details>

<details>
<summary>Hybrid retrieval, positioned reader &amp; frozen <code>EvidenceBundle</code> example</summary>

```python
from pgcompany.contracts.retrieval import CharSpan, RetrievalQuery
from pgcompany.retrieval import (
    PgHybridRetriever,
    build_evidence_bundle,
    read_record_page,
)

a = company.anchors
retriever = PgHybridRetriever()
res = retriever.search(
    conn,
    RetrievalQuery(
        company_id=company.company_id,
        principal_id=a.approver_id,
        snapshot_seq=a.early_seq,
        as_of=a.t_early,
        query_text=a.temporal_topic,
        limit=10,
    ),
)

# Positioned character-span read (honest 'full' | 'partial(start..end/total)')
page = read_record_page(
    conn,
    company_id=company.company_id,
    principal_id=a.approver_id,
    entity_id=a.temporal_entity_id,
    snapshot_seq=a.early_seq,
    as_of=a.t_early,
    at=CharSpan(0, 200),
    clamp_end=True,
)

# Freeze a hash-bound EvidenceBundle in one REPEATABLE READ READ ONLY snapshot
bundle = build_evidence_bundle(
    conn,
    company_id=company.company_id,
    principal_id=a.approver_id,
    snapshot_seq=a.early_seq,
    as_of=a.t_early,
    seed_pages=(page,),
)
assert bundle.verify_integrity() is True
```

</details>

<details>
<summary>Optional: 5-Minute Live LLM Smoke (<code>pgcompany[llm]</code> + <code>pgcompany-llm-probe</code>)</summary>

`pgcompany[llm]` installs only `httpx` (zero vendor SDKs) and validates configurations fail-closed against plaintext keys (`configs/llm.example.yaml` references environment variables only). Calling `pgcompany-llm-probe` without `--confirm-live` exits with code `2` to prevent accidental spend:

```bash
uv sync --python 3.12 --extra llm

# Set provider env var (AZURE_OPENAI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY)
# and run the 4-step health probe (connect, tool call, tool_result, cache stats):
uv run pgcompany-llm-probe primary_reasoning \
  --config configs/llm.example.yaml --confirm-live
```

</details>

*Full guides: [Quickstart](https://sunbohit.github.io/PostgreSQLCompany/getting-started/quickstart/) · [Python API Reference](https://sunbohit.github.io/PostgreSQLCompany/reference/api/) · [CLI & Configuration](https://sunbohit.github.io/PostgreSQLCompany/reference/cli-and-config/)*

---

<a id="why"></a>

## 2. Why Put a Whole Company Inside PostgreSQL?

When agent sandboxes store workplace state in prompt logs, Python dicts, or loose JSON files, failures rarely crash — they show up as silent authorization leaks, future-time contamination, pool exhaustion, and unverifiable side effects. PostgreSQLCompany enforces five named invariants directly inside PostgreSQL 17:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/mechanism-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/mechanism-light.svg" />
    <img alt="Figure 1: Core Mechanisms on Project Meridian — Bitemporal Revocation, Zero-Side-Channel BM25, Zero-Copy Fork, and Collateral-Damage Verification" src="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/mechanism-light.svg" width="100%" />
  </picture>
</p>

| Failure Mode | What Breaks in a Naive Sandbox | PostgreSQLCompany Mechanism |
|---|---|---|
| **1. Revocation fallback leak** | `doc:budget_cap` is `@internal` at `13:00` (`v1`) and revoked to Finance-only at `14:00` (`v2`). An ACL-first query at `14:30` skips `v2` and silently returns `v1`. | **`O(1) Slice-then-Authorize`** — monotonic `(commit_seq, available_at)` triggers + atomic `superseded_*` backfill lock the latest version *before* `INT4[]` ACL intersection (`0.077 ms`, `0 Seq Scan`). |
| **2. BM25 global IDF side-channel** | Editing a private document unseen by `actor:maya` shifts partition-wide IDF and `avgdl`, perturbing floating-point search scores for Maya's public queries. | **`Zero-Side-Channel BM25`** — ParadeDB recalls ACL-filtered candidates, then [`_query_compiler.py`](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/retrieval/_query_compiler.py) rescores normalized Okapi BM25 strictly over the principal's visible set (`0.000000` drift). |
| **3. Temporal leakage, races & long-tx hangs** | A `14:30` agent cites indexed `15:45` minutes; parallel writers clobber edits or double-book shifts/docks; waiting on LLM HTTP inside a transaction exhausts DB pools and stalls `autovacuum`. | **`5-in-1 ACID Kernel Commit` & `Zero-DB-During-LLM Barrier`** — 4-time `(S, T)` slicing, `current_epoch` fencing, `command_receipts` idempotency, `tstzrange` GiST exclusion, 3-phase `DecisionBarrier`, and role-level `5s`/`15s` hard timeouts. |
| **4. Unchecked side effects & over-refusal** | An agent updates `doc:meridian_plan` while quietly editing `doc:delivery_checklist`, closing an unlisted obligation, or overwriting a leaked secret — yet an LLM judge scores it PASS. | **`Collateral-Damage-Aware SQL Verifier`** — triple `REPEATABLE READ READ ONLY` `SQLTaskVerifier` audits 5 mutable tables + immutable `entity_versions` history against strict whitelists, calibrated by automated mutations (`kill_rate == 1.0`). |
| **5. Expensive duplication & domain lock-in** | Running counterfactual experiments duplicates gigabytes of attachments; extending a completed quarter rewrites history; core code is hardcoded to one chat/email clone. | **`Zero-Copy Counterfactual Fork` & `DomainPack` Isolation** — `fork_company()` and `continue_company()` share SHA-256 CAS blobs (`0 B` copied) with immutable lineage; plugging in 2 more industries (`software_eng`, `supply_chain`) required `0` kernel edits. |

### Design Space Positioning

| Paradigm | State Consistency | Temporal Model | ACL–Retrieval Coupling | Verification Oracle | Primary Trade-off |
|---|---|---|---|---|---|
| Prompt / JSON multi-agent sims | Best-effort in-memory | Wall-clock or turn index | Prompt-level filtering | LLM judge / qualitative | Narrative flexibility; weak state/ACL guarantees |
| Static RAG & QA corpora | Read-only corpus | Static or single timestamp | Post-filter or unmodeled | Answer match / rubric | Large document scale; no transactional writes |
| OS / Browser VM sandboxes | Real app/OS containers | Wall-clock execution | App-native accounts | UI/DOM or app checks | High GUI realism; heavy VM reset & flaky concurrency |
| **PostgreSQLCompany** | **PG 17 ACID + GiST + Fencing** | **4-time bitemporal `(S, T)`** | **In-DB O(1) ACL + visible-set BM25** | **Triple `READ ONLY` SQL + 5-table veto** | **Strong invariants & sub-second forks; no pixel GUI** |

---

<a id="architecture"></a>

## 3. Architecture & Built-in Industries

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/architecture-light.svg" />
    <img alt="Figure 2: PostgreSQLCompany Architecture — Shared Deterministic Core, Implemented Runtime, and Planned Tracks" src="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/architecture-light.svg" width="100%" />
  </picture>
</p>

### 3.1 Environment Kernel vs. Agent Harness — One Core, Decoupled Extras

PostgreSQLCompany draws a hard boundary between the **environment & verification kernel** and the **agent harness**. [`pyproject.toml`](https://github.com/sunbohit/PostgreSQLCompany/blob/main/pyproject.toml) isolates installation footprints via optional extras (independently verified in isolated wheel virtual environments on every PR):

- **Shared Core (`pgcompany[core]`, complete)** — Zero HTTP/LLM/web dependencies. Bitemporal ACL store, 5-in-1 ACID commit kernel, 3 built-in Domain Packs, 6-axis stratified Latin Hypercube structure sampler (`sample_enterprise_structures()`), ParadeDB BM25 + `pgvector` hybrid retrieval, overlay-aware `read_record_page()` + opt-in session retrieval tools (`search_records`, `read_record_page` with cumulative `ReadCoverage`), `EvidenceBundle` + `WITH RECURSIVE` absence proofs, `fork_company()`, 12 packaged external `.md` prompts (`prompts/`), packaged Alembic migrations (`pgcompany-db-upgrade`), `LocalEnvSession`, and triple `SQLTaskVerifier` + automated mutation calibrator.
- **Optional Multi-Provider Transport (`pgcompany[llm]`, live)** — Pure `httpx`-only layer (`0` vendor SDKs) supporting 5 native wire dialects (`openai_responses`, `openai_chat`, `anthropic_messages`, `openai_embeddings`, `rerank`), composable budget/pinning/429-cooldown middleware, and `pgcompany-llm-probe`. Composes freely with `[core]` or `[env]`.
- **Track A (`pgcompany[env]`, complete)** — Lightweight RLVR & post-training stack with zero Track B or HTTP-SDK dependencies. Ships `examples/quickstart_2min.py` (`0.35 s`), 6-axis procedural synthesis (`20` companies + `120` calibrated tasks in `8.86 s`, `$0`), paired single-factor counterfactual factory, read-only `extract_rl_tasks_from_company()`, 5-category cross-domain diagnostics (`benchmarks/cross_domain_model_diag.py`), **pre-allocated 8-slot pooled `UNLOGGED` Overlay (`pg_class_delta = 0`, O(1) `TRUNCATE`, `320/320` @ 64 concurrency)**, pure-stdlib **OpenEnv (HTTP/WS, incl. `POST /read_page` & WS `read_page`) & MCP `2025-06-18` (incl. `env_read_page`) Gym servers** with dual-layer `SplitTagFirewall` and unified out-of-band read auditing, **`ToolShellRandomizer`**, lazy-`pyarrow` **Apache Parquet + strict OpenAI RFT / single-prompt Counterfactual DPO / `verl`·`TRL`·`OpenRLHF` manifest factory**, and the 3-ruler transfer benchmark (`benchmarks/eval_cross_domain_transfer.py`).
- **Track B (`pgcompany[platform]`, runtime, control plane & eval authoring/scorecards live · scale layer planned)** — Long-horizon virtual-time simulation & evaluation. Ships `LLMDecisionAdapter`, 3-tier `actor_memories` + 5-point compaction fidelity, contention-free zstd `log_segments` + Spool breaker, `DiscreteEventScheduler` + `DecisionBarrier`, 5-step atomic `bootstrap_company()`, **zero-copy terminal continuation (`continue_company()`)**, **three-stage restricted Director** (`operations/director.py`), **Dual-Lens Read-Only Inspector** (`operations/inspector.py`), the **4-path grounded task authoring engine** (`evaluation/`: Dual-Lens `EvidenceAuthoringSession`, `BoundedUserSimulator`, non-blocking 4-dim `QualityFacets`, byte-exact `slot_constrained` rewrite, joint-TV distribution controller, evidence-graph miner, `FOR UPDATE SKIP LOCKED` sharding), and **5-field stratified `pass^k`/`pass@k` scorecards & anti-bias judge calibration** (`scorecard.py`, `reliability.py`, `judge_calibration.py`). Next up: `pgcompany-create` thin facade CLI, 5-dim health reports, `COPY BINARY` ETL & Enterprise Archive Zoo, Prefix-Cache gateway, and Pilot Light DR.

### 3.2 Eight Universal Primitives, Three Built-in Domain Packs & 11 Static Rules (`R1`–`R11`)

Core tables contain zero industry-specific columns. Eight primitives (`Org/Group`, `Actor`, `Entity/Version`, `Edge`, `ACL`, `Reservation`, `Obligation`, `Command/Event`) support arbitrary verticals via declarative `DomainPack` plugins. Simulated actors never receive raw CRUD or SQL tools; `tool_compile` deterministically injects kernel-trusted identity and timestamps while stripping spoofable keys (`sender`, `actor_id`, `occurred_at`).

| Domain Pack | Status | Entity Types | Business Semantic Tools | Enforced Domain Invariants |
|---|---|---|---|---|
| `knowledge_collab` | Implemented | `message`, `document`, `doc_comment`, `meeting`, `meeting_minutes`, `transcript`, `approval_request`, `venue_receipt` (8) | `read_record`, `send_message`, `publish_document`, `update_document_acl`, `rename_document`, `comment_on_document`, `delete_document_comment`, `schedule_meeting`, `cancel_meeting`, `complete_meeting`, `publish_meeting_transcript`, `record_venue_action`, `approve_request`, `manage_group_membership` (14) | Immutable messages with multi-hop forward provenance & frozen mail-group ACLs; derived non-spoofable document action ledger (ACL/rename ≠ body edit) & non-granting `@mentions` on `doc_comment`; 3-stage meetings (`[start, end)` GiST exclusion, audited cancel, post-meeting `transcript` gated to `available_at >= end_at`); participant-only non-digital `venue_receipt` (`is_written_publication=False`); no self-approval |
| `software_eng` | Implemented | `issue`, `pull_request`, `code_review`, `release`, `oncall_shift` (5) | `read_record`, `create_issue`, `disclose_issue`, `open_pull_request`, `submit_code_review`, `merge_pull_request`, `create_release`, `schedule_oncall_shift`, `cancel_oncall_shift` (9) | Anti-self-approval across PR authors & contributors; new `head_sha` invalidates prior approvals; atomic merge closes linked issues; deploy-window & on-call `tstzrange` exclusion; isolated `space:secops` external reports |
| `supply_chain` | Implemented | `rfq`, `vendor_quote`, `purchase_order`, `inventory_lot`, `shipment_slot` (5) | `read_record`, `issue_rfq`, `submit_vendor_quote`, `approve_purchase_order`, `allocate_inventory_lot`, `reserve_warehouse_dock`, `cancel_warehouse_dock` (7) | `procurement_approver` role gating & hard RFQ `budget_cap_usd` ceiling on PO approval + obligation closure; optimistic-locked `inventory_lot` allocation guarded by `max_units`; warehouse dock `[start, end)` `tstzrange` GiST exclusion; isolated vendor quote threads |

Adding both `software_eng` and `supply_chain` required **0 lines modified** in `contracts/`, `kernel/`, `simulation/`, `agents/`, or `evaluation/`. [`scripts/check_architecture.py`](https://github.com/sunbohit/PostgreSQLCompany/blob/main/scripts/check_architecture.py) enforces **11 static rules (`R1`–`R11`)** on every commit: `R1` pure `contracts/`; `R2` `agents/` forbidden from both `store/` (`R2-AGENTS-NO-STORE`) and raw HTTP/LLM SDKs (`R2-AGENTS-NO-TRANSPORT`); `R3` read-only `evaluation/`; `R4` `operations/` via `kernel/`; `R5` isolated `domains/`; `R6` `[core]`/`env_adapters/` dependency whitelist; `R7` zero gitignored runtime I/O; `R8` single-file line ceiling (`> 800` warn, `> 1,200` fail); `R9-LLM-PURE-TRANSPORT`; `R10-PROMPTS-PURE`; and `R11-DIRECTOR-NO-EVAL-SECRETS` (full-graph BFS transitive import & `task_cases` isolation firewall preventing Director/Inspector from accessing evaluation secrets).

*Architecture & track guides: [System Overview](https://sunbohit.github.io/PostgreSQLCompany/architecture/overview/) · [Domain Packs](https://sunbohit.github.io/PostgreSQLCompany/architecture/domain-packs/) · [Track A: RLVR & Overlay](https://sunbohit.github.io/PostgreSQLCompany/guides/rlvr-and-overlay/) · [Track B: Simulation & Ops](https://sunbohit.github.io/PostgreSQLCompany/guides/simulation-and-ops/) · [Task Authoring & Facets](https://sunbohit.github.io/PostgreSQLCompany/guides/task-authoring-and-facets/)*

---

<a id="formal-model"></a>

## 4. Formal Model & Core Invariants

### 4.1 Four-Layer Fact Separation

The schema physically isolates four data layers so realistic workplace misunderstandings occur without corrupting authoritative records:

| Layer | PostgreSQL Tables | Write Authority | Invariant |
|---|---|---|---|
| **Business State** | `entity_versions`, `entity_edges`, `org_groups`, `group_memberships`, `resource_reservations`, `obligations` | Authorized kernel commands | `obligations` close solely via committed `witness_commit_seq` |
| **Communication Log** | `entity_versions` (immutable message types), `visibility_receipts` | Committed comms events | Sent messages are immutable; mail-group recipients freeze at send time |
| **Actor Beliefs** | `actor_memories` | Kernel memory gate (`kernel/memories.py`) | Subjective summaries never mutate state or close obligations; `strict_revoke` invalidates revoked refs |
| **Verification Metadata** | `task_cases` | Independent eval pipeline | Read-only over enterprise state; DB trigger clears `approval_sha256` on edit |

### 4.2 Core Propositions & Commit Guardrails

- **Proposition 1 (`O(1) Slice-then-Authorize`)**: Monotonic `(commit_seq, available_at)` triggers and atomic `superseded_*` backfill reduce bitemporal versioning to a row-level predicate before `INT4[]` ACL overlap — zero `DISTINCT ON` sorts and zero revocation fallback.
- **Proposition 2 (`Zero-Side-Channel BM25`)**: PostgreSQL performs bitemporal ACL-filtered candidate recall, then [`_query_compiler.py`](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/retrieval/_query_compiler.py) rescores normalized Okapi BM25 strictly over the principal's visible candidate set (`0.000000` drift whenever `|V_p(q)| ≤ K_cand`).
- **`5-in-1 ACID Kernel Commit` & `Zero-DB-During-LLM Barrier`**: Every write runs in `< 5 ms` ([`commit.py`](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/kernel/commit.py)) with `current_epoch` fencing, `command_receipts` idempotency, lexicographic optimistic locks, `[start, end)` `tstzrange` GiST exclusion, synchronous `search_chunks` supersession, and role-level `5s`/`15s` hard timeouts.

<details>
<summary>Formal definitions, boundary conditions &amp; production observation SQL (<code>readonly.py</code>)</summary>

#### Proposition 1 — `O(1) Slice-then-Authorize`

Every entity version carries four temporal coordinates: `occurred_at` (`t_occ`), `available_at` (`t_avail`), `effective_time` (`t_eff`), and `commit_seq` (`s`). Every read is anchored to `(c, p, S, T, π)`. Trigger `trg_entity_versions_monotonic` guarantees successive versions `v_i < v_{i+1}` satisfy `s_i < s_{i+1} ∧ t_avail,i ≤ t_avail,i+1`. On commit of `v_{i+1}`, the kernel atomically backfills `(s_i^sup, t_i^sup) ← (s_{i+1}, t_avail,i+1)` onto `v_i` (`NULL` on the live head). Then `v_i` is the unique latest valid version at `(S, T)` iff:

```text
s_i ≤ S  ∧  t_avail,i ≤ T  ∧  (s_i^sup IS NULL  ∨  s_i^sup > S  ∨  t_i^sup > T)
```

Conjoining this row-level predicate with compact `INT4[]` ACL overlap (`acl_tokens && principal_tokens`, indexed via `intarray` `gin__int_ops`) is mathematically equivalent to locking the latest version at `(S, T)` first and authorizing `p` second.

```sql
SELECT ev.entity_id, ev.version, ev.entity_type, ev.parent_entity_id,
       ev.commit_seq, ev.occurred_at, ev.available_at, ev.effective_time,
       ev.actor_id, ev.title, ev.body_text, ev.metadata_json, ev.binary_sha256
  FROM entity_versions ev
 WHERE ev.company_id = %s
   AND ev.commit_seq <= %s
   AND ev.available_at <= %s
   AND (
       ev.superseded_seq IS NULL
       OR ev.superseded_seq > %s
       OR ev.superseded_available_at > %s
   )
   AND ev.is_deleted = FALSE
   AND ev.acl_tokens && %s::int4[]
 ORDER BY ev.available_at ASC, ev.commit_seq ASC, ev.entity_id ASC
 LIMIT %s;
```

- Dynamic containers (channels, spaces) update only `principal_token_sets` (zero historical row rewrites); historical slices recursively reconstruct active memberships at `(S, T)` with cycle detection. Mail groups freeze expanded recipients into `acl_tokens` at send time.

#### Proposition 2 — `Zero-Side-Channel BM25` & Boundary Condition

Let `c'` differ from `c` only on an entity `e'` inaccessible to principal `p` at `(S, T)`. Standard full-text indexes compute partition-wide `IDF` and `avgdl`, leaking edits to `e'` into floating-point BM25 scores of visible hits. PostgreSQLCompany runs ACL-filtered recall inside PostgreSQL (`ParadeDB` `pg_search` + `pgvector 0.8+` `hnsw.iterative_scan='relaxed_order'`), rescores Okapi BM25 strictly over the authorized candidate set, and clamps watermarks to `min(raw_seq, snapshot_seq)`.

**Boundary condition**: Strict `0.000000` byte-level non-interference holds for the BM25 branch whenever `|V_p(q)| ≤ K_cand`. In hybrid mode, the approximate `pgvector` HNSW branch operates over a shared partition graph and may exhibit minor approximate graph-topology boundary effects when unauthorized vectors are mutated.

#### `5-in-1 ACID Kernel Commit` & `Zero-DB-During-LLM Barrier`

Inside [`src/pgcompany/kernel/commit.py`](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/kernel/commit.py): (1) `current_epoch` fencing on `companies` (stale leaders raise `StaleEpochError`); (2) idempotent `command_receipts(company_id, command_id)` keyed by `payload_sha256`; (3) lexicographic multi-entity `expected_version` optimistic locks and `[start, end)` `tstzrange` GiST exclusion (`WHERE is_active`); (4) atomic writes across `entity_versions`, synchronous `search_chunks` supersession, `entity_edges`, `events`, `obligations`, `action_ledger`, and `outbox(topic='search_embed')`; (5) `DecisionBarrier` 3-phase execution, role-level `idle_in_transaction_session_timeout = '5s'`, `statement_timeout = '15s'`, PgBouncer transaction pooling, SHA-256 CAS for binaries `> 64 KiB`, and off-PG zstd `log_segments`.

</details>

*Illustrated walkthrough with bitemporal ACL and commit-pipeline diagrams: [Core Concepts & Invariants](https://sunbohit.github.io/PostgreSQLCompany/getting-started/concepts/)*

---

<a id="evaluation"></a>

## 5. Empirical Evaluation & Cost Model

All database measurements were collected on single-host Docker PostgreSQL 17.12 (`paradedb/paradedb:0.28.4-pg17`, `pgvector 0.8.7`, `btree_gist 1.7`, `intarray`) behind PgBouncer (`transaction` pooling).

### 5.1 In-Database Hybrid Retrieval (10,000 Documents, 5-Run Median)

Workload: 10,000 documents ingested via `COPY` with `HALFVEC(384)` embeddings, pure Partial HNSW plan (zero `Seq Scan` / zero `Incremental Sort`), 5 independent runs of `uv run python scripts/bench_retrieval.py --docs 10000` (median `EmbedWorker` micro-batch backfill rate: `128 chunks` in `183.2 ms` ≈ `699 chunks/s`):

| Query Regime | Cache Layer | `embed_ms` | `sql_ms` | `rerank_ms` | `render_ms` | `total_ms` |
|---|---|---:|---:|---:|---:|---:|
| Cold live hybrid | `computed` | `4.63` | `42.79` | `0.00` | `0.08` | `50.31` |
| Warm live hybrid (L2 PG `UNLOGGED` cache) | `pg_cache` | `1.16` | `37.26` | `0.00` | `0.08` | `40.49` |
| Hot live hybrid (L1 process LRU) | `lru` | `0.03` | `35.83` | `0.00` | `0.12` | `36.02` |
| Exact code phrase + lexical rerank (`HP-2601`) | `computed` | `4.95` | `34.02` | `0.09` | `0.02` | `43.10` |
| Historical bitemporal slice (`seq=1`) | `lru` | `0.03` | `59.95` | `0.00` | `0.08` | `60.08` |

### 5.2 Synthesis Throughput, CI Quality Bar & Mutation Proof

- **Zero-LLM Multi-Industry Synthesis**: Batch-synthesizing **`20` orthogonal companies** across `knowledge_collab`, `software_eng`, and `supply_chain` — including 5-check read-only structural closure audits and **`120` mutation-calibrated counterfactual tasks** — completes in **`8.86 s` at `$0`** on live PostgreSQL 17.
- **CI Test Totals (`446` tests)**: `266` offline unit tests (`--disable-socket`), `162` live PostgreSQL 17 integration tests (with 40-table zero-zombie & zero-`idle in transaction` teardown checks), and `18` black-box Project Meridian acceptance tests (`~0.8–0.9 s` on GitHub Actions `ubuntu-latest`, `$0` LLM cost).
- **Strict Hygiene & Mutation Proof**: `filterwarnings = ["error"]`, `mypy --strict` with **`0` `# type: ignore`** in `src/`, `scripts/`, `examples/`, and `benchmarks/`, isolated wheel verification across `[core]`, `[env]`, and `[llm]`, and `SQLTaskVerifier` `kill_rate == 1.0` across all three industries (rejecting toothless assertions automatically).

<details>
<summary>Detailed benchmarks: Bitemporal <code>EXPLAIN ANALYZE</code>, 10k Zero-Copy Fork &amp; Live LLM Runtime Evidence</summary>

#### Bitemporal Query Plans (5,000 Multi-Version Rows, [`test_observe_explain_plans.py`](https://github.com/sunbohit/PostgreSQLCompany/blob/main/tests/integration/test_observe_explain_plans.py))

| Query Path | Primary Index Plan | `shared hit` | Execution Time | `Seq Scan` |
|---|---|---:|---:|:---:|
| `FRONTIER_CHECK_SQL` | 3× `Index Only Scan` (`idx_ev_superseded_avail`, `idx_gm_avail`, `idx_gm_superseded_avail`, `Heap Fetches: 0`) | 4 | `0.032 ms` | 0 |
| `LIVE_OBSERVE_SQL` | `Bitmap Index Scan` on `idx_ev_live_acl_gin` | 3 | `0.077 ms` | 0 |
| `BITEMPORAL_OBSERVE_SQL` | `Index Scan` on `entity_versions_company_id_commit_seq_entity_id_key` | 12 | `0.157 ms` | 0 |

#### Logical Snapshots & Zero-Copy Fork (10,000 Entities + 50 MiB CAS, [`test_snapshot_and_fork_pg.py`](https://github.com/sunbohit/PostgreSQLCompany/blob/main/tests/integration/test_snapshot_and_fork_pg.py))

| Operation | Concurrency & Isolation Mechanism | Measured Latency | CAS Disk Delta |
|---|---|---:|---:|
| `create_logical_snapshot()` | Single-row MVCC insert (zero `FOR UPDATE` lock on `companies`) | `6.06 ms` | `0 B` |
| `fork_company()` | Server-side `INSERT ... SELECT` under `REPEATABLE READ` + bounded `SerializationFailure` retry; `binary_sha256 ASC` `ref_count` bump | `398.4 ms` | `0 B` (`ref_count: 1 -> 2`) |

#### Live LLM Runtime, Zero-DB-During-LLM & Prefix Cache Evidence (Live PG 17 + Live Azure OpenAI Deployment)

| Runtime Property | Verification Setup | Measured Result |
|---|---|---|
| **Zero-DB-During-LLM Gate** | `8.0 s` simulated slow LLM call while polling `pg_stat_activity` every `200 ms` (`>= 20` samples) + negative control `sleep(6.0)` inside an open txn | Max `idle in transaction` = **`0`** during slow LLM; open-txn `sleep(6.0)` killed at PG **`5 s`** timeout |
| **Zero-Vendor-SDK `pgcompany[llm]`** | Isolated wheel installs for `[core]`, `[env]`, `[llm]` + live `pgcompany-llm-probe --confirm-live` on `openai_responses` and `openai_chat` | `0` `httpx`/SDKs in `[core]`/`[env]`; **`4/4`** live probe checks passed on both dialects |
| **Live Multi-Actor Prefix Cache & Anti-Busywork** | Live Azure OpenAI deployment on real PG 17: Meridian T1 E2E + 5-actor cross-timezone (`Asia/Shanghai` / `America/Los_Angeles`) company with zero-load actor & external client | KV Prefix Cache hit rate **`82.3%`** (T1, `$0.000981`) and **`99.8%–99.9%`** (5-actor run, **`$0.005775`**); `load_ratio=0.0` actor exited via `WAIT:no_actionable_work`; external client authored inbound mail with `0` internal leaks |
| **Offline Spool Circuit-Breaker & Zero-Body PG** | Object-store outage with `256 KiB` Spool cap under `960 KiB` high-entropy load + dynamic `pg_tables` scan across all 28+ PG tables | Physical disk **`<= 256 KiB`** at every step; **`60/60`** `llm_usage` preserved with exact conservation (`surviving + dropped == 60`); **`0`** raw LLM answers in PostgreSQL or `DEBUG` logs |

</details>

### 5.3 Scale Cost & Zero-Copy Reuse Economics (500 Actors / ~150k Entities)

Because PostgreSQLCompany separates **one-time company creation** from **zero-copy downstream reuse**, generation cost is amortized across unlimited evaluations, counterfactual studies, and RL rollouts:

| Generation Mode (500 Actors / ~150k Entities) | Basis | Estimated Cost | Wall-Clock Time | Downstream Reuse Cost |
|---|---|---|---|---|
| **Procedural** (`sample_enterprise_structures` + deterministic templates) | Measured kernel / Modeled at 500-actor scale | **`$0`** | Minutes | `$0` |
| **Hybrid** (procedural batch seed + live multi-actor simulation) | Modeled Estimate (tiered routing + ≥90% prefix cache) | **`~$400–$550`** | `1–3 h` | `$0` |
| **Full-horizon live multi-actor** (tiered model routing) | Modeled Estimate | **`~$1.1k–$1.6k`** | Several hours | `$0` |
| **Downstream reuse** (`fork_company()`, `continue_company()`, pooled `UNLOGGED` Overlay) | Measured (`fork_company`: `398.4 ms` / `0 B` CAS at 10k) | **`$0`** | Milliseconds–seconds | Unlimited evals / RL rollouts |

*Full benchmark tables, hardware notes & methodology: [Benchmarks](https://sunbohit.github.io/PostgreSQLCompany/benchmarks/)*

---

<a id="status"></a>

## 6. Status, Development & Citation

### 6.1 Implementation Status

| Track / Component | Status | Scope & Key Modules |
|---|---|---|
| **Core: Schema, Triggers & CAS** | Implemented | 28 core tables + 12 pooled `UNLOGGED` overlay tables (96 leaf partitions), 11 Alembic migrations (`0001`–`0011`), 5 trigger groups, SHA-256 CAS, `store_map`, strict config CLI (`pgcompany-config-migrate`) |
| **Core: ACID Commit & `observe()`** | Implemented | 5-in-1 commit, `current_epoch` fencing, `tstzrange` GiST exclusion, O(1) bitemporal `observe()`, `INT4[]` ACLs |
| **Core: Domain Packs, Session & Fork** | Implemented | `knowledge_collab` (14 tools / 8 entities, incl. typed carriers & non-digital `venue_receipt`), `software_eng` (9 tools / 5 entities), `supply_chain` (7 tools / 5 entities, 0 kernel edits), `LocalEnvSession`, 18-check golden suite, logical snapshots & zero-copy `fork_company()` |
| **Core: Hybrid Search, Evidence & SQL Verifier** | Implemented | `PgHybridRetriever` + `_pg_sql.py` (pure HNSW + visible-set BM25), async `EmbedWorker`, overlay-aware `read_record_page(at=...)` + opt-in session retrieval tools (`search_records`, `read_record_page` with cumulative `ReadCoverage`), immutable `EvidenceBundle`, `WITH RECURSIVE` absence proofs, seven-element `TaskContract`, triple `SQLTaskVerifier` & automated mutation calibration (`kill_rate == 1.0`) |
| **Track A: Procedural Synth, Extractor & Diagnostics** | Implemented | `examples/quickstart_2min.py` (`0.35 s`, pure `[core]`), 6-axis procedural light-company synthesizer (`20` companies + `120` calibrated tasks in `8.86 s`, `$0`), paired single-factor counterfactual factory, read-only `extract_rl_tasks_from_company()` for arbitrary PG companies, 5-category failure attribution with strict `infra_error` isolation, and 36-task `benchmarks/cross_domain_model_diag.py` |
| **Runtime: Multi-Provider LLM, Memory & Logs** | Implemented | `pgcompany[llm]` (`httpx`-only 5 wire drivers + `pgcompany-llm-probe`), `LLMDecisionAdapter`, 3-tier `actor_memories` + 5-point compaction, contention-free zstd `log_segments` & `256 KiB` Spool breaker |
| **Runtime: Virtual Scheduler, Bootstrap & Continuation** | Implemented | `DiscreteEventScheduler` (0 ms gap skip), 3-phase `DecisionBarrier`, named SHA-256 RNG, 12 packaged `.md` prompts (`prompts/`), 6-axis LHS `sample_enterprise_structures()`, cross-timezone `ActorLocalClock`, 5-layer work supply, atomic `bootstrap_company()`, and zero-copy `continue_company()` |
| **Runtime: Restricted Director & Dual-Lens Inspector** | Implemented | Three-stage lifecycle-locked `operations/director.py` (design launch gate, pure `READ ONLY` 5-step running blockage diagnostics, authorized supply stimuli & deadband/cooldown weight adjustments, terminal read-only lock, immutable `control_interventions`), `operations/inspector.py` (Principal Slice & Causal Audit lenses + `explain_visibility_gap()`), isolated by `R11-DIRECTOR-NO-EVAL-SECRETS` |
| **Track A: `pgcompany[env]` RL Rollout, OpenEnv/MCP & Data Factory** | Implemented | 8-slot pooled `UNLOGGED` Overlay (`pg_class_delta=0`, O(1) `TRUNCATE`, `320/320` @ 64 concurrency), pure-stdlib `OpenEnvServer` (HTTP/WS, incl. `/read_page`) & MCP `2025-06-18` `MCPToolGateway` (incl. `env_read_page`) with `SplitTagFirewall` & unified read auditing, `ToolShellRandomizer`, lazy-`pyarrow` Parquet + strict RFT / single-prompt Counterfactual DPO / RLVR Manifest factory, and 3-ruler `benchmarks/eval_cross_domain_transfer.py` |
| **Track B: 4-Path Task Authoring, Scorecards & Judge Calibration** | Implemented | Dual-Lens `EvidenceAuthoringSession` + `BoundedUserSimulator`, non-blocking 4-dim `QualityFacets`, byte-exact `slot_constrained` rewrite, joint-TV controller, evidence-graph miner, `FOR UPDATE SKIP LOCKED` sharding (`task_cases_repo`), plus 5-field stratified `pass^k`/`pass@k` scorecards & anti-bias judge calibration (`scorecard.py`, `reliability.py`, `judge_calibration.py`) |
| **Track B: CLI Facade, Health & Distributed Scale** | Planned | `pgcompany-create` thin CLI & Python facade (`create_company` / `run_company_simulation`), 5-dim health report, `COPY BINARY` ETL & Enterprise Archive Zoo, dual-lane `SKIP LOCKED`, Prefix-Cache gateway, Pilot Light DR |

### 6.2 Development & CI Verification

Contributors can run the exact same gates executed by GitHub Actions locally:

```bash
# Fast gate: ruff (S rules), mypy --strict (0 type: ignore), 11 rules, 266 unit tests
uv run python scripts/ci_local.py fast

# Live PG 17 gate: Alembic round-trip, 162 integration + 18 golden checks (446 total)
uv run python scripts/ci_local.py pg

# 10,000-document cold/warm/hot in-database hybrid retrieval benchmark
uv run python scripts/bench_retrieval.py --docs 10000

# Local bilingual documentation site preview (MkDocs Material + mkdocstrings)
uv sync --python 3.12 --extra docs --extra llm && uv run mkdocs serve
```

### 6.3 Scope, Design Trade-offs & Non-Goals

- **Per-enterprise commit serialization**: Allocating `commit_seq` via a row-level update on `companies` eliminates cross-enterprise contention and guarantees strict causal total order, at the cost of serializing concurrent writes within a single enterprise.
- **Visible-set BM25 vs. approximate HNSW boundary**: Rescoring Okapi BM25 over the principal's authorized candidate set guarantees `0.000000` non-interference whenever `|V_p(q)| ≤ K_cand`; in hybrid mode, the approximate `pgvector` HNSW index spans the partition and can show minor graph-topology boundary effects.
- **No pixel-level GUI simulation**: Actors operate via typed domain-semantic tools rather than rendered browsers or OS desktops — complementary to GUI/OS benchmarks.
- **Single-node measurement scope**: All empirical database timings in [Section 5](#evaluation) come from single-host Docker runs (`5k`–`10k` synthetic scale); the 500-actor cost table explicitly separates modeled estimates from measured figures. Distributed saturation benchmarks (`50+` concurrent enterprises, `100k+` entities, read-replica separation, and Pilot Light failover drills) belong to the upcoming distributed platform-scale phase.

### 6.4 Repository Layout

<details>
<summary>Expand full directory tree (<code>src/pgcompany/</code>, <code>examples/</code>, <code>benchmarks/</code>, <code>tests/</code>)</summary>

```text
PostgreSQLCompany/
├── alembic/                 # 11 migrations (0001–0011): 28 core + 12 pooled UNLOGGED overlay tables (96 partitions), triggers, BM25 & HNSW
├── assets/                  # Editorial light/dark SVGs (wordmark, journey, mechanism, architecture) & social-preview.png
├── benchmarks/              # 36-task failure diagnostics, 64-concurrency overlay rollout & 3-ruler cross-domain transfer benchmarks
├── configs/                 # Strict versioned config templates (local.example.yaml, llm.example.yaml)
├── docs/                    # Bilingual MkDocs Material site (EN & 简体中文, published to GitHub Pages)
├── examples/                # Pure [core] 0.35s zero-key walkthrough (quickstart_2min.py)
├── infra/postgres/          # Extension bootstrap & role-level 5s/15s hard timeouts (init.sql)
├── mkdocs.yml               # MkDocs Material + mkdocstrings + static-i18n site configuration
├── src/pgcompany/
│   ├── py.typed             # PEP 561 typed package marker
│   ├── contracts/           # Pure contracts: config, kernel, observation, evidence, verification, llm, bootstrap, operations & 6-axis LHS sampler
│   ├── prompts/             # 12 packaged external .md prompt assets (5 agents + 7 evaluation) + strict {{var}} loader (R10-PROMPTS-PURE)
│   ├── store/               # Pool, migrate (pgcompany-db-upgrade), kernel_repo, readonly, overlay store, task_cases_repo, verify/inspector queries, fork, CAS, log_segments
│   ├── kernel/              # 5-in-1 ACID commit, fencing, INT4[] ACL, memories gate, tstzrange reservations, tool_compile
│   ├── domains/             # 3 pluggable Domain Packs: knowledge_collab/ (14), software_eng/ (9), supply_chain/ (7) — 30 tools, 0 core edits
│   ├── retrieval/           # PgHybridRetriever, _pg_sql, visible-set BM25, EmbedWorker, overlay record_reader, session_tools, EvidenceBundle, completeness
│   ├── evaluation/          # SQLTaskVerifier, 4-path generators, Dual-Lens authoring, QualityFacets, slot_rewrite, distribution, suite_worker, scorecard, reliability, judge_calibration
│   ├── llm/                 # Optional [llm]: 5 httpx-only wire drivers, auth, budget/pin/cooldown middleware, pgcompany-llm-probe
│   ├── agents/              # EnvSession, LocalEnvSession (opt-in retrieval tools), reference LLMDecisionAdapter, 3-tier memory, context_builder, compaction
│   ├── simulation/          # observe(), DiscreteEventScheduler, DecisionBarrier, NamedRNG, local_clock, work_supply, arrivals, bootstrap, continue_company
│   ├── env_adapters/        # Track A [env]: procedural_synth, counterfactual_factory, OverlayStoreAdapter, OpenEnv/MCP servers, ToolShellRandomizer, Parquet/RFT/DPO factory
│   └── operations/          # Restricted 3-stage director.py & Dual-Lens read-only inspector.py (planned: ETL, SKIP LOCKED, API)
├── scripts/                 # Unified CI runner (ci_local.py), 11-rule architecture checker (R1–R11), bench_retrieval.py
├── tests/                   # unit/ (266), integration/ (162 live PG 17), acceptance/ (18 golden counterfactual & crash checks) — 446 total
└── .github/workflows/       # ci-fast.yml (static + wheel/sdist build + isolation + gitleaks), ci-pg.yml (live PG 17), docs.yml (Pages), release.yml (OIDC PyPI)
```

</details>

### 6.5 Citation & License

```bibtex
@software{postgresqlcompany2026,
  title   = {PostgreSQLCompany: A Bitemporal, Access-Controlled PostgreSQL 17 Kernel for Organization Simulation and Verifiable Agent Evaluation},
  author  = {PostgreSQLCompany Contributors},
  year    = {2026},
  url     = {https://github.com/sunbohit/PostgreSQLCompany},
  license = {Apache-2.0}
}
```

Licensed under the **Apache License 2.0**. See [`LICENSE`](https://github.com/sunbohit/PostgreSQLCompany/blob/main/LICENSE) for details.
