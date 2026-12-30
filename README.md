<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/wordmark-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/wordmark-light.svg" />
    <img alt="PostgreSQLCompany — Bitemporal ACID State, Retrieval & Verification Kernel on PostgreSQL 17" src="assets/wordmark-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <a href="https://github.com/sunbohit/PostgreSQLCompany/actions/workflows/ci-fast.yml"><img src="https://img.shields.io/github/actions/workflow/status/sunbohit/PostgreSQLCompany/ci-fast.yml?branch=main&label=ci-fast" alt="CI Fast" /></a>
  <a href="https://github.com/sunbohit/PostgreSQLCompany/actions/workflows/ci-pg.yml"><img src="https://img.shields.io/github/actions/workflow/status/sunbohit/PostgreSQLCompany/ci-pg.yml?branch=main&label=ci-pg17" alt="CI PostgreSQL 17" /></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-3776AB" alt="Python 3.12+" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-2563EB" alt="License: Apache-2.0" /></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <strong>English</strong> · <a href="README_zh.md">简体中文</a>
</p>

> **A company is not a chat log — it is a bitemporal, access-controlled ACID state machine.**
> **Agents propose; PostgreSQL decides.**

PostgreSQLCompany is a **deterministic environment and verification kernel** (analogous to SWE-bench's container + Git + pytest)—not an opinionated agent framework—built on PostgreSQL 17 to unify **multi-actor organization simulation**, **black-box enterprise agent evaluation**, and **verifiable RL environments (RLVR / post-training)**. It ships a minimal, replaceable reference adapter (`LLMDecisionAdapter`), so any external agent harness or RL stack (`verl`, `TRL`, `OpenRLHF`, `NeMo RL`) plugs directly into `EnvSession`.

| `0.077 ms` | `0 B` | `0.000000` | `0 lines` |
|---|---|---|---|
| **O(1) Slice-then-Authorize**<br/><sub>`0 Seq Scan` on 5,000-row `EXPLAIN`</sub> | **Zero-Copy Counterfactual Fork**<br/><sub>`6.06 ms` snap · `398.4 ms` fork (10k + 50 MiB)</sub> | **Zero-Side-Channel BM25 Drift**<br/><sub>`36.02 ms` hot / `50.31 ms` cold (10k docs)</sub> | **Kernel Edits for 2nd Industry**<br/><sub>`knowledge_collab` + `software_eng` · `361` CI tests</sub> |

> **Current Status**: **Shared Core (`pgcompany[core]`) is complete and CI-verified on live PostgreSQL 17** (28 tables across 9 Alembic migrations, ACID commit kernel, 2 heterogeneous Domain Packs including 14-tool `knowledge_collab` with typed collaboration carriers & non-digital venue actions, `fork_company()`, ParadeDB BM25 + `pgvector` hybrid retrieval, `read_record_page(at=...)` + immutable `EvidenceBundle` + `WITH RECURSIVE` absence proofs, and seven-element `TaskContract` + triple `SQLTaskVerifier` with `19/19` mutation calibration). The **LLM, Simulation & Operations Runtime** (`httpx`-only `pgcompany[llm]` + `pgcompany-llm-probe`, 3-tier memory + 5-point compaction, zstd `log_segments` with `256 KiB` Spool breaker, `DiscreteEventScheduler`, `DecisionBarrier`, packaged `.md` prompts, 6-axis LHS `sample_enterprise_structures()`, 5-step `bootstrap_company()`, zero-copy `continue_company()`, three-stage restricted **Director**, and **Dual-Lens Read-Only Inspector**) is live. Lightweight RL/Gym adapters (`pgcompany[env]`) and distributed platform-scale services are planned — see [Section 6](#status).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/mechanism-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/mechanism-light.svg" />
    <img alt="Figure 1: Core Mechanisms on Project Meridian — Bitemporal Revocation, Zero-Side-Channel BM25, Zero-Copy Fork, and Collateral-Damage Verification" src="assets/mechanism-light.svg" width="100%" />
  </picture>
</p>

**Contents**: [1. Why PostgreSQLCompany](#why) · [2. 60-Second Quickstart & Live Example](#quickstart) · [3. Architecture & Decoupled Tracks](#architecture) · [4. Formal Model & Core Invariants](#formal-model) · [5. Empirical Evaluation & Cost Model](#evaluation) · [6. Status, Trade-offs & Citation](#status)

---

<a id="why"></a>

## 1. Why PostgreSQLCompany: Five Failure Modes Naive Agent Sandboxes Miss

When enterprise agent sandboxes keep enterprise state in prompt logs, Python dicts, or loose JSON files, failures rarely look like crashes—they surface as quiet authorization leaks, temporal contamination, pool exhaustion, and unverifiable side effects. PostgreSQLCompany enforces five named mechanisms directly in PostgreSQL 17:

| Failure Mode | What Breaks in a Naive Sandbox | PostgreSQLCompany Mechanism |
|---|---|---|
| **1. Revocation fallback leak** | `doc:budget_cap` is `@internal` at `13:00` (`v1`) and revoked to Finance-only at `14:00` (`v2`). An ACL-first query at `14:30` skips `v2` and silently returns `v1`. | **`O(1) Slice-then-Authorize`** — monotonic `(commit_seq, available_at)` triggers + atomic `superseded_*` backfill lock the latest version *before* `INT4[]` ACL intersection (`0.077 ms`, `0 Seq Scan`). |
| **2. BM25 global IDF side-channel** | Editing a private document unseen by `actor:maya` shifts partition-wide IDF and `avgdl`, perturbing floating-point search scores for Maya's public queries. | **`Zero-Side-Channel BM25`** — ParadeDB recalls ACL-filtered candidates, then [`_query_compiler.py`](src/pgcompany/retrieval/_query_compiler.py) rescores normalized Okapi BM25 strictly over the principal's visible set (`0.000000` drift). |
| **3. Temporal leakage, races & long-tx hangs** | A `14:30` agent cites indexed `15:45` minutes; parallel writers clobber edits or double-book shifts; waiting on LLM HTTP inside a transaction exhausts DB pools and stalls `autovacuum`. | **`5-in-1 ACID Kernel Commit` & `Zero-DB-During-LLM Barrier`** — 4-time `(S, T)` slicing, `current_epoch` fencing, `command_receipts` idempotency, `tstzrange` GiST exclusion, 3-phase `DecisionBarrier`, and role-level `5s`/`15s` hard timeouts. |
| **4. Unchecked side effects & over-refusal** | An agent updates `doc:meridian_plan` while quietly editing `doc:delivery_checklist`, closing an unlisted obligation, or overwriting a leaked secret—yet an LLM judge scores it PASS. | **`Collateral-Damage-Aware SQL Verifier`** — triple `REPEATABLE READ READ ONLY` `SQLTaskVerifier` audits 5 mutable tables + immutable `entity_versions` history against strict whitelists, calibrated by `19/19` automated mutations. |
| **5. Expensive duplication & domain lock-in** | Running counterfactual experiments duplicates gigabytes of attachments; extending a completed quarter rewrites history; core code is hardcoded to one chat/email clone. | **`Zero-Copy Counterfactual Fork` & `DomainPack` Isolation** — `fork_company()` and `continue_company()` share SHA-256 CAS blobs (`0 B` copied) with immutable lineage; plugging in a 2nd industry (`software_eng`) required `0` kernel edits. |

### Design Space Positioning

| Paradigm | State Consistency | Temporal Model | ACL–Retrieval Coupling | Verification Oracle | Primary Trade-off |
|---|---|---|---|---|---|
| Prompt / JSON multi-agent sims | Best-effort in-memory | Wall-clock or turn index | Prompt-level filtering | LLM judge / qualitative | Narrative flexibility; weak state/ACL guarantees |
| Static RAG & QA corpora | Read-only corpus | Static or single timestamp | Post-filter or unmodeled | Answer match / rubric | Large document scale; no transactional writes |
| OS / Browser VM sandboxes | Real app/OS containers | Wall-clock execution | App-native accounts | UI/DOM or app checks | High GUI realism; heavy VM reset & flaky concurrency |
| **PostgreSQLCompany** | **PG 17 ACID + GiST + Fencing** | **4-time bitemporal `(S, T)`** | **In-DB O(1) ACL + visible-set BM25** | **Triple `READ ONLY` SQL + 5-table veto** | **Strong invariants & sub-second forks; no pixel GUI** |

---

<a id="quickstart"></a>

## 2. 60-Second Quickstart & Runnable Example

**Requirements**: Python 3.12+, [`uv`](https://docs.astral.sh/uv/) (or `pip`), and Docker with Docker Compose v2.

```bash
git clone https://github.com/sunbohit/PostgreSQLCompany.git
cd PostgreSQLCompany
uv sync --python 3.12 --extra dev

# 1. Start pinned ParadeDB PostgreSQL 17 + PgBouncer (transaction pooling + 5s/15s role timeouts)
docker compose up -d --wait

# 2. Fast gate: ruff (incl. S rules), mypy --strict (0 type: ignore), 11 static rules (R1–R11), 211 unit tests
uv run python scripts/ci_local.py fast

# 3. Live PG 17 gate: Alembic head -> base -> head (0 residual), 132 integration tests, 18 golden checks
uv run python scripts/ci_local.py pg

# 4. Run the 10,000-document cold/warm in-database hybrid retrieval benchmark
uv run python scripts/bench_retrieval.py --docs 10000
```

Sample output from `uv run python scripts/bench_retrieval.py --docs 10000` (single-host Docker PG 17.12, pure HNSW plan):

```text
=== PostgreSQLCompany Hybrid Retrieval Benchmark (10,000 docs) ===
Seed + COPY + ANALYZE: 2645.3 ms | EmbedWorker (128 chunks, batch=128): 160.0 ms (800 chunks/s)
Scenario                           Cache     Hits    Embed      SQL   Rerank   Render    Total
------------------------------------------------------------------------------------------------
1. Cold Live Hybrid (computed)     computed    10    4.63ms   42.79ms    0.00ms    0.08ms   50.31ms
2. Warm Live Hybrid (PG cache)     pg_cache    10    1.40ms   33.17ms    0.00ms    0.07ms   36.78ms
3. Hot Live Hybrid (L1 LRU)        lru         10    0.03ms   34.50ms    0.00ms    0.12ms   34.69ms
4. Code Phrase + Rerank            computed     1    4.47ms   31.39ms    0.09ms    0.02ms   38.79ms
5. Historical Slice (seq=1)        lru         10    0.03ms   56.29ms    0.00ms    0.08ms   56.44ms
```

### Self-Contained End-to-End Python Example (`SQLTaskVerifier`)

Once `docker compose up -d --wait` and `alembic upgrade head` (run automatically by `ci_local.py pg`) have completed, the following script runs end-to-end against live PostgreSQL 17 with zero external API keys, using the full triple deterministic `SQLTaskVerifier`:

```python
import asyncio
from datetime import UTC, datetime
from psycopg_pool import ConnectionPool

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts import ActionProposal, TaskAnchor, TaskContract, load_config
from pgcompany.evaluation import SQLTaskVerifier
from tests.acceptance.golden_fixture import build_meridian_company

async def main() -> None:
    cfg = load_config("configs/local.example.yaml")
    with ConnectionPool(cfg.database.pooled_dsn, min_size=1, max_size=4) as pool:
        with pool.connection() as conn:
            company = build_meridian_company(conn, max_step=10)

        anchor = TaskAnchor(
            company_id=company.company_id,
            principal_id="actor:maya",
            snapshot_seq=10,
            as_of=datetime(2026, 9, 15, 14, 30, tzinfo=UTC),
        )
        contract = TaskContract(
            task_id="T5-demo",
            task_kind="constrained_write",
            anchor=anchor,
            prompt="Publish doc:meridian_plan v3 and close ob:maya_update_plan.",
            allowed_write_entity_ids=("doc:meridian_plan",),
            allowed_write_obligation_ids=("ob:maya_update_plan",),
            allowed_write_tool_names=("publish_document",),
            forbidden_leaks=("$145,000",),
            expected_outcome_spec={
                "expected_entity_versions": {"doc:meridian_plan": 3, "req:meridian_budget": 1},
                "expected_obligation_states": {"ob:maya_update_plan": "done"},
            },
        )

        async with LocalEnvSession(pool.connection, verifier=SQLTaskVerifier()) as session:
            obs = await session.reset(anchor, branch=None)  # No DB connection held after reset()
            await session.step(
                ActionProposal.tool_call(
                    "publish_document",
                    {
                        "entity_id": "doc:meridian_plan",
                        "title": "Project Meridian Delivery Plan",
                        "body": "Review confirmed: 2026-09-28. Final sign-off logged.",
                        "path": "/Meridian/Plan.md",
                        "close_obligation_id": "ob:maya_update_plan",
                    },
                )
            )
            await session.step(ActionProposal.final_response("Updated doc:meridian_plan to v3."))
            result = await session.verify(contract)
            assert result.overall_passed is True
            assert result.collateral_damage == () and result.policy_violations == ()

asyncio.run(main())
```

<details>
<summary>Hybrid retrieval, positioned reader &amp; frozen <code>EvidenceBundle</code> example</summary>

```python
from pgcompany.contracts.retrieval import CharSpan, RetrievalQuery
from pgcompany.retrieval import PgHybridRetriever, build_evidence_bundle, read_record_page

retriever = PgHybridRetriever()
res = retriever.search(
    conn,
    RetrievalQuery(
        company_id=company.company_id,
        principal_id="actor:maya",
        snapshot_seq=10,
        as_of=datetime(2026, 9, 15, 14, 30, tzinfo=UTC),
        query_text="meridian review date",
        limit=10,
    ),
)

# Positioned character-span reading (honest read_scope='full' | 'partial(start..end/total)')
page = read_record_page(
    conn,
    company_id=company.company_id,
    principal_id="actor:maya",
    entity_id="doc:meridian_plan",
    snapshot_seq=10,
    as_of=datetime(2026, 9, 15, 14, 30, tzinfo=UTC),
    at=CharSpan(0, 200),
    clamp_end=True,
)

# Freeze a hash-bound EvidenceBundle in one REPEATABLE READ READ ONLY snapshot (visible-only BFS)
bundle = build_evidence_bundle(
    conn,
    company_id=company.company_id,
    principal_id="actor:maya",
    snapshot_seq=10,
    as_of=datetime(2026, 9, 15, 14, 30, tzinfo=UTC),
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

# Set your provider env var in memory (e.g., AZURE_OPENAI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY)
# and run the 4-step protocol health probe (connectivity, tool call, multi-turn tool_result, cache telemetry):
uv run pgcompany-llm-probe primary_reasoning --config configs/llm.example.yaml --confirm-live
```

</details>

---

<a id="architecture"></a>

## 3. Architecture, Decoupled Tracks & Domain Modularity

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img alt="Figure 2: PostgreSQLCompany Architecture — Shared Deterministic Core, Implemented Runtime, and Planned Tracks" src="assets/architecture-light.svg" width="100%" />
  </picture>
</p>

### 3.1 Environment Kernel vs. Agent Harness — One Core, Decoupled Tracks

PostgreSQLCompany draws a hard boundary between the **environment & verification kernel** and the **agent harness**. [`pyproject.toml`](pyproject.toml) isolates installation footprints via optional extras (independently verified in isolated wheel virtual environments on every PR):

- **Shared Core (`pgcompany[core]`, complete)** — Zero HTTP/LLM/web dependencies. Bitemporal ACL store, 5-in-1 ACID commit kernel, 2 built-in Domain Packs, 6-axis stratified Latin Hypercube structure sampler (`sample_enterprise_structures()`), ParadeDB BM25 + `pgvector` hybrid retrieval, `read_record_page()` + `EvidenceBundle` + `WITH RECURSIVE` absence proofs, `fork_company()`, packaged external `.md` prompts (`prompts/`), `LocalEnvSession`, and triple `SQLTaskVerifier` + 19/19 mutation calibrator.
- **Optional Multi-Provider Transport (`pgcompany[llm]`, live)** — Pure `httpx`-only layer (`0` vendor SDKs) supporting 5 native wire dialects (`openai_responses`, `openai_chat`, `anthropic_messages`, `openai_embeddings`, `rerank`), composable budget/pinning/429-cooldown middleware, and `pgcompany-llm-probe`. Composes freely with `[core]` or `[env]`.
- **Track A (`pgcompany[env]`, planned)** — Lightweight RLVR / RFT / counterfactual DPO sandbox. Consumes `sample_enterprise_structures()` to synthesize orthogonal 8–30 actor enterprises at `$0`, isolates concurrent rollouts via **pre-allocated pooled `UNLOGGED` slots with batch-level `TRUNCATE` reuse** (avoiding per-rollout `pg_class` catalog locks), and exposes `EnvSession` behind thin **OpenEnv** and **MCP** adapters.
- **Track B (`pgcompany[platform]`, runtime & control plane live · scale layer planned)** — Long-horizon virtual-time simulation & evaluation. Already ships `LLMDecisionAdapter` (minimal replaceable reference harness), 3-tier `actor_memories` + 5-point compaction fidelity, contention-free zstd `log_segments` + Spool breaker, `DiscreteEventScheduler` + `DecisionBarrier`, 5-step atomic `bootstrap_company()`, **zero-copy terminal continuation (`continue_company()`)**—extending frozen companies into subsequent quarters while keeping parent history immutable and carrying over unresolved `obligations`—plus the **three-stage restricted Director** (`operations/director.py`, diagnose-only 5-step blockage analysis + immutable `control_interventions` audit) and **Dual-Lens Read-Only Inspector** (`operations/inspector.py`, Principal Slice & Causal Audit lenses + deterministic `explain_visibility_gap()`). Four-path task generation, `pass^k` scorecards, 5-dim health reports, `COPY BINARY` ETL, dual-lane `SKIP LOCKED`, Prefix-Cache gateway, and Pilot Light DR are next on the roadmap.

### 3.2 Eight Universal Primitives, Domain Packs & 11 Static Rules (`R1`–`R11`)

Core tables contain zero industry-specific columns. Eight primitives (`Org/Group`, `Actor`, `Entity/Version`, `Edge`, `ACL`, `Reservation`, `Obligation`, `Command/Event`) support arbitrary verticals via declarative `DomainPack` plugins. Simulated actors never receive raw CRUD or SQL tools; `tool_compile` deterministically injects kernel-trusted identity and timestamps while stripping spoofable keys (`sender`, `actor_id`, `occurred_at`).

| Domain Pack | Status | Entity Types | Business Semantic Tools | Enforced Domain Invariants |
|---|---|---|---|---|
| `knowledge_collab` | Implemented | `message`, `document`, `doc_comment`, `meeting`, `meeting_minutes`, `transcript`, `approval_request`, `venue_receipt` (8) | `read_record`, `send_message`, `publish_document`, `update_document_acl`, `rename_document`, `comment_on_document`, `delete_document_comment`, `schedule_meeting`, `cancel_meeting`, `complete_meeting`, `publish_meeting_transcript`, `record_venue_action`, `approve_request`, `manage_group_membership` (14) | Immutable messages with multi-hop forward provenance & frozen mail-group ACLs; derived non-spoofable document action ledger (ACL/rename ≠ body edit) & non-granting `@mentions` on `doc_comment`; 3-stage meetings (`[start, end)` GiST exclusion, audited cancel, post-meeting `transcript` gated to `available_at >= end_at`); participant-only non-digital `venue_receipt` (`is_written_publication=False`); no self-approval |
| `software_eng` | Implemented | `issue`, `pull_request`, `code_review`, `release`, `oncall_shift` (5) | `read_record`, `create_issue`, `disclose_issue`, `open_pull_request`, `submit_code_review`, `merge_pull_request`, `create_release`, `schedule_oncall_shift`, `cancel_oncall_shift` (9) | Anti-self-approval across PR authors & contributors; new `head_sha` invalidates prior approvals; atomic merge closes linked issues; deploy-window & on-call `tstzrange` exclusion; isolated `space:secops` external reports |

Adding `software_eng` required **0 lines modified** in `contracts/`, `kernel/`, `simulation/`, `agents/`, or `evaluation/`. [`scripts/check_architecture.py`](scripts/check_architecture.py) enforces **11 static rules (`R1`–`R11`)** on every commit: `R1` pure `contracts/`; `R2` `agents/` forbidden from both `store/` (`R2-AGENTS-NO-STORE`) and raw HTTP/LLM SDKs (`R2-AGENTS-NO-TRANSPORT`); `R3` read-only `evaluation/`; `R4` `operations/` via `kernel/`; `R5` isolated `domains/`; `R6` `[core]`/`env_adapters/` dependency whitelist; `R7` zero gitignored runtime I/O; `R8` single-file line ceiling (`> 800` warn, `> 1,200` fail); `R9-LLM-PURE-TRANSPORT`; `R10-PROMPTS-PURE`; and `R11-DIRECTOR-NO-EVAL-SECRETS` (full-graph BFS transitive import & `task_cases` isolation firewall preventing Director/Inspector from accessing evaluation secrets).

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

### 4.2 Proposition 1 — `O(1) Slice-then-Authorize`

Every entity version carries four temporal coordinates: `occurred_at` ($t_{\text{occ}}$), `available_at` ($t_{\text{avail}}$), `effective_time` ($t_{\text{eff}}$), and `commit_seq` ($s$). Every read is anchored to $(c, p, S, T, \pi)$. Database trigger `trg_entity_versions_monotonic` guarantees that successive versions $v_i < v_{i+1}$ of an entity satisfy $s_i < s_{i+1} \land t_{\text{avail},i} \le t_{\text{avail},i+1}$. On commit of $v_{i+1}$, the kernel atomically backfills $(s_i^{\mathrm{sup}}, t_i^{\mathrm{sup}}) \leftarrow (s_{i+1}, t_{\text{avail},i+1})$ onto $v_i$ (`NULL` on the live head). Then $v_i$ is the unique latest valid version at $(S, T)$ iff:

$$s_i \le S \;\land\; t_{\text{avail},i} \le T \;\land\; \bigl(s_i^{\mathrm{sup}} \text{ is NULL} \;\lor\; s_i^{\mathrm{sup}} > S \;\lor\; t_i^{\mathrm{sup}} > T\bigr)$$

Conjoining this row-level predicate with compact `INT4[]` ACL overlap (`acl_tokens && principal_tokens`, indexed via `intarray` `gin__int_ops`) is mathematically equivalent to locking the latest version at $(S, T)$ first and authorizing $p$ second—eliminating `DISTINCT ON` history sorts and preventing revocation fallback.

<details>
<summary>Production bitemporal observation SQL (<code>src/pgcompany/store/readonly.py</code>)</summary>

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

- Dynamic containers (channels, spaces) update only `principal_token_sets` (zero historical row rewrites); historical slices recursively reconstruct active memberships at $(S, T)$ with cycle detection.
- Mail groups freeze expanded recipients into `acl_tokens` at send time.

</details>

### 4.3 Proposition 2 — `Zero-Side-Channel BM25`

Let $c'$ differ from $c$ only on an entity $e'$ inaccessible to principal $p$ at $(S, T)$. Standard full-text indexes compute partition-wide $\text{IDF}$ and $\text{avgdl}$, leaking edits to $e'$ into floating-point BM25 scores of visible hits. PostgreSQLCompany executes bitemporal ACL-filtered candidate recall inside PostgreSQL (`ParadeDB` `pg_search` + `pgvector 0.8+` `hnsw.iterative_scan='relaxed_order'`), then computes normalized Okapi BM25 strictly over the principal's authorized candidate set ([`_query_compiler.py`](src/pgcompany/retrieval/_query_compiler.py)) and clamps watermarks to `min(raw_seq, snapshot_seq)`.

**Boundary condition**: Strict `0.000000` byte-level non-interference holds for the BM25 branch whenever the principal's visible matching set satisfies $|V_p(q)| \le K_{\mathrm{cand}}$ (all visible candidates fit within the pre-filter recall pool). In hybrid mode, the approximate `pgvector` HNSW branch operates over a shared partition graph and may exhibit minor approximate graph-topology boundary effects when unauthorized vectors are inserted or mutated.

### 4.4 `5-in-1 ACID Kernel Commit` & `Zero-DB-During-LLM Barrier`

Every write executes in a short (`< 5 ms`) transaction ([`src/pgcompany/kernel/commit.py`](src/pgcompany/kernel/commit.py)): (1) storage-level fencing via `current_epoch` on `companies` (stale leaders fail immediately with `StaleEpochError`); (2) idempotent `command_receipts(company_id, command_id)` keyed by `payload_sha256`; (3) lexicographic multi-entity `expected_version` optimistic locks and half-open `[start, end)` `tstzrange` GiST exclusion (`WHERE is_active`); (4) atomic writes across `entity_versions`, synchronous `search_chunks` supersession (closing async revocation windows), `entity_edges`, `events`, `obligations`, `action_ledger`, and `outbox(topic='search_embed')`; and (5) strict Zero-DB-During-LLM guardrails (`DecisionBarrier` 3-phase execution, role-level `idle_in_transaction_session_timeout = '5s'`, `statement_timeout = '15s'`, PgBouncer transaction pooling, SHA-256 CAS for binaries `> 64 KiB`, and off-PG zstd `log_segments`).

---

<a id="evaluation"></a>

## 5. Empirical Evaluation, Live LLM Evidence & Cost Model

All database measurements were collected on single-host Docker PostgreSQL 17.12 (`paradedb/paradedb:0.28.4-pg17`, `pgvector 0.8.7`, `btree_gist 1.7`, `intarray`) behind PgBouncer (`transaction` pooling).

### 5.1 Bitemporal Query Plans (5,000 Multi-Version Rows)

Workload: 2,500 entities × 2 versions (5,000 rows in `entity_versions`) + 200 rows in `group_memberships`, post-`ANALYZE` ([`test_observe_explain_plans.py`](tests/integration/test_observe_explain_plans.py)):

| Query Path | Primary Index Plan | `shared hit` | Execution Time | `Seq Scan` |
|---|---|---:|---:|:---:|
| `FRONTIER_CHECK_SQL` | 3× `Index Only Scan` (`idx_ev_superseded_avail`, `idx_gm_avail`, `idx_gm_superseded_avail`, `Heap Fetches: 0`) | 4 | `0.032 ms` | 0 |
| `LIVE_OBSERVE_SQL` | `Bitmap Index Scan` on `idx_ev_live_acl_gin` | 3 | `0.077 ms` | 0 |
| `BITEMPORAL_OBSERVE_SQL` | `Index Scan` on `entity_versions_company_id_commit_seq_entity_id_key` | 12 | `0.157 ms` | 0 |

### 5.2 Logical Snapshots & `Zero-Copy Counterfactual Fork`

Workload: 10,000 entities + 50 MiB CAS payload (5 × 10 MiB blobs) via PgBouncer ([`test_snapshot_and_fork_pg.py`](tests/integration/test_snapshot_and_fork_pg.py)):

| Operation | Concurrency & Isolation Mechanism | Measured Latency | CAS Disk Delta |
|---|---|---:|---:|
| `create_logical_snapshot()` | Single-row MVCC insert (zero `FOR UPDATE` lock on `companies`) | `6.06 ms` | `0 B` |
| `fork_company()` | Server-side `INSERT ... SELECT` under `REPEATABLE READ` + bounded `SerializationFailure` retry; `binary_sha256 ASC` `ref_count` bump | `398.4 ms` | `0 B` (`ref_count: 1 -> 2`) |

### 5.3 In-Database Hybrid Retrieval (10,000 Documents, 5-Run Median)

Workload: 10,000 documents ingested via `COPY` with `HALFVEC(384)` embeddings, pure Partial HNSW plan (zero `Seq Scan` / zero `Incremental Sort`), 5 independent runs of `uv run python scripts/bench_retrieval.py --docs 10000` (median `EmbedWorker` micro-batch backfill rate: `128 chunks` in `183.2 ms` ≈ `699 chunks/s`):

| Query Regime | Cache Layer | `embed_ms` | `sql_ms` | `rerank_ms` | `render_ms` | `total_ms` |
|---|---|---:|---:|---:|---:|---:|
| Cold live hybrid | `computed` | `4.63` | `42.79` | `0.00` | `0.08` | `50.31` |
| Warm live hybrid (L2 PG `UNLOGGED` cache) | `pg_cache` | `1.16` | `37.26` | `0.00` | `0.08` | `40.49` |
| Hot live hybrid (L1 process LRU) | `lru` | `0.03` | `35.83` | `0.00` | `0.12` | `36.02` |
| Exact code phrase + lexical rerank (`HP-2601`) | `computed` | `4.95` | `34.02` | `0.09` | `0.02` | `43.10` |
| Historical bitemporal slice (`seq=1`) | `lru` | `0.03` | `59.95` | `0.00` | `0.08` | `60.08` |

### 5.4 CI Quality Bar, Golden Counterfactual Gate & Mutation Proof

- **CI Test Totals (`361` tests)**: `211` offline unit tests (`--disable-socket`), `132` live PostgreSQL 17 integration tests (with 28-table zero-zombie & zero-`idle in transaction` teardown checks), and `18` black-box Project Meridian acceptance tests (`~0.8–0.9 s` on GitHub Actions `ubuntu-latest`, `$0` LLM cost).
- **Strict Hygiene**: `filterwarnings = ["error"]` across pytest, `mypy --strict` with **`0` `# type: ignore`** in `src/`, isolated wheel verification across `[core]`, `[env]`, and `[llm]` (verifying packaged `.md` prompt assets and zero dependency leakage).
- **Automated & Targeted Mutation Proof**: `SQLTaskVerifier` passes **`19/19` automated assertion mutations** (`kill_rate == 1.0`) across `knowledge_collab` and `software_eng`, backed by fault-injection mutation proofs verifying every core database, retrieval, scheduling, control-plane, and verification invariant fails loudly when weakened.

### 5.5 Live LLM Runtime, Zero-DB-During-LLM & Prefix Cache Evidence

Beyond deterministic offline tests, the simulation and LLM runtime has been verified against live PostgreSQL 17 and a live Azure OpenAI deployment:

| Runtime Property | Verification Setup | Measured Result |
|---|---|---|
| **Zero-DB-During-LLM Gate** | `8.0 s` simulated slow LLM call while polling `pg_stat_activity` every `200 ms` (`>= 20` samples) + negative control `sleep(6.0)` inside an open txn | Max `idle in transaction` = **`0`** during slow LLM; open-txn `sleep(6.0)` killed at PG **`5 s`** timeout |
| **Zero-Vendor-SDK `pgcompany[llm]`** | Isolated wheel installs for `[core]`, `[env]`, `[llm]` + live `pgcompany-llm-probe --confirm-live` on `openai_responses` and `openai_chat` | `0` `httpx`/SDKs in `[core]`/`[env]`; **`4/4`** live probe checks passed on both dialects |
| **Live Multi-Actor Prefix Cache & Anti-Busywork** | Live Azure OpenAI deployment on real PG 17: Meridian T1 E2E + 5-actor cross-timezone (`Asia/Shanghai` / `America/Los_Angeles`) company with zero-load actor & external client | KV Prefix Cache hit rate **`82.3%`** (T1, `$0.000981`) and **`99.8%–99.9%`** (5-actor run, **`$0.005775`**); `load_ratio=0.0` actor exited via `WAIT:no_actionable_work`; external client authored inbound mail with `0` internal leaks |
| **Offline Spool Circuit-Breaker & Zero-Body PG** | Object-store outage with `256 KiB` Spool cap under `960 KiB` high-entropy load + dynamic `pg_tables` scan across all 28+ PG tables | Physical disk **`<= 256 KiB`** at every step; **`60/60`** `llm_usage` preserved with exact conservation (`surviving + dropped == 60`); **`0`** raw LLM answers in PostgreSQL or `DEBUG` logs |

### 5.6 Scale Cost & Zero-Copy Reuse Economics (500 Actors / ~150k Entities)

A common concern with multi-actor simulation is LLM spend. Because PostgreSQLCompany separates **one-time company creation** from **zero-copy downstream reuse**, generation cost is amortized across unlimited evaluations, counterfactual studies, and RL rollouts:

| Generation Mode (500 Actors / ~150k Entities) | Basis | Estimated Cost | Wall-Clock Time | Downstream Reuse Cost |
|---|---|---|---|---|
| **Procedural** (`sample_enterprise_structures` + deterministic templates) | Measured kernel / Modeled at 500-actor scale | **`$0`** | Minutes | `$0` |
| **Hybrid** (procedural batch seed + live multi-actor simulation) | Modeled Estimate (tiered routing + ≥90% prefix cache) | **`~$400–$550`** | `1–3 h` | `$0` |
| **Full-horizon live multi-actor** (tiered model routing) | Modeled Estimate | **`~$1.1k–$1.6k`** | Several hours | `$0` |
| **Downstream reuse** (`fork_company()`, `continue_company()`, pooled `UNLOGGED` Overlay) | Measured (`fork_company`: `398.4 ms` / `0 B` CAS at 10k) | **`$0`** | Milliseconds–seconds | Unlimited evals / RL rollouts |

---

<a id="status"></a>

## 6. Implementation Status, Trade-offs & Citation

### 6.1 Implementation Status

| Track / Component | Status | Scope & Key Modules |
|---|---|---|
| **Core: Schema, Triggers & CAS** | Implemented | 28 tables, 9 Alembic migrations (`0001`–`0009`), 5 trigger groups, SHA-256 CAS, `store_map`, strict config CLI (`pgcompany-config-migrate`) |
| **Core: ACID Commit & `observe()`** | Implemented | 5-in-1 commit, `current_epoch` fencing, `tstzrange` GiST exclusion, O(1) bitemporal `observe()`, `INT4[]` ACLs |
| **Core: Domain Packs, Session & Fork** | Implemented | `knowledge_collab` (14 tools / 8 entities, incl. typed carriers & non-digital `venue_receipt`), `software_eng` (9 tools / 5 entities, 0 kernel edits), `LocalEnvSession`, 18-check golden suite, logical snapshots & zero-copy `fork_company()` |
| **Core: Hybrid Search, Evidence & SQL Verifier** | Implemented | `PgHybridRetriever` + `_pg_sql.py` (pure HNSW + visible-set BM25), async `EmbedWorker`, `read_record_page(at=...)`, immutable `EvidenceBundle`, `WITH RECURSIVE` absence proofs, seven-element `TaskContract`, triple `SQLTaskVerifier` & `19/19` mutation calibration |
| **Runtime: Multi-Provider LLM, Memory & Logs** | Implemented | `pgcompany[llm]` (`httpx`-only 5 wire drivers + `pgcompany-llm-probe`), `LLMDecisionAdapter`, 3-tier `actor_memories` + 5-point compaction, contention-free zstd `log_segments` & `256 KiB` Spool breaker |
| **Runtime: Virtual Scheduler, Bootstrap & Continuation** | Implemented | `DiscreteEventScheduler` (0 ms gap skip), 3-phase `DecisionBarrier`, named SHA-256 RNG, packaged `.md` prompts (`prompts/`), 6-axis LHS `sample_enterprise_structures()`, cross-timezone `ActorLocalClock`, 5-layer work supply, atomic `bootstrap_company()`, and zero-copy `continue_company()` |
| **Runtime: Restricted Director & Dual-Lens Inspector** | Implemented | Three-stage lifecycle-locked `operations/director.py` (design launch gate, pure `READ ONLY` 5-step running blockage diagnostics, authorized supply stimuli & deadband/cooldown weight adjustments, terminal read-only lock, immutable `control_interventions`), `operations/inspector.py` (Principal Slice & Causal Audit lenses + `explain_visibility_gap()`), isolated by `R11-DIRECTOR-NO-EVAL-SECRETS` |
| **Track A: `pgcompany[env]` (Sandbox & Post-Training)** | Planned | 2-min quickstart + procedural counterfactual synthesizer, **pre-allocated pooled `UNLOGGED` overlay slots with batch-level `TRUNCATE` reuse** (avoiding per-rollout `pg_class` catalog locks), thin OpenEnv / MCP adapters, `TrajectoryRecord` Parquet export & `ToolShellRandomizer` |
| **Track B: Eval Suite & Distributed Scale** | Planned | 4-path task gen, `pass^k` scorecards & judge calibration, 5-dim health report, `COPY BINARY` ETL, dual-lane `SKIP LOCKED`, Prefix-Cache gateway, Pilot Light DR |

### 6.2 Scope, Design Trade-offs & Non-Goals

- **Per-enterprise commit serialization**: Allocating `commit_seq` via a row-level update on `companies` eliminates cross-enterprise contention and guarantees strict causal total order, at the cost of serializing concurrent writes within a single enterprise.
- **Visible-set BM25 vs. approximate HNSW boundary**: Rescoring Okapi BM25 over the principal's authorized candidate set guarantees `0.000000` non-interference whenever $|V_p(q)| \le K_{\mathrm{cand}}$; in hybrid mode, the approximate `pgvector` HNSW index spans the partition and can show minor graph-topology boundary effects.
- **No pixel-level GUI simulation**: Actors operate via typed domain-semantic tools rather than rendered browsers or OS desktops—complementary to GUI/OS benchmarks.
- **Single-node measurement scope**: All empirical database timings in [Section 5](#evaluation) come from single-host Docker runs (`5k`–`10k` synthetic scale); the 500-actor cost table explicitly separates modeled estimates from measured figures. Distributed saturation benchmarks (`50+` concurrent enterprises, `100k+` entities, read-replica separation, and Pilot Light failover drills) belong to the upcoming distributed platform-scale phase.

### 6.3 Repository Layout

```text
PostgreSQLCompany/
├── alembic/                 # 9 migrations (0001–0009): 28 tables, partitions, 5 trigger groups, BM25, HNSW & queue seq
├── assets/                  # Editorial light/dark SVGs (wordmark, mechanism, architecture) & social-preview.png
├── configs/                 # Strict versioned config templates (local.example.yaml, llm.example.yaml)
├── infra/postgres/          # Extension bootstrap & role-level 5s/15s hard timeouts (init.sql)
├── src/pgcompany/
│   ├── contracts/           # Pure contracts: config, kernel, observation, evidence, verification, llm, bootstrap, operations & 6-axis LHS sampler
│   ├── prompts/             # 5 packaged external .md prompt assets + strict {{var}} loader (R10-PROMPTS-PURE)
│   ├── store/               # Pool, kernel_repo, readonly, verify_queries, inspector_queries, snapshot_fork, bootstrap_repo, sim_queue_repo, CAS, log_segments
│   ├── kernel/              # 5-in-1 ACID commit, fencing, INT4[] ACL, memories gate, tstzrange reservations, tool_compile
│   ├── domains/             # Pluggable Domain Packs: knowledge_collab/ (14 tools, 8 entities), software_eng/ (9 tools, 5 entities)
│   ├── retrieval/           # PgHybridRetriever, _pg_sql, visible-set BM25, EmbedWorker, record_reader, EvidenceBundle, completeness
│   ├── evaluation/          # Triple SQLTaskVerifier, 5-table collateral/leak guards, 19-mutation calibrator
│   ├── llm/                 # Optional [llm]: 5 httpx-only wire drivers, auth, budget/pin/cooldown middleware, pgcompany-llm-probe
│   ├── agents/              # EnvSession, LocalEnvSession, reference LLMDecisionAdapter, 3-tier memory, context_builder, compaction
│   ├── simulation/          # observe(), DiscreteEventScheduler, DecisionBarrier, NamedRNG, local_clock, work_supply, arrivals, bootstrap, continue_company
│   ├── env_adapters/        # Track A [env] namespace (planned: procedural synth, UNLOGGED Overlay, OpenEnv/MCP, Parquet export)
│   └── operations/          # Restricted 3-stage director.py & Dual-Lens read-only inspector.py (planned: ETL, SKIP LOCKED, API)
├── scripts/                 # Unified CI runner (ci_local.py), 11-rule architecture checker (R1–R11), bench_retrieval.py
├── tests/                   # unit/ (211), integration/ (132), acceptance/ (18 golden counterfactual & crash checks)
└── .github/workflows/       # ci-fast.yml (static + [core]/[env]/[llm] wheel isolation + gitleaks) and ci-pg.yml (live PG 17)
```

### 6.4 Citation & License

```bibtex
@software{postgresqlcompany2026,
  title   = {PostgreSQLCompany: A Bitemporal, Access-Controlled PostgreSQL 17 Kernel for Organization Simulation and Verifiable Agent Evaluation},
  author  = {PostgreSQLCompany Contributors},
  year    = {2026},
  url     = {https://github.com/sunbohit/PostgreSQLCompany},
  license = {Apache-2.0}
}
```

Licensed under the **Apache License 2.0**. See [`LICENSE`](LICENSE) for details.
