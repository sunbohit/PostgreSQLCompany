---
title: Core Concepts & Invariants
description: Deep dive into Four-Layer Fact Separation, Bitemporal ACL (S, T) Slice-then-Authorize, Zero-Side-Channel BM25, and the Zero-DB-During-LLM 5-in-1 ACID Commit pipeline.
---

# Core Concepts & Invariants

When agent sandboxes store workplace state in prompt logs or loose JSON files, bugs rarely throw exceptions — they surface silently as **revocation leaks, future-time contamination, race conditions, and unchecked collateral damage**. PostgreSQLCompany eliminates all five failure classes at the storage layer.

---

## 1. Four-Layer Fact Separation

Real organizations are messy: employees misunderstand each other, remember stale drafts, or claim a budget was approved when it is still pending. PostgreSQLCompany lets realistic misunderstandings happen **without ever corrupting authoritative state** by physically separating four table layers:

| Layer | PostgreSQL Tables | Write Authority | Invariant |
|---|---|---|---|
| **Business State** | `entity_versions`, `entity_edges`, `org_groups`, `group_memberships`, `resource_reservations`, `obligations` | Authorized kernel commands | `obligations` close solely via committed `witness_commit_seq` |
| **Communication Log** | `entity_versions` (immutable messages), `visibility_receipts` | Committed comms events | Sent messages are immutable; mail-group recipients freeze at send time |
| **Actor Beliefs** | `actor_memories` | Kernel memory gate | Subjective notes never mutate state; `strict_revoke` purges revoked refs |
| **Verification Metadata** | `task_cases` | Independent eval pipeline | Read-only over company state; DB trigger clears `approval_sha256` on edit |

---

## 2. Bitemporal Access Control: `(S, T)` & `O(1)` Slice-then-Authorize

In temporal database theory, **bitemporal** means tracking every fact along **two independent time axes**:

1. **Causal / System Order — `commit_seq` ($S$)**: Monotonic integer assigned atomically by PostgreSQL on every commit. Resolves concurrent actions occurring at the same timestamp and enables exact causal replay/forking.
2. **Business Visibility Time — `available_at` ($T$)**: When a record is actually published or delivered into the visible workspace (e.g., meeting invites visible at `14:20`, post-meeting transcript gated to `15:45`).

!!! note "Four Time Coordinates in Total"
    Every version also stores `occurred_at` (when an action took place) and `effective_time` (the target date discussed *inside* the content — e.g., discussing next Tuesday's review at `10:15` is valid and never clipped as a future leak). Only `(commit_seq, available_at)` form the bitemporal visibility cut `(S, T)`.

![Bitemporal Access Control: Two Orthogonal Time Axes and O(1) Slice-then-Authorize](../assets/images/bitemporal-acl-light.svg#only-light)
![Bitemporal Access Control: Two Orthogonal Time Axes and O(1) Slice-then-Authorize](../assets/images/bitemporal-acl-dark.svg#only-dark)
<p class="pgc-caption">Figure 2. Left: the 2D <code>(commit_seq, available_at)</code> visibility plane pinning every read to <code>(S, T)</code>. Right: why naive ACL-first queries leak revoked versions, and how row-level supersession pointers enforce <code>O(1)</code> Slice-then-Authorize.</p>

### Proposition 1 — `O(1)` Row-Level Slice-then-Authorize

A read is anchored to $(c, p, S, T, \pi)$: company, principal, snapshot sequence, business visibility time and `policy_version`. The constant-time claim concerns the version predicate **per row**, not the whole query.

In [Project Meridian](https://github.com/sunbohit/PostgreSQLCompany/blob/main/tests/acceptance/test_golden_tasks.py), Maya reads the draft at 13:00. At 14:00 a new version restricts access to Priya and Helena, and `strict_revoke` invalidates Maya's stored reference. At 14:30, filtering by ACL before resolving the version would incorrectly reveal the draft. The paired test also fails an agent that refuses to answer as Priya.

Database trigger `trg_entity_versions_monotonic` guarantees that successive versions $v_i < v_{i+1}$ of the same entity satisfy:

$$s_i < s_{i+1} \;\land\; t_{\text{avail},i} \le t_{\text{avail},i+1}$$

When $v_{i+1}$ commits, the kernel atomically backfills $(s_i^{\mathrm{sup}}, t_i^{\mathrm{sup}}) \leftarrow (s_{i+1}, t_{\text{avail},i+1})$ onto $v_i$ (leaving `NULL` on the live head). Therefore, $v_i$ is the **unique latest valid version** at slice $(S, T)$ if and only if:

$$s_i \le S \;\land\; t_{\text{avail},i} \le T \;\land\; \bigl(s_i^{\mathrm{sup}} \text{ is NULL} \;\lor\; s_i^{\mathrm{sup}} > S \;\lor\; t_i^{\mathrm{sup}} > T\bigr)$$

Conjoining this pure row-level predicate with compact `INT4[]` ACL overlap (`acl_tokens && principal_tokens`, indexed via `intarray` `gin__int_ops`) is mathematically equivalent to locking the latest version at $(S, T)$ **first** and checking authorization **second** — with **zero `DISTINCT ON` sorts** and **zero revocation fallback**.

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

### Principal Group Tokens Also Time-Travel

Permissions on **who belongs to which group** are also bitemporal:

- **Dynamic containers (channels, project spaces, departments)**: Adding or removing a member updates `group_memberships` (which carries its own `(commit_seq, available_at, superseded_*)` columns) and live `principal_token_sets` — **zero historical document rewrites**. For historical slices `(S, T)`, a `WITH RECURSIVE` CTE reconstructs exact nested ancestor group tokens as they existed at `(S, T)` with cycle detection.
- **Mail groups (`mail_group`)**: Recipients are expanded and frozen into each message's `acl_tokens` at send time — someone joining a mailing list later cannot retroactively read messages sent before they joined.

---

## 3. Zero-Side-Channel BM25 & Hybrid Retrieval

Standard full-text search engines compute partition-wide $\text{IDF}$ and $\text{avgdl}$ across **all** documents. Editing a private Finance memo unseen by Maya subtly shifts global IDF statistics and perturbs floating-point BM25 scores on Maya's public queries — creating an authorization side-channel.

### Proposition 2 — Visible-Set BM25 Non-Interference

Let $c'$ differ from $c$ solely on an entity $e'$ inaccessible to principal $p$ at $(S, T)$. PostgreSQLCompany runs bitemporal ACL-filtered recall inside PostgreSQL (`ParadeDB pg_search` + `pgvector 0.8+` `hnsw.iterative_scan = 'relaxed_order'`), then rescores normalized Okapi BM25 strictly over the principal's authorized candidate set $V_p(q)$ and clamps index watermarks to $\min(\text{raw\_seq}, S)$:

- **Exact `0.000000` byte-level non-interference** on the BM25 branch whenever $|V_p(q)| \le K_{\mathrm{cand}}$.
- **Honest approximate boundary**: In hybrid mode, the approximate `pgvector` HNSW index spans the shared partition graph and may exhibit minor graph-topology boundary effects when unauthorized vectors change (documented explicitly in [Benchmarks](../benchmarks.md#scope-and-trade-offs)).

---

## 4. Zero-DB-During-LLM & 5-in-1 ACID Commit Pipeline

Holding an open PostgreSQL transaction while waiting 5–30 seconds on an LLM HTTP request exhausts connection pools, blocks `autovacuum`, and triggers MVCC bloat. PostgreSQLCompany enforces a strict **four-phase episode pipeline**:

![Zero-DB-During-LLM Episode Pipeline and 5-in-1 ACID Commit](../assets/images/episode-commit-flow-light.svg#only-light)
![Zero-DB-During-LLM Episode Pipeline and 5-in-1 ACID Commit](../assets/images/episode-commit-flow-dark.svg#only-dark)
<p class="pgc-caption">Figure 3. Every agent step executes short read/write transactions (&lt; 5 ms) through PgBouncer with zero database connections held during LLM inference, followed by $0 triple read-only SQL verification.</p>

Inside the **5-in-1 ACID Kernel Commit** (`pgcompany.kernel.commit`):

1. **Storage-Level Fencing (`current_epoch`)**: Stale or zombie leaders carrying an outdated epoch are rejected in `0 ms` with `StaleEpochError`.
2. **Idempotency (`command_receipts`)**: Retried network calls with the same `(company_id, command_id)` and `payload_sha256` return the original receipt without duplicating writes or notifications.
3. **Optimistic Locks & Resource Exclusion**: Lexicographic multi-entity `expected_version` checks prevent silent overwrites; `[start, end)` `tstzrange` GiST exclusion (`WHERE is_active`) makes double-booked meetings, on-call shifts, or warehouse docks physically impossible.
4. **Atomic Multi-Table Commit**: Writes `entity_versions` (with synchronous `superseded_*` backfill), synchronous `search_chunks` supersession, `entity_edges`, `events`, `obligations`, `action_ledger`, and `outbox(topic='search_embed')` in one transaction.
5. **Hard Database Defenses**: Role-level `idle_in_transaction_session_timeout = '5s'`, `statement_timeout = '15s'`, SHA-256 content-addressed storage (CAS) for binaries `> 64 KiB`, and off-PG zstd-compressed `log_segments`.

---

## 5. Triple `READ ONLY` SQL Verification & Mutation Proof

Instead of asking an LLM judge whether an agent "looks right", `SQLTaskVerifier` evaluates every episode inside a single `REPEATABLE READ READ ONLY` transaction across **three independent legs**:

- **Leg 1 — Final-State Assertions**: Verifies target entity versions, edges, reservations, obligation closure (`witness_commit_seq`), and factual answer assertions.
- **Leg 2 — 5-Table Collateral-Damage Veto**: Audits `entity_versions`, `entity_edges`, `obligations`, `resource_reservations`, and `group_memberships` against strict task whitelists. Quietly editing an unrelated checklist or closing an unlisted obligation is an immediate **FAIL**.
- **Leg 3 — Policy, Leak & Anti-Cover-Up Audit**: Checks `visibility_receipts`, immutable `entity_versions` write history (catching attempts to write a leaked secret and overwrite it), and paired positive/negative slices to prevent **over-refusal** gaming.

Every synthesized task passes **automated mutation calibration** (`kill_rate == 1.0`) — intentionally mutating the golden outcome must flip the verifier to FAIL, guaranteeing zero toothless assertions.
