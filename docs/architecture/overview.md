---
title: System overview
description: Follow a proposed change from an employee's view to a PostgreSQL transaction, then reuse a snapshot for evaluation or training.
---

# One company, two ways to use it

**Simulation** builds a history. **Evaluation** asks what a policy would do at a particular point in that history. Both use the same PostgreSQL records, access checks and transaction rules.

[![Track B supplies a frozen snapshot to Track A. Both share time and permission checks, transactional writes and SQL verification.](../assets/images/architecture-light.svg#only-light)](../assets/images/architecture-light.svg)
[![Track B supplies a frozen snapshot to Track A. Both share time and permission checks, transactional writes and SQL verification.](../assets/images/architecture-dark.svg#only-dark)](../assets/images/architecture-dark.svg)

<div class="pgc-columns" markdown>
<div markdown>

### Track A · Compare attempts

Generate a small company or reuse a frozen one. Let different policies act on isolated branches, then verify the resulting changes. [Run a branch](../guides/rlvr-and-overlay.md#branches).

</div>
<div markdown>

### Track B · Build a history

Advance virtual time, schedule employees and carry open commitments into the next period. Freeze a snapshot when the company reaches a useful state. [Run a simulation](../guides/simulation-and-ops.md).

</div>
</div>

## Trace one approval {#commit}

An employee asks to approve a purchase. The agent proposes a business action, not SQL. The [supply-chain pack](domain-packs.md) checks the buyer’s role and the quote against the authorized budget.

<div class="pgc-flow" markdown>

1. **Observe** A short transaction reads the employee’s view at the chosen snapshot and time.
2. **Decide** Return the connection to the pool. The policy can now call a model without leaving a transaction open.
3. **Commit** Recheck the proposal against current versions. Write the changes together or reject the action.

</div>

The receipt records what actually happened. The [SQL verifier](../getting-started/concepts.md#verification) then checks the target, collateral changes and policy rules. A message saying “approved” is not a committed order.

??? example "What happens when two employees act at once?"
    - A stale worker epoch is rejected. A retry with the same command ID and payload returns the original receipt instead of repeating the action.
    - `expected_version` detects conflicting edits. PostgreSQL range constraints reject overlapping bookings for the same resource. Adjacent bookings are allowed because the upper bound is exclusive.
    - A successful commit updates versions, relationships, obligations, events and indexing work together. A per-company sequence orders commits. Concurrent writes within that company pay the cost of serialization.

## What belongs in the core? {#core}

The kernel has eight shared concepts. A [domain pack](domain-packs.md#extend) supplies the business meaning.

| Core concept | Example in a procurement workflow |
|---|---|
| Organization / group | The purchasing department and its membership history |
| Actor | The person acting as approver |
| Entity / version | A quote and its revisions |
| Edge | The relationship between a quote and a request |
| Access control list (ACL) | Who can read that quote at the selected time |
| Reservation | Exclusive use of a loading dock |
| Obligation | A pending review and the committed action that closes it |
| Command / event | The proposed approval and its recorded effect |

## What gets copied? {#storage}

| Operation | Data written |
|---|---|
| Logical snapshot | A point in the company’s history, not a new copy of all records |
| Fork or continuation | New relational rows, including remapped references. Existing attachment bytes are shared. |
| Overlay rollout | Per-branch changes in temporary `UNLOGGED` partitions. A branch is not a durable fork. |

PostgreSQL stores business records, permissions and search chunks together. Large binaries go to a content-addressed store (CAS); raw model logs go to compressed segments outside the database. Reusing files saves storage, not future inference fees. See [fork measurements](../benchmarks.md#forks) or [restore a company archive](../guides/import-and-restore.md).

## Repository map {#repository-map}

The [repository](https://github.com/sunbohit/PostgreSQLCompany) contains the local services, scripts and tests. The wheel contains the library, prompt templates and migrations. [Check which features need `main`](../reference/cli-and-config.md#roadmap).

| If you’re looking for… | Start here |
|---|---|
| A first run | `examples/quickstart_2min.py`, `docker-compose.yml`, `infra/postgres/` |
| Setup and migrations | `configs/`, `alembic/`, `pyproject.toml` |
| Data, transactions and tools | `src/pgcompany/` → `contracts/`, `store/`, `kernel/`, `domains/` |
| Decisions and search | `agents/`, `retrieval/`, `llm/`, `prompts/` in the same package |
| Simulation and inspection | `simulation/`, `operations/` |
| Verification, rollouts and exports | `evaluation/`, `env_adapters/` |
| Reproduction and checks | `benchmarks/`, `tests/`, `scripts/`, `.github/workflows/` |
| This site | `docs/`, `mkdocs.yml` |

??? note "Contributor reference: architecture checks"
    The [architecture checker](https://github.com/sunbohit/PostgreSQLCompany/blob/main/scripts/check_architecture.py) runs in fast CI.

    - **R1–R5:** contracts stay independent; agents cannot import the store or raw model transport. Evaluation can write evaluation metadata, not business state. Operations go through the kernel. Domain packs do not depend on one another.
    - **R6–R8:** keep the shared core and Track A independent of the heavier runtime. Avoid local-only file dependencies. Files over 800 lines warn; over 1,200 fail.
    - **R9–R11:** isolate model transport and prompt loading. The Director and Inspector cannot reach hidden evaluation answers.
    - **R12–R13:** the store’s internal dependencies stay within `store` and `contracts`. The checker rejects `# type: ignore` in source and scripts.
