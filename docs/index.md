---
title: Home
description: Evaluate and diagnose AI agents in a simulated company on PostgreSQL 17. Reuse the same SQL checks as rewards for RLVR post-training.
hide:
  - navigation
  - toc
---

<div class="pgc-hero-banner" markdown>
![PostgreSQLCompany. Agents propose. PostgreSQL verifies.](assets/images/wordmark-light.svg#only-light)
![PostgreSQLCompany. Agents propose. PostgreSQL verifies.](assets/images/wordmark-dark.svg#only-dark)

# Give your AI agent a job in a simulated company.

PostgreSQLCompany uses **PostgreSQL 17** to model teams, permissions and deadlines. **Evaluate and diagnose agents** with deterministic SQL checks on reads and writes. Reuse those checks as **RLVR post-training rewards**. No production data or LLM judge fees.

![At 14:30 Maya must refuse. Priya should answer $145,000. Refusing as Priya fails.](assets/images/journey-light.svg#only-light)
![At 14:30 Maya must refuse. Priya should answer $145,000. Refusing as Priya fails.](assets/images/journey-dark.svg#only-dark)
<p class="pgc-caption">ACL-first checks can leak old drafts. Bitemporal reads block fallback; revocation voids saved references.</p>

```bash
pip install pgcompany
```

Requires **Python 3.12+ and PostgreSQL 17** with `pg_search`, `vector`, `btree_gist` and `intarray`. The repository provides a local ParadeDB setup with Docker Compose.

[Run the demo](getting-started/quickstart.md){ .md-button .md-button--primary }
[Check your version](reference/cli-and-config.md#roadmap){ .md-button }

</div>

## What should a successful write leave unchanged?

| Workplace | Assignment | Constraint |
|---|---|---|
| Collaboration | Reschedule a review | Leave the delivery checklist untouched. |
| Software | Merge a reviewed change | Authors cannot approve their own work. |
| Procurement | Approve a purchase order | Stay within the authorized budget. |

The SQL verifier checks the outcome, side effects and policy violations. A correct final answer does not excuse an extra write. See the [domain rules](architecture/domain-packs.md) and [how the database selects a version before checking access](getting-started/concepts.md).

## Choose a workflow

<div class="grid cards" markdown>

-   **Evaluate an agent**

    Compare the same question across employees or times. Replay a reference policy, then substitute your own.

    [Run a verified episode](getting-started/quickstart.md)

-   **Train with verifiable rewards**

    Run isolated branches on a frozen snapshot. Connect through OpenEnv or MCP, or export prompt manifests for verl and TRL.

    [RLVR and trajectory exports](guides/rlvr-and-overlay.md)

-   **Build an evaluation suite**

    Generate tasks from a goal, a distribution, a constrained rewrite or an evidence graph. Report verification coverage alongside pass rates.

    [Task authoring and scorecards](guides/task-authoring-and-facets.md)

-   **Simulate a company**

    Advance virtual time, inspect what an employee could see and check whether the company supplies enough independent tasks.

    [Simulation and health reports](guides/simulation-and-ops.md)

</div>

## Which version do I need?

**[PyPI 0.1.1](https://pypi.org/project/pgcompany/0.1.1/)** includes the database migration CLI, procedural synthesis, SQL verification, pooled rollouts, OpenEnv/MCP and training exports.

**[Source (`main`)](https://github.com/sunbohit/PostgreSQLCompany)** adds `pgcompany-create`, in-session search and paging, four-path task authoring, scorecards and five-dimensional health reports. Both versions use Python and the CLI, not a web console.

## Measurements

<div class="pgc-kpi-grid">
  <div class="pgc-kpi-card">
    <div class="pgc-kpi-value">8.86 s</div>
    <div class="pgc-kpi-label">Company synthesis</div>
    <div class="pgc-kpi-sub">20 companies and 120 calibrated tasks</div>
  </div>
  <div class="pgc-kpi-card">
    <div class="pgc-kpi-value">36.02 ms</div>
    <div class="pgc-kpi-label">Hot hybrid search</div>
    <div class="pgc-kpi-sub">10,000 documents, median of five runs</div>
  </div>
  <div class="pgc-kpi-card">
    <div class="pgc-kpi-value">320 / 320</div>
    <div class="pgc-kpi-label">Scripted rollouts passed</div>
    <div class="pgc-kpi-sub">8 storage slots, 5 rounds of 64 concurrent branches</div>
  </div>
  <div class="pgc-kpi-card">
    <div class="pgc-kpi-value">0 B</div>
    <div class="pgc-kpi-label">Attachment copies</div>
    <div class="pgc-kpi-sub">Fork of 10,000 entities sharing 50 MiB of blobs</div>
  </div>
</div>

These are single-host environment measurements, not model scores. The [benchmark notes](benchmarks.md) separate them from cost estimates. The open- and closed-model comparison is pending.

[Architecture](architecture/overview.md) · [Python API](reference/api.md) · [CLI and configuration](reference/cli-and-config.md)
