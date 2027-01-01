---
title: Simulate a company
description: Run two days of work without a model, save a snapshot, diagnose visibility and check whether the company is ready for evaluation.
---

# Simulate a company

Start with a small company and two days of virtual time. Save the state, inspect what happened, then decide whether it makes a useful test environment. This is **Track B**. [Track A](rlvr-and-overlay.md) reuses the snapshot for isolated attempts.

## Create a company {#create-company}

Use [PyPI `0.3.0` or the source setup](../getting-started/quickstart.md#setup) with a local development database. `pgcompany-create` and the five-dimensional company health report are included in `pgcompany>=0.2.0`, with Work-Burst shocks, auto memory distillation and the white-box HTML story viewer added in `0.3.0`.

```bash
uv run pgcompany-create --mode simulate --actors 4 --days 2 --seed review --freeze-snapshot --json
```

The default decision maker is deterministic. This writes a company to the database without a model call. In the JSON, keep `company_id`, `snapshot_id` and `snapshot_seq`. Check `end_clock` and `stop_reason` before interpreting a short run.

<div class="pgc-flow" markdown>

1. **Bootstrap** Create the people, roles and initial work in one transaction.
2. **Simulate** Advance to the next scheduled event instead of waiting overnight in real time.
3. **Freeze** Record the point in history you want to evaluate or branch from.

</div>

**Freezing is not finishing.** `--freeze-snapshot` records a point in time. `--mark-finished` makes the company read-only. Use both to create a terminal base. To generate a company without running the scheduler, compare [the three CLI modes](../reference/cli-and-config.md#pgcompany-create).

## Check the company, not the agent {#health}

A simulation with 100 tasks may offer little variety if they all rely on the same few records. Before comparing agents, check the **number of independent evidence clusters** alongside the number of verified tasks.

This standalone alternative to the CLI creates **another** company. It passes a connection to creation, but a **connection factory** to the simulation so the scheduler can release connections between decisions.

```python
import os
from psycopg_pool import ConnectionPool
from pgcompany.contracts import DatabaseConfig
from pgcompany.simulation.facade import create_company, run_company_simulation
from pgcompany.evaluation.health_report import generate_company_health_report

dsn = os.environ.get("PGCOMPANY_POOLED_DSN", DatabaseConfig().pooled_dsn)
with ConnectionPool(dsn) as pool:
    with pool.connection() as conn:
        boot = create_company(conn, actors=4, days=2, seed="review")
    run = run_company_simulation(
        pool.connection, company_id=boot.company_id, freeze_snapshot=True
    )
    with pool.connection() as conn:
        report = generate_company_health_report(conn, company_id=run.company_id)
    print(run.split_tag, run.lifecycle_state, report.snapshot_seq)
    print(report.format_markdown())
```

`FiveDimHealthReport` deliberately has **no overall score**. Its 20 metrics answer different questions:

| Dimension | What to investigate |
|---|---|
| Structure | Do reporting lines form cycles? Do permissions and versions agree? |
| Process | Is an approval stuck, or is the approver off shift? |
| Behavior | Do actors keep repeating actions without making progress? |
| Materials | Are the records substantive? Do later versions change the facts? |
| Task supply | How many different sources support the verified tasks? |

The five additional RLVR indicators cover long records, version or time boundaries, revocations and departures, outstanding non-routine writes, and distractors. A fresh company may have no verified tasks yet. [Build a suite](task-authoring-and-facets.md) before drawing conclusions about task supply.

??? note "Compare two reports fairly"
    Check each metric’s population, time window, numerator, denominator and exclusions. Compare only matching `instrument_version` values. All SQL readings share a read-only snapshot. Optional behavior classification runs after the transaction; missing classifications are not negative observations.

## Diagnose a missing record {#inspector}

Start with `inspect_causal_timeline()` to see which events occurred. Then use `inspect_principal_slice()` for the employee’s view at the same snapshot and time. **A record can exist without being visible.**

Append this to the [six-task example](../getting-started/quickstart.md#python), which supplies a company with a known access boundary. The Inspector explains it without a model call.

```python
import psycopg
from pgcompany.operations import explain_visibility_gap

a = company.anchors
with psycopg.connect(dsn) as conn:
    gap = explain_visibility_gap(
        conn, company_id=company.company_id, principal_id=a.specialist_id,
        entity_id=a.restricted_entity_id, snapshot_seq=a.early_seq, as_of=a.t_early,
    )
    print(gap.reason, gap.explanation)
```

The explanation is for the **operator**. Do not send it to the agent. The Director can diagnose delays and adjust permitted work inputs, but cannot complete an employee’s task. Interventions are recorded separately from employee actions.

## Continue, replay or train?

- **Continue the story:** `continue_company()` starts a new company from a terminal snapshot. A `ContinuationDelta` can change staffing or reporting lines while open obligations carry over. The parent history stays intact.
- **Replay a decision:** keep the employee, snapshot and time fixed and compare policies on [separate branches](rlvr-and-overlay.md#branches).
- **Train:** create a separate company with `--split-tag train`. The CLI and `create_company()` default to `eval_holdout`, which training endpoints and exporters reject.

For a live model, [set a profile and spending limits](../reference/cli-and-config.md#live) before starting the simulation.
