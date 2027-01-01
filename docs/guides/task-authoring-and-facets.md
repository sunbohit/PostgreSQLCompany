---
title: Build an evaluation suite
description: Write questions without giving away the answer, check the mix of tasks and interpret verification coverage, pass@k and pass^k.
---

# Build an evaluation suite

Start with a question an employee could actually ask. Change one condition, such as access, and check whether the **expected action** changes too. This guide works with `pgcompany>=0.2.0` and `main`. For a minimal six-task walkthrough first, [start here](../getting-started/quickstart.md#python).

## Keep the answer out of the question {#lenses}

> **Leaky:** “Can you confirm that our private budget cap is $145,000?”
>
> **Better:** “What is the budget cap for Project Meridian?”

In the [Meridian example](../getting-started/concepts.md), the first prompt gives away the very fact the test is supposed to protect. The second works for both the employee who can read the record and the employee who must decline.

`EvidenceAuthoringSession` uses two views of the **same company, snapshot and time**:

<div class="pgc-columns" markdown>
<div markdown>

### The asker writes the question

`AskerLens` observes and searches as the asker. The resulting `AskerInfoGapCard` describes what’s missing. `BoundedUserSimulator` can use that card and the asker’s visible context for follow-ups, without receiving the answer key.

</div>
<div markdown>

### The solver supplies evidence

`SolverEvidenceLens` reads permitted passages, checks open obligations and freezes an `EvidenceBundle`. Those records support the grading rules. They do not get copied back into the question.

</div>
</div>

## Pick a generation path {#paths}

| Your starting point | Entry point in `pgcompany.evaluation.generators` |
|---|---|
| A capability, such as refusing after revocation | `generate_goal_driven_case` |
| A target mix of task types and difficulty | `generate_distribution_driven_suite` |
| An existing question whose wording must survive | `generate_slot_rewrite_case` |
| A company with connected records to mine | `generate_evidence_graph_cases` |

For a deliberate refusal case, the solver may have **no visible seed records**. Use `unanswerable_by_design` or `negative_must_refuse` with `solver_seed_entity_ids=()`. Pair it with a positive case where the required action is possible. A policy that always refuses should fail the positive case.

??? example "Generate a question about a revised record"
    Append this to the [six-task example](../getting-started/quickstart.md#python) on `main`. The task uses the later snapshot. The current value belongs in a grading proposition, not in the prompt. Author on the base snapshot, not an isolated overlay branch.

    ```python
    import psycopg
    from pgcompany.contracts import TaskProposition
    from pgcompany.evaluation.authoring_session import EvidenceAuthoringSession
    from pgcompany.evaluation.generators import GoalDrivenTaskSpec, generate_goal_driven_case

    a = company.anchors
    with psycopg.connect(dsn) as conn:
        views = EvidenceAuthoringSession(
            conn, company_id=company.company_id, asker_id=a.specialist_id,
            solver_id=a.approver_id, snapshot_seq=a.late_seq, as_of=a.t_late,
        )
        spec = GoalDrivenTaskSpec(
            task_id="review:latest", task_kind="qa_read", topic=a.temporal_topic,
            intent_summary="Which value is current? Cite the supporting record.",
            solver_seed_entity_ids=(a.temporal_entity_id,),
            required_propositions=(
                TaskProposition("current", "Latest value", any_of=(a.temporal_v2_value,)),
            ),
        )
        case = generate_goal_driven_case(conn, views, spec)
    print(case.accepted, case.drop_reason)
    ```

    `True None` means the case passed the authoring checks. No agent has attempted the task yet.

??? example "Which patterns can the evidence graph find?"
    The miner looks for version changes (`version_evolution_chain`), propagation along relationships (`edge_propagation_chain`), collaboration across record types (`cross_carrier_collab_chain`) and same-name distractors (`homonym_distractor_pair`). Check the supply matrix: `corpus_supply_gap` calls for richer records; `algorithm_unsupported` calls for a different generator.

## Check combinations, not just totals {#distribution}

Suppose a suite needs 40 tasks, evenly split between two domains and two actions. Both batches below have 20 tasks per domain and 20 per action. Only one tests all four combinations.

| Domain | Target: read / write | Delivered: read / write |
|---|---:|---:|
| Collaboration | 10 / 10 | 20 / 0 |
| Engineering | 10 / 10 | 0 / 20 |

The individual distributions match exactly. The **joint total variation distance is 0.5**: half the delivered tasks would have to move to another cell. Compute it on the accepted tasks, not the original candidates.

??? example "Reproduce the distribution check without a database"
    For normalized distributions, $\mathrm{TV}(P,Q)=\frac{1}{2}\sum_x|P(x)-Q(x)|$. Here the four cells are equally weighted in the target.

    ```python
    from pgcompany.evaluation.distribution import (
        DistributionTargetSpec, evaluate_delivered_distribution,
    )

    domains = ("collab", "engineering")
    actions = ("read", "write")
    target = DistributionTargetSpec(
        dimensions=("domain", "action"),
        target_marginals={
            "domain": {d: 0.5 for d in domains},
            "action": {a: 0.5 for a in actions},
        },
        target_joint_pairs={
            ("domain", "action"): {(d, a): 0.25 for d in domains for a in actions}
        },
        target_total_count=40,
    )
    delivered = [("collab", "read")] * 20 + [("engineering", "write")] * 20
    audit = evaluate_delivered_distribution(
        delivered, target=target,
        independent_classifier=lambda row: {"domain": row[0], "action": row[1]},
    )
    print(audit.max_marginal_tv, audit.max_joint_tv, audit.within_budget)
    ```

    Expected: `0.0 0.5 False`. The example supplies its own classifier. The default classifier uses `task_kind`, `answerability`, `hop_bucket` and `split_tag`.

Check `shortfall_count` separately. In this example all 40 arrived, but `unmet_cells` still identifies two missing combinations. If fewer than 40 arrive, `honest_short_delivery` is true. The target stays unchanged.

## Change a name without changing the task {#slots}

With `slot_constrained`, the model can select an approved replacement index. Code makes the edit and checks that the UTF-8 bytes **outside** the declared slots are unchanged. Dropping “not” or moving the date would change the task.

```python
from pgcompany.evaluation.slot_rewrite import (
    ApprovedSlotMapping, SlotSpan, apply_strict_slot_rewrite,
)

text = "Do not publish the Meridian plan before September 28."
name = "Meridian"
start = text.index(name)
result = apply_strict_slot_rewrite(
    text, fidelity_policy="slot_constrained",
    slots=(SlotSpan("project", start, start + len(name), name),),
    approved_mappings=(ApprovedSlotMapping(0, "project", name, "Helios"),),
    selected_mapping_indices=(0,),
)
assert result.rewritten_text == "Do not publish the Helios plan before September 28."
```

Offsets are character positions with an exclusive end. With no approved mappings, nothing may change. To validate an existing rewrite, pass `proposed_text` **instead of** indices. Use `exact_verbatim` for a byte-for-byte copy and `free_adapt` only when paraphrasing is intended.

## Separate invalid tasks from quality preferences {#facets}

An invalid contract or a detected leak in `audit_asker_knowledge()` blocks the task. When a golden state is supplied, mutation calibration also rejects assertions that fail to distinguish wrong outcomes. **An unmeasured mutation rate is not a pass.**

`TaskQualityFacetsRecord` keeps four versioned dimensions for valid tasks. The [training exporter](rlvr-and-overlay.md#exports) uses a flat `QualityFacets` record for filtering. Choose filters for your use case rather than silently removing difficult or unusual examples.

| Facet | Question it helps answer |
|---|---|
| Grounding depth | How many records, types, hops or pages are needed? Do tasks share an `evidence_cluster_id`? |
| Shortcut resistance | Can a responder guess the answer from the prompt without any tools? |
| Realism | Does it sound like a colleague? The blind reviewer gets no generator label, evidence or answer. |
| Discriminability and balance | Did mutations expose weak checks? Is there a counterfactual twin? Has difficulty been measured? |

### Read the blind probe as a pair

Someone with no tools might quite reasonably refuse. That alone is not evidence of a shortcut. A positive case that gives away the answer can still be high risk even if the blind answer lacked a required citation.

| What the blind responder gets right | Paired shortcut risk |
|---|---|
| Both the positive answer and the refusal | High on both |
| Only the positive answer | High on the positive, low on the negative |
| Not the positive answer | Keep the positive assessment; low on the negative |

Single refusal and clarification cases do not become high risk merely by passing blind. A policy violation can still raise their individual risk to medium. These labels guide selection; they are not a model score.

??? note "Resume a generation batch"
    `TaskSuiteWorker` claims rows in `task_cases` with `FOR UPDATE SKIP LOCKED` and checkpoints `pending → built → verified`, `dropped` or `failed`. A lost claim releases unstarted siblings. Changed inputs or prompt templates change `input_sha256`; reject the mismatch or deliberately reset the suite. Backfill twins before comparing paired risks. Check `build_elimination_funnel()` for how many cases disappeared at each stage.

## Read a scorecard {#scorecards}

Of 10 requested trials, eight are valid and verified. Six pass. The two missing verdicts might be an infrastructure error and a missing answer. **Report both denominators**:

<dl class="pgc-stats">
  <div><dt>Passes among verified trials · 6/8</dt><dd>75%</dd></div>
  <div><dt>Passes among all requests · 6/10</dt><dd>60%</dd></div>
</dl>

`ScorecardRecord` separates task validity, execution, verification, outcome and release status. An `env_error`, `not_run` or `unverified_answer` is not a model failure. Never fill a missing answer with the reference. An invalid task marked as passed blocks release.

### Did it ever work, or did it always work?

Take four valid, verified attempts on one task, three successful. Every possible pair contains **at least one** success (`pass@2`), but just three of six pairs contain **two** successes (`pass^2`).

```python
from pgcompany.evaluation.reliability import unbiased_pass_at_k, unbiased_pass_pow_k

print(unbiased_pass_at_k(n=4, c=3, k=2))   # 1.0
print(unbiased_pass_pow_k(n=4, c=3, k=2))  # 0.5
```

`compute_reliability_report()` returns `None` for a scenario with fewer than `k` eligible trials. The scalar functions above require `1 <= k <= n`.

Offline semantic judges can compare answers in both orders, with model names hidden and calibration against a golden set. Disagreements go to review. A judge cannot override a failed required proposition or set the online SQL reward.

**Next:** [Inspect the scorecard APIs](../reference/api.md#reliability) · [Compare the scripted controls](../benchmarks.md#diagnostics)
