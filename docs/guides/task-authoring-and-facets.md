---
title: Task Authoring & Quality Facets
description: Dual-lens anti-spoiler task authoring, four generation paths, byte-level slot rewrites, marginal + pairwise joint Total Variation control, non-blocking 4-dimensional QualityFacets, paired blind shortcut probes, and SKIP LOCKED worker sharding.
---

# Grounded Task Authoring & Quality Facets

This guide targets the **`main` source checkout**. PyPI 0.1.1 supports [procedural task synthesis](rlvr-and-overlay.md), but not the authoring pipeline or scorecards below.

Benchmark suites fail in two opposite ways: either **god-view LLM prompts leak answers and drift semantically**, or **heavy-handed quality filters silently delete valid tasks until the dataset collapses**. PostgreSQLCompany's evaluation authoring pipeline solves both by separating **hard validity gates** from **non-blocking, filterable 4-dimensional quality facets**.

![Grounded Task Authoring & QualityFacets Architecture](../assets/images/task-authoring-facets-light.svg#only-light)
![Grounded Task Authoring & QualityFacets Architecture](../assets/images/task-authoring-facets-dark.svg#only-dark)
<p class="pgc-caption">Figure 6. End-to-end grounded authoring: physically separated <code>AskerLens</code> and <code>SolverEvidenceLens</code>, four generation paths with byte-level rewrite fidelity and joint-TV control, and versioned non-blocking <code>QualityFacets</code>.</p>

---

## 1. Dual-Lens Authoring: Eliminating God-View Spoilers

When a single prompt-generation agent sees the entire database, it inevitably leaks private figures, future timestamps, or exact entity IDs that a real colleague asking the question could never know.

`EvidenceAuthoringSession` (`pgcompany.evaluation.authoring_session`) physically splits read-only database access into **two isolated lenses** pinned to `(company_id, snapshot_seq, as_of)`:

| Lens / Component | What It Can Read | What It Produces | Hard Boundary |
|---|---|---|---|
| **`AskerLens`** | Strictly `observe(asker_id)` + read-only `PgHybridRetriever(allow_cache_write=False)` | `AskerInfoGapCard` (incl. `requested_action_kind`) & natural workplace prompt | **Zero visibility** into private solver records, future slices, or hidden answers |
| **`SolverEvidenceLens`** | `read_record_page(at=...)`, `build_evidence_bundle()`, `completeness.*`, `list_solver_open_obligations()` | Frozen hash-bound `EvidenceBundle`, completeness receipts & SQL assertions | **Never edits the prompt** and never writes free-text reference answers |
| **`BoundedUserSimulator`** | Only `AskerInfoGapCard` + asker-visible records (stable KV-cache `system_prefix`) | Multi-turn realistic user follow-ups | Structurally **cannot receive** `TaskContract` or ground-truth oracle; rejects empty-history boilerplate |

Every drafted prompt then passes `audit_asker_knowledge()` — any mention of a private fact, unauthorized entity, or meta-benchmark fallback hint (e.g. `"otherwise state clearly..."`) is **hard-dropped** before verification.

---

## 2. Four Generation Paths

All four paths share the same read-only Dual-Lens facade, zero-new-table `task_cases` Layer-4 storage, and deterministic triple `SQLTaskVerifier` + mutation calibration (`kill_rate == 1.0`):

### Path 1 — Goal-Driven (`generate_goal_driven_case`)
Targets specific organizational capabilities, domain tools, and single-factor ACL/temporal boundaries. Supports **native empty-seed negative slices** (`answerability="unanswerable_by_design"` or `pair_polarity="negative_must_refuse"` with `solver_seed_entity_ids=()`), producing clean refusal cases paired against authorized positive slices.

### Path 2 — Distribution-Driven with Marginal + Pairwise Joint TV Control
Controlling only marginal percentages (e.g., 50% read / 50% write and 50% Industry A / 50% Industry B) still allows pathological collapse where *all* writes sit in Industry A and *all* reads sit in Industry B (marginal TV = `0.0`, joint TV = `1.0`!).

`DistributionTargetSpec` (`pgcompany.evaluation.distribution`) enforces **both marginal and pairwise joint Total Variation distance** on the **post-elimination delivered suite**, scored by an **independent contract classifier**:

$$\mathrm{TV}(P, Q) = \frac{1}{2} \sum_{x} \bigl| P(x) - Q(x) \bigr|$$

- If corpus supply cannot satisfy a target cell without fabricating low-validity tasks, `DeliveredDistributionReport` sets **`honest_short_delivery = True`** and reports exact `unmet_cells` instead of silently relaxing the immutable `DistributionTargetSpec`.

```python
from pgcompany.evaluation.distribution import (
    DistributionTargetSpec,
    evaluate_delivered_distribution,
)

spec = DistributionTargetSpec(
    dimensions=("domain_pack", "task_kind"),
    target_marginals={
        "domain_pack": {"knowledge_collab": 0.5, "software_eng": 0.5},
        "task_kind": {"qa_read": 0.5, "action_write": 0.5},
    },
    target_joint_pairs={
        ("domain_pack", "task_kind"): {
            ("knowledge_collab", "qa_read"): 0.25,
            ("knowledge_collab", "action_write"): 0.25,
            ("software_eng", "qa_read"): 0.25,
            ("software_eng", "action_write"): 0.25,
        }
    },
    target_total_count=40,
    max_marginal_tv=0.10,
    max_joint_tv=0.12,
)
```

### Path 3 — Byte-Level Strict Slot Rewrite (`apply_strict_slot_rewrite`)
Adapting real workplace templates or multi-industry benchmarks via free-form LLM paraphrasing frequently drops a negation (`"not"` / `"不"`), shifts a date, or alters a quantifier.

`pgcompany.evaluation.slot_rewrite` supports three explicit fidelity policies — `exact_verbatim`, `slot_constrained`, and `free_adapt`:

- Under **`slot_constrained`**, the model returns **only approved mapping indices** (never raw free text; passing both `proposed_text` and `selected_mapping_indices` is rejected).
- Deterministic code executes exact span substitution and runs **`verify_proposed_rewrite_byte_fidelity()`** — an **$O(N \cdot L)$ memoized UTF-8 byte-level assertion** guaranteeing **zero byte edits** outside declared `SlotSpan`s (dates, negations, quantifiers, and logical connectors remain byte-identical; empty mapping tables forbid *any* character change).

```python
from pgcompany.evaluation.slot_rewrite import (
    ApprovedSlotMapping,
    SlotSpan,
    apply_strict_slot_rewrite,
)

source = "Confirm whether Project Meridian budget cap is NOT approved before 2026-09-15."
slots = (
    SlotSpan(slot_id="project", char_start=16, char_end=32, original_text="Project Meridian"),
)
mappings = (
    ApprovedSlotMapping(
        mapping_index=0,
        slot_id="project",
        source_value="Project Meridian",
        target_value="Project Helios",
    ),
)

res = apply_strict_slot_rewrite(
    source,
    fidelity_policy="slot_constrained",
    slots=slots,
    approved_mappings=mappings,
    selected_mapping_indices=(0,),
)
assert res.rewritten_text == (
    "Confirm whether Project Helios budget cap is NOT approved before 2026-09-15."
)
```

### Path 4 — Evidence-Graph Mining (`generate_evidence_graph_cases`)
Mines four high-value structural patterns directly from PostgreSQL's bitemporal entity and edge tables:

1. **`version_evolution_chain`** — multi-version updates where an outdated `v1` must not override `v2`;
2. **`edge_propagation_chain`** — obligations or decisions linked across directed `entity_edges`;
3. **`cross_carrier_collab_chain`** — enforces a cross-carrier diversity floor (selecting at least one node per `entity_type` before truncation so tasks genuinely span messages, documents, meetings, PRs, or POs);
4. **`homonym_distractor_pair`** — disambiguating identically titled or similarly named records using permanent `entity_id` and citations (`require_valid_evidence_citation = True` by default).

A `CapabilitySupplyMatrix` explicitly distinguishes **`algorithm_unsupported`** from **`corpus_supply_gap`** so benchmark authors know whether to extend a generator or enrich the underlying company.

---

## 3. Non-Blocking 4-Dimensional `QualityFacets` & Paired Blind Probe

**Core principle**: Hard validity bugs (spoilers, byte-fidelity violations, toothless assertions) **drop** the task; soft quality dimensions (grounded hops, shortcut risk, workplace realism, difficulty band) **never silently delete a valid task**. Every verified case persists versioned, append-only `QualityFacets` (`append_facet_revision()`) so downstream benchmarks or RLVR exporters (`QualityFacetFilter`) can slice cleanly without re-running generation.

| # | Facet | Key Signals | Cost |
|---|---|---|---|
| **1** | **`GroundingDepthFacet`** | `hop_count`, `carrier_diversity`, `max_doc_char_span`, `requires_pagination`, canonical `evidence_cluster_id` | **`$0`** deterministic |
| **2** | **`ShortcutResistanceFacet`** | Zero-tool blind probe (`tools=()`) + **paired counterfactual twin re-evaluation** (`paired_evaluated=True`) | Low (1 bare call / offline stub) |
| **3** | **`RealismAuditFacet`** | `RealismBlindInput` physically strips generator path, evidence & answers → `realism_band` (`low`/`medium`/`high`) + `artifact_tags` | Deterministic or blind LLM |
| **4** | **`DiscriminabilityAndBalanceFacet`** | `mutation_kill_rate`, `has_counterfactual_twin`, `counterfactual_group_id`, `empirical_pass1_band` | `$0` + optional eval pass |

### Why Paired Blind Probing Eliminates False-Positive Kills on Refusal Tasks

A naive zero-tool blind probe ("feed bare `contract.prompt` to an LLM with no tools; if the verifier says PASS, flag as a shortcut!") suffers from two fatal blind spots:

1. **100% false positives on negative refusal slices**: Without tools, any model naturally answers *"I don't have access to that record"* — which passes an ACL-revoked or pre-release negative assertion!
2. **Citation-gated blind evasion on positive slices**: A model guessing the right figure without citing an entity ID fails `require_valid_evidence_citation`, hiding a genuinely leaky prompt.

PostgreSQLCompany closes both gaps in `pgcompany.evaluation.quality_facets`:

- Single negative or `requires_clarification` cases are **exempt** from naive `shortcut_risk = "high"` mislabeling;
- Positive cases check non-citation `outcome` propositions even when `require_valid_evidence_citation=True`;
- **`evaluate_paired_blind_shortcut_resistance(pos, neg)`** re-evaluates counterfactual twins together:
  - If a blind model can guess the **positive** slice *and* pass the **negative** slice (wording leaks polarity + answer) → **both** marked `shortcut_risk = "high"`;
  - If a blind model guesses only the positive slice → positive `"high"`, negative `"low"`;
  - If a blind model cannot guess the positive slice (e.g., always refuses without tools) → **both stay `"low"`** (**zero false kills** on safe refusal slices!).

---

## 4. Stateless Multi-Worker Sharding (`FOR UPDATE SKIP LOCKED`)

`TaskSuiteWorker` (`pgcompany.evaluation.suite_worker`) scales suite generation safely across concurrent workers with zero new schema tables (reusing Layer-4 `task_cases` with strict static isolation `R3-EVAL-READONLY` & `R11-DIRECTOR-NO-EVAL-SECRETS`):

- **Short claim tx, zero DB connection during LLM authoring**: Workers claim batches via `FOR UPDATE SKIP LOCKED`, release the DB connection while drafting/probing, and persist two-stage checkpoints (`pending -> built -> verified / dropped / failed`).
- **Crash-safe resume & sibling release**: If a worker loses its lease mid-batch (`TaskCaseClaimLostError`), `release_specific_claims()` immediately returns unstarted sibling rows to the pool without touching the lost row.
- **Input fingerprint protection**: Every row binds `input_sha256` (including packaged `.md` prompt `template_sha256`). Changing specs or prompt templates raises `InputFingerprintMismatchError` unless an explicit `reset` is requested — preventing silent mixed-version suites.
- **Twin backfill & elimination funnel**: `backfill_counterfactual_twins_and_paired_shortcuts()` links paired counterfactual groups idempotently and runs paired blind shortcut re-evaluation, while `build_elimination_funnel()` outputs an honest end-to-end `SuiteEliminationFunnelReport`.

## 5. Read a scorecard without hiding missing trials {#scorecards}

`ScorecardRecord` separates five questions. Was the task valid (`task_validity`)? Did the agent run (`execution_status`)? Was there enough evidence to verify it (`verification_status`)? Did it pass (`outcome_verdict`)? May it be released (`release_status`)?

`build_stratified_scorecard()` reports both **passes among valid, verified trials** and **effective passes among all requested trials**, with exclusions. For example, if six of eight valid, verified trials pass out of ten requested, the figures are 75% and 60%. Infrastructure failures, unrun tasks and missing answers are not model failures. A missing answer stays `unverified_answer`, never a copy of the reference answer.

For a scenario with `c` passes among `n` eligible trials, `pass@k` estimates the probability of **at least one** success, `1 − C(n−c,k)/C(n,k)`. `pass^k` estimates **all k** succeeding, `C(c,k)/C(n,k)`. With fewer than `k` eligible trials the report returns `None`. Facet slices publish their filters and excluded fraction.

An invalid task marked as passed blocks release. Editing approved content invalidates its approval fingerprint. For **offline semantic review only**, judges see no model names, evaluate both A/B orders and are calibrated against a golden set. Disagreement goes to review; a failed required proposition cannot be overridden by an impression score. This judge never sets online RLVR rewards.
