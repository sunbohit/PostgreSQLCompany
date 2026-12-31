---
title: Python API
description: Find the Python interface for a verified episode, branch, export, simulation, scorecard or import. Signatures are generated from main.
---

# Python API

Signatures follow the [source on `main`](https://github.com/sunbohit/PostgreSQLCompany/tree/main/src/pgcompany), including parameters not in the [0.1.1 wheel](cli-and-config.md#roadmap). For a complete example, start with [six tasks](../getting-started/quickstart.md#python) or [a single branch](../guides/rlvr-and-overlay.md#branches).

## Sessions and verification {#sessions}

Pass a **connection factory** to [LocalEnvSession](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/agents/env_session.py). Pass the task anchor to `reset()` and the matching contract to `verify()`. The [SQL verifier](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/evaluation/sql_verifier.py) keeps infrastructure errors separate from business rejections.

::: pgcompany.agents.env_session.LocalEnvSession

::: pgcompany.evaluation.SQLTaskVerifier

::: pgcompany.env_adapters.decompose_verification_reward

## Companies and rollouts {#rollouts}

Use `pgcompany.env_adapters` for [task synthesis and branching](../guides/rlvr-and-overlay.md). Choose the data split explicitly.

::: pgcompany.env_adapters.synthesize_light_companies

::: pgcompany.env_adapters.build_counterfactual_tasks_for_company

::: pgcompany.env_adapters.extract_rl_tasks_from_company

::: pgcompany.env_adapters.evaluate_tasks_sync

::: pgcompany.env_adapters.OverlayStoreAdapter

## Clients and exports {#exports}

See [protocol operations and training formats](../guides/rlvr-and-overlay.md#clients) before choosing a transport or exporter.

::: pgcompany.env_adapters.OpenEnvServer

::: pgcompany.env_adapters.MCPToolGateway

::: pgcompany.env_adapters.ToolShellRandomizer

::: pgcompany.env_adapters.export_trajectories_parquet

::: pgcompany.env_adapters.export_rft_dataset

::: pgcompany.env_adapters.export_counterfactual_dpo_dataset

::: pgcompany.env_adapters.export_rlvr_manifest_jsonl

## Observation and evidence {#retrieval}

Keep the company, employee, snapshot and time consistent across [search, reading and evidence collection](../getting-started/concepts.md#evidence).

::: pgcompany.simulation.observe.observe

::: pgcompany.retrieval.PgHybridRetriever

::: pgcompany.retrieval.read_record_page

::: pgcompany.retrieval.build_evidence_bundle

## Kernel and domain packs {#kernel}

Agents call [business tools](../architecture/domain-packs.md), not `commit_command()` directly.

::: pgcompany.contracts.branch.BranchScope

::: pgcompany.domains.build_default_registry

::: pgcompany.kernel.commit.commit_command

## Simulation and health {#simulation}

**`main` only.** [Create a company, run it and inspect its health](../guides/simulation-and-ops.md). In an existing event loop, await `arun_company_simulation()`.

::: pgcompany.simulation.facade.create_company

::: pgcompany.simulation.facade.run_company_simulation

::: pgcompany.evaluation.health_report.generate_company_health_report

## Imports and archives {#imports}

**`main` only.** [Choose the right input](../guides/import-and-restore.md). A [document corpus](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/store/corpus_importer.py) and a [company archive](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/store/archive_importer.py) preserve different access and history information.

::: pgcompany.contracts.archive.ExternalCorpusFileSpec

::: pgcompany.store.corpus_importer.import_external_corpus

::: pgcompany.store.archive_importer.verify_enterprise_archive

::: pgcompany.store.archive_importer.restore_enterprise_archive
    options:
      show_docstring_description: false

::: pgcompany.store.bulk_copy.copy_entity_versions_binary

## Authoring and quality {#authoring}

**`main` only.** [Compare the four paths](../guides/task-authoring-and-facets.md#paths). The quality dimensions describe a task, not the agent’s performance.

::: pgcompany.evaluation.slot_rewrite.apply_strict_slot_rewrite

::: pgcompany.evaluation.distribution.DistributionTargetSpec

::: pgcompany.evaluation.distribution.evaluate_delivered_distribution

::: pgcompany.evaluation.quality_facets.GroundingDepthFacet

::: pgcompany.evaluation.quality_facets.ShortcutResistanceFacet

::: pgcompany.evaluation.quality_facets.RealismAuditFacet

::: pgcompany.evaluation.quality_facets.DiscriminabilityAndBalanceFacet

::: pgcompany.evaluation.quality_facets.evaluate_paired_blind_shortcut_resistance

## Scorecards and reliability {#reliability}

**`main` only.** [Read a scorecard](../guides/task-authoring-and-facets.md#scorecards) before comparing pass rates across different trial counts.

::: pgcompany.evaluation.scorecard.build_stratified_scorecard

::: pgcompany.evaluation.reliability.compute_reliability_report

::: pgcompany.evaluation.reliability.unbiased_pass_at_k

::: pgcompany.evaluation.reliability.unbiased_pass_pow_k

::: pgcompany.evaluation.judge_calibration.calibrate_judge_on_golden_set

## Configuration and models {#configuration}

See [connection settings and spending limits](cli-and-config.md#live). Model transport requires the `llm` extra.

::: pgcompany.contracts.config.load_config

::: pgcompany.store.migrate.upgrade_database

::: pgcompany.llm.LLMRegistry

## Operator tools {#operations}

Use these for [diagnosis](../guides/simulation-and-ops.md#inspector), not as tools for the agent being evaluated.

::: pgcompany.operations.Director

::: pgcompany.operations.explain_visibility_gap
