---
title: Python API Reference
description: Auto-generated typed API documentation for PostgreSQLCompany's public core, retrieval, evaluation, Track A RLVR, LLM transport, and operations interfaces.
---

# Python API Reference

These signatures come from `main`, not the latest wheel. Check the [release comparison](cli-and-config.md#roadmap) before using source-only features with PyPI 0.1.1.

---

## Contracts, Configuration & Packaged Migrations (`pgcompany.contracts`, `pgcompany.store.migrate`)

::: pgcompany.contracts.branch.BranchScope

::: pgcompany.contracts.config.load_config

::: pgcompany.store.migrate.upgrade_database

---

## Deterministic Kernel & Observation (`pgcompany.kernel`, `pgcompany.simulation`)

::: pgcompany.kernel.commit.commit_command

::: pgcompany.simulation.observe.observe

---

## Domain Packs (`pgcompany.domains`)

::: pgcompany.domains.build_default_registry

---

## Hybrid Retrieval & Evidence (`pgcompany.retrieval`)

::: pgcompany.retrieval.PgHybridRetriever

::: pgcompany.retrieval.read_record_page

::: pgcompany.retrieval.build_evidence_bundle

---

## Deterministic Verification & Agent Session (`pgcompany.evaluation`, `pgcompany.agents`)

::: pgcompany.evaluation.SQLTaskVerifier

::: pgcompany.agents.env_session.LocalEnvSession

---

## Track A: Synthesis, Pooled Overlay, OpenEnv/MCP & Data Factory (`pgcompany.env_adapters`)

::: pgcompany.env_adapters.synthesize_light_companies

::: pgcompany.env_adapters.build_counterfactual_tasks_for_company

::: pgcompany.env_adapters.extract_rl_tasks_from_company

::: pgcompany.env_adapters.OverlayStoreAdapter

::: pgcompany.env_adapters.OpenEnvServer

::: pgcompany.env_adapters.MCPToolGateway

::: pgcompany.env_adapters.ToolShellRandomizer

::: pgcompany.env_adapters.export_trajectories_parquet

::: pgcompany.env_adapters.export_rft_dataset

::: pgcompany.env_adapters.export_counterfactual_dpo_dataset

::: pgcompany.env_adapters.export_rlvr_manifest_jsonl

---

## Grounded Task Authoring, Distribution TV & Quality Facets (`pgcompany.evaluation`)

::: pgcompany.evaluation.slot_rewrite.apply_strict_slot_rewrite

::: pgcompany.evaluation.distribution.DistributionTargetSpec

::: pgcompany.evaluation.quality_facets.GroundingDepthFacet

::: pgcompany.evaluation.quality_facets.ShortcutResistanceFacet

::: pgcompany.evaluation.quality_facets.RealismAuditFacet

::: pgcompany.evaluation.quality_facets.DiscriminabilityAndBalanceFacet

::: pgcompany.evaluation.quality_facets.evaluate_paired_blind_shortcut_resistance

## Scorecards, reliability and offline calibration (`main`)

::: pgcompany.evaluation.scorecard.build_stratified_scorecard

::: pgcompany.evaluation.reliability.compute_reliability_report

::: pgcompany.evaluation.judge_calibration.calibrate_judge_on_golden_set

---

## Multi-Provider LLM Transport (`pgcompany.llm`)

::: pgcompany.llm.LLMRegistry

---

## Track B: Control Plane & Dual-Lens Inspector (`pgcompany.operations`)

::: pgcompany.operations.Director

::: pgcompany.operations.explain_visibility_gap

## Company creation, simulation and health (`main`)

::: pgcompany.simulation.facade.create_company

::: pgcompany.simulation.facade.run_company_simulation

::: pgcompany.evaluation.health_report.generate_company_health_report
