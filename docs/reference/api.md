---
title: Python API Reference
description: Auto-generated typed API documentation for PostgreSQLCompany's public core, retrieval, evaluation, Track A RLVR, LLM transport, and operations interfaces.
---

# Python API Reference

All signatures and docstrings below are generated automatically from `src/pgcompany/` (`mypy --strict`, zero `# type: ignore`).

---

## Contracts & Configuration (`pgcompany.contracts`)

::: pgcompany.contracts.branch.BranchScope

::: pgcompany.contracts.config.load_config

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

## Track A: Synthesis, Task Extraction & Pooled Overlay (`pgcompany.env_adapters`)

::: pgcompany.env_adapters.synthesize_light_companies

::: pgcompany.env_adapters.build_counterfactual_tasks_for_company

::: pgcompany.env_adapters.extract_rl_tasks_from_company

::: pgcompany.env_adapters.OverlayStoreAdapter

---

## Multi-Provider LLM Transport (`pgcompany.llm`)

::: pgcompany.llm.LLMRegistry

---

## Track B: Control Plane & Dual-Lens Inspector (`pgcompany.operations`)

::: pgcompany.operations.Director

::: pgcompany.operations.explain_visibility_gap
