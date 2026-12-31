---
title: Python API 参考
description: 由 src/pgcompany/ 强类型源码自动生成的 PostgreSQLCompany 公开 Python API 文档。
---

# Python API 参考

以下签名来自 `main`，不代表当前 wheel。使用 PyPI 0.1.1 时，请先查看[版本对照表](cli-and-config.md#roadmap)，确认哪些功能仅在源码版提供。

---

## 数据契约、严格配置与随包迁移（`pgcompany.contracts`、`pgcompany.store.migrate`）

::: pgcompany.contracts.branch.BranchScope

::: pgcompany.contracts.config.load_config

::: pgcompany.store.migrate.upgrade_database

---

## 确定性内核与只读观察（`pgcompany.kernel`、`pgcompany.simulation`）

::: pgcompany.kernel.commit.commit_command

::: pgcompany.simulation.observe.observe

---

## 行业领域包（`pgcompany.domains`）

::: pgcompany.domains.build_default_registry

---

## 同库混合检索与证据包（`pgcompany.retrieval`）

::: pgcompany.retrieval.PgHybridRetriever

::: pgcompany.retrieval.read_record_page

::: pgcompany.retrieval.build_evidence_bundle

---

## 确定性 SQL 验卷与会话协议（`pgcompany.evaluation`、`pgcompany.agents`）

::: pgcompany.evaluation.SQLTaskVerifier

::: pgcompany.agents.env_session.LocalEnvSession

---

## 路径 A：程序化合成、池化 Overlay、OpenEnv/MCP 与轨迹工厂（`pgcompany.env_adapters`）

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

## 评测任务生成、联合分布 TV 与质量刻面（`pgcompany.evaluation`）

::: pgcompany.evaluation.slot_rewrite.apply_strict_slot_rewrite

::: pgcompany.evaluation.distribution.DistributionTargetSpec

::: pgcompany.evaluation.quality_facets.GroundingDepthFacet

::: pgcompany.evaluation.quality_facets.ShortcutResistanceFacet

::: pgcompany.evaluation.quality_facets.RealismAuditFacet

::: pgcompany.evaluation.quality_facets.DiscriminabilityAndBalanceFacet

::: pgcompany.evaluation.quality_facets.evaluate_paired_blind_shortcut_resistance

## 成绩单、可靠性与离线裁判校准（`main`）

::: pgcompany.evaluation.scorecard.build_stratified_scorecard

::: pgcompany.evaluation.reliability.compute_reliability_report

::: pgcompany.evaluation.judge_calibration.calibrate_judge_on_golden_set

---

## 多厂商 LLM 传输层（`pgcompany.llm`）

::: pgcompany.llm.LLMRegistry

---

## 路径 B：受限控制面与双透镜透视器（`pgcompany.operations`）

::: pgcompany.operations.Director

::: pgcompany.operations.explain_visibility_gap

## 创建公司、运行模拟与体检（`main`）

::: pgcompany.simulation.facade.create_company

::: pgcompany.simulation.facade.run_company_simulation

::: pgcompany.evaluation.health_report.generate_company_health_report
