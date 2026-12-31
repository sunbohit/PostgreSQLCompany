---
title: Python API
description: 查找会话、分支、训练数据导出、模拟、成绩单与导入接口。签名从主分支代码自动生成。
---

# Python API

以下签名来自 [`main` 源码](https://github.com/sunbohit/PostgreSQLCompany/tree/main/src/pgcompany)，包括 [0.1.1 安装包](cli-and-config.md#roadmap)尚未提供的参数。要看完整示例，可以从[评测六道任务](../getting-started/quickstart.md#python)或[运行独立分支](../guides/rlvr-and-overlay.md#branches)开始。

## 会话与验证 {#sessions}

给 [LocalEnvSession](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/agents/env_session.py) 传入**获取连接的函数**。`reset()` 选定任务起点，`verify()` 使用与之匹配的任务契约。[SQL 验证器](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/evaluation/sql_verifier.py)将环境故障和业务拒绝分开处理。

::: pgcompany.agents.env_session.LocalEnvSession

::: pgcompany.evaluation.SQLTaskVerifier

::: pgcompany.env_adapters.decompose_verification_reward

## 公司与分支回合 {#rollouts}

通过 `pgcompany.env_adapters` [合成任务并创建分支](../guides/rlvr-and-overlay.md)。建议显式指定数据分组。

::: pgcompany.env_adapters.synthesize_light_companies

::: pgcompany.env_adapters.build_counterfactual_tasks_for_company

::: pgcompany.env_adapters.extract_rl_tasks_from_company

::: pgcompany.env_adapters.evaluate_tasks_sync

::: pgcompany.env_adapters.OverlayStoreAdapter

## 客户端与导出 {#exports}

选择通信方式或导出器之前，先核对[协议操作和训练格式](../guides/rlvr-and-overlay.md#clients)。

::: pgcompany.env_adapters.OpenEnvServer

::: pgcompany.env_adapters.MCPToolGateway

::: pgcompany.env_adapters.ToolShellRandomizer

::: pgcompany.env_adapters.export_trajectories_parquet

::: pgcompany.env_adapters.export_rft_dataset

::: pgcompany.env_adapters.export_counterfactual_dpo_dataset

::: pgcompany.env_adapters.export_rlvr_manifest_jsonl

## 观察与证据 {#retrieval}

[检索、阅读和收集证据](../getting-started/concepts.md#evidence)时，请使用同一家公司、员工、快照和时刻。

::: pgcompany.simulation.observe.observe

::: pgcompany.retrieval.PgHybridRetriever

::: pgcompany.retrieval.read_record_page

::: pgcompany.retrieval.build_evidence_bundle

## 内核与行业包 {#kernel}

智能体调用[业务工具](../architecture/domain-packs.md)，不直接调用 `commit_command()`。

::: pgcompany.contracts.branch.BranchScope

::: pgcompany.domains.build_default_registry

::: pgcompany.kernel.commit.commit_command

## 模拟与公司体检 {#simulation}

**仅限 `main`。** [创建公司、运行模拟并检查健康状况](../guides/simulation-and-ops.md)。如果已有事件循环，请使用 `await arun_company_simulation(...)`。

::: pgcompany.simulation.facade.create_company

::: pgcompany.simulation.facade.run_company_simulation

::: pgcompany.evaluation.health_report.generate_company_health_report

## 语料导入与归档恢复 {#imports}

**仅限 `main`。** 请先[选择输入类型](../guides/import-and-restore.md)。[文档语料](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/store/corpus_importer.py)和[公司归档](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/store/archive_importer.py)保留的权限与历史不同。

::: pgcompany.contracts.archive.ExternalCorpusFileSpec

::: pgcompany.store.corpus_importer.import_external_corpus

::: pgcompany.store.archive_importer.verify_enterprise_archive

::: pgcompany.store.archive_importer.restore_enterprise_archive
    options:
      show_docstring_description: false

::: pgcompany.store.bulk_copy.copy_entity_versions_binary

## 出题与质量 {#authoring}

**仅限 `main`。** [比较四种出题方式](../guides/task-authoring-and-facets.md#paths)。这些维度描述的是题目质量，不是智能体成绩。

::: pgcompany.evaluation.slot_rewrite.apply_strict_slot_rewrite

::: pgcompany.evaluation.distribution.DistributionTargetSpec

::: pgcompany.evaluation.distribution.evaluate_delivered_distribution

::: pgcompany.evaluation.quality_facets.GroundingDepthFacet

::: pgcompany.evaluation.quality_facets.ShortcutResistanceFacet

::: pgcompany.evaluation.quality_facets.RealismAuditFacet

::: pgcompany.evaluation.quality_facets.DiscriminabilityAndBalanceFacet

::: pgcompany.evaluation.quality_facets.evaluate_paired_blind_shortcut_resistance

## 成绩单与可靠性 {#reliability}

**仅限 `main`。** 不同实验的试验次数不同时，先[确认成绩单使用的分母](../guides/task-authoring-and-facets.md#scorecards)，再比较通过率。

::: pgcompany.evaluation.scorecard.build_stratified_scorecard

::: pgcompany.evaluation.reliability.compute_reliability_report

::: pgcompany.evaluation.reliability.unbiased_pass_at_k

::: pgcompany.evaluation.reliability.unbiased_pass_pow_k

::: pgcompany.evaluation.judge_calibration.calibrate_judge_on_golden_set

## 配置与模型 {#configuration}

参见[连接设置和费用上限](cli-and-config.md#live)。模型传输需要 `llm` 可选依赖。

::: pgcompany.contracts.config.load_config

::: pgcompany.store.migrate.upgrade_database

::: pgcompany.llm.LLMRegistry

## 操作者工具 {#operations}

这些接口供操作者[诊断问题](../guides/simulation-and-ops.md#inspector)，不要把它们作为工具提供给被测智能体。

::: pgcompany.operations.Director

::: pgcompany.operations.explain_visibility_gap
