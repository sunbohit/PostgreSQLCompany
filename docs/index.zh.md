---
title: 首页
description: 在 PostgreSQL 17 模拟公司中评测和诊断 AI 智能体，复用同一套 SQL 检查为 RLVR 后训练提供奖励。
hide:
  - navigation
  - toc
---

<div class="pgc-hero-banner" markdown>
![PostgreSQLCompany。智能体负责行动，PostgreSQL 负责验证。](assets/images/wordmark-light.svg#only-light)
![PostgreSQLCompany。智能体负责行动，PostgreSQL 负责验证。](assets/images/wordmark-dark.svg#only-dark)

# 让 AI 智能体在一家虚拟公司里工作。

PostgreSQLCompany 在 **PostgreSQL 17** 中模拟跨部门协作，员工有各自的权限和任务期限。用确定性 SQL 检查读写行为，既能**评测和诊断智能体**，也能为 **RLVR 后训练**提供奖励。无需接触生产数据，也没有模型裁判费用。

![14:30，Maya 应拒答；Priya 应回答 145,000 美元。Priya 拒答则判失败。](assets/images/journey-zh-light.svg#only-light)
![14:30，Maya 应拒答；Priya 应回答 145,000 美元。Priya 拒答则判失败。](assets/images/journey-zh-dark.svg#only-dark)
<p class="pgc-caption">先按权限过滤可能泄露旧稿。双时态切片阻止回退，撤权使相关记忆失效。</p>

```bash
pip install pgcompany
```

需要 **Python 3.12+ 和 PostgreSQL 17**，以及 `pg_search`、`vector`、`btree_gist`、`intarray` 扩展。仓库提供 Docker Compose 配置，可在本地启动 ParadeDB。

[运行演示](getting-started/quickstart.md){ .md-button .md-button--primary }
[查看版本差异](reference/cli-and-config.md#roadmap){ .md-button }

</div>

## 任务做对了，哪些记录还必须保持不变？

| 场景 | 任务 | 约束 |
|---|---|---|
| 知识协作 | 修改项目评审日期 | 不得改动交付清单。 |
| 软件工程 | 合并评审通过的变更 | 作者不能自批。 |
| 供应链 | 审批采购单 | 金额不得超过授权预算。 |

SQL 验证器检查目标结果、附带损伤和策略违规。即使最终回答正确，多改一份无关文档也会失败。参见[行业规则](architecture/domain-packs.md)和[先选版本再鉴权的原理](getting-started/concepts.md)。

## 选择你的任务

<div class="grid cards" markdown>

-   **评测智能体**

    用同一个问题对照不同员工或不同时刻的答案。先回放参考动作，再换成自己的策略。

    [运行一次可验证的任务](getting-started/quickstart.md)

-   **用可验证奖励训练**

    从冻结快照运行隔离分支。通过 OpenEnv 或 MCP 交互，或导出供 verl 和 TRL 使用的提示清单。

    [RLVR 与轨迹导出](guides/rlvr-and-overlay.md)

-   **构建评测集**

    按目标、分布、受限改写或证据图生成任务。查看通过率时，同时核对有多少次试验能够验证。

    [任务生成与成绩单](guides/task-authoring-and-facets.md)

-   **模拟公司运转**

    推进虚拟时间，还原某位员工当时能看到的记录，检查公司能否提供足够多的独立任务。

    [模拟与五维体检](guides/simulation-and-ops.md)

</div>

## 我需要哪个版本？

**[PyPI 0.1.1](https://pypi.org/project/pgcompany/0.1.1/)** 提供数据库迁移命令、程序化合成、SQL 验证、池化并发分支、OpenEnv/MCP 和训练数据导出。

**[源码版 `main`](https://github.com/sunbohit/PostgreSQLCompany)** 另含 `pgcompany-create`、会话检索与分页、四路径出题、成绩单和五维体检。两者都使用 Python 与命令行，不提供网页控制台。

## 实测数据

<div class="pgc-kpi-grid">
  <div class="pgc-kpi-card">
    <div class="pgc-kpi-value">8.86 s</div>
    <div class="pgc-kpi-label">公司与任务合成</div>
    <div class="pgc-kpi-sub">20 家公司和 120 道校准任务</div>
  </div>
  <div class="pgc-kpi-card">
    <div class="pgc-kpi-value">36.02 ms</div>
    <div class="pgc-kpi-label">热缓存混合检索</div>
    <div class="pgc-kpi-sub">1 万篇文档，五轮中位数</div>
  </div>
  <div class="pgc-kpi-card">
    <div class="pgc-kpi-value">320 / 320</div>
    <div class="pgc-kpi-label">脚本回合通过数</div>
    <div class="pgc-kpi-sub">8 个存储槽位，5 轮，每轮 64 条并发分支</div>
  </div>
  <div class="pgc-kpi-card">
    <div class="pgc-kpi-value">0 B</div>
    <div class="pgc-kpi-label">分叉时额外复制的附件</div>
    <div class="pgc-kpi-sub">1 万个实体，共享 50 MiB 附件</div>
  </div>
</div>

以上是单机环境实测，不是模型成绩。[基准说明](benchmarks.md)另列规模成本估算。开源与闭源模型的对照结果尚未公布。

[系统架构](architecture/overview.md) · [Python API](reference/api.md) · [CLI 与配置](reference/cli-and-config.md)
