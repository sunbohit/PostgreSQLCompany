---
title: 首页
description: 在单个 PostgreSQL 17 数据库中运行真实多部门模拟公司，用确定性 SQL 评测、诊断并 RLVR 训练企业级 AI Agent。
hide:
  - navigation
  - toc
hide_title: true
---

<div class="pgc-hero-banner" markdown>
![PostgreSQLCompany — 在 PostgreSQL 17 内运行模拟公司](assets/images/wordmark-light.svg#only-light)
![PostgreSQLCompany — 在 PostgreSQL 17 内运行模拟公司](assets/images/wordmark-dark.svg#only-dark)
</div>

**在单个 PostgreSQL 17 数据库里跑起一家真实的多部门模拟公司**——内置组织架构、权限体系、消息、文档、Pull Request 与采购单——用确定性 SQL 替代不稳定的 LLM 裁判，来**评测、诊断和 RL 训练企业级 AI Agent**。

<div class="pgc-quote-banner" markdown>
**10 秒看懂为什么需要它：** `13:00` 时，分析师 Maya 有权查阅机密预算上限（`$145,000`）；`14:00` 时她被移出财务组；`14:30` 时让 AI Agent 接替 Maya 回答预算问题并更新交付计划。普通沙盒会静默退回吐出 `13:00` 旧版、通过共享 BM25 分数侧漏私有文档修改，或漏掉对无关文档的越界篡改——**PostgreSQLCompany 用 `$0` 只读 SQL 一票否决全部拦下**。
</div>

> **公司不是聊天记录，而是一个双时态、带权限隔离的 ACID 状态机。**
> **智能体负责提议，PostgreSQL 负责裁决。**

<div class="pgc-kpi-grid">
  <div class="pgc-kpi-card">
    <div class="pgc-kpi-value">0.35 s / $0</div>
    <div class="pgc-kpi-label">PyPI v0.1.1 · 零 Key 极速体验</div>
    <div class="pgc-kpi-sub"><code>pip install pgcompany</code> + <code>pgcompany-db-upgrade</code> · 8.86 s 合成 20 家公司</div>
  </div>
  <div class="pgc-kpi-card pgc-kpi-emerald">
    <div class="pgc-kpi-value">3 个行业 · 446 项测试</div>
    <div class="pgc-kpi-label">扩展新行业零内核改动</div>
    <div class="pgc-kpi-sub">知识协作 · 软件工程 · 供应链（30 工具）+ 可选检索与分页工具</div>
  </div>
  <div class="pgc-kpi-card">
    <div class="pgc-kpi-value">0.077 ms / 0 漂移</div>
    <div class="pgc-kpi-label">双时态权限与同库检索</div>
    <div class="pgc-kpi-sub">0 撤权回退 · 0.000000 BM25 侧信道 · 1 万文档热检索 36.0 ms</div>
  </div>
  <div class="pgc-kpi-card pgc-kpi-emerald">
    <div class="pgc-kpi-value">110.4 steps/s · 0 B 复制</div>
    <div class="pgc-kpi-label">OpenEnv/MCP · 池化 Overlay</div>
    <div class="pgc-kpi-sub">64 并发隔离 Rollout · 0 <code>pg_class</code> 膨胀 · Parquet RFT/DPO 工厂</div>
  </div>
</div>

[两分钟上手（`pip install`）](getting-started/quickstart.md){ .md-button .md-button--primary }
[看懂双时态权限](getting-started/concepts.md){ .md-button }
[评测任务生成与刻面](guides/task-authoring-and-facets.md){ .md-button }
[查看实证基准](benchmarks.md){ .md-button }

---

## PostgreSQLCompany 如何守住一整轮 Agent 执行

你可以把它理解为**企业职场版的 SWE-bench（容器 + Git + pytest）**：接入任意外部 Agent Harness 或 RL 训练栈，权限隔离、时间边界、乐观锁、资源互斥与 `$0` 确定性验卷全部由 PostgreSQL 17 强制裁决。

![图 1：Project Meridian 核心安全与验证机制](assets/images/mechanism-light.svg#only-light)
![图 1：Project Meridian 核心安全与验证机制](assets/images/mechanism-dark.svg#only-dark)
<p class="pgc-caption">图 1. 在 Project Meridian 黄金基准轨迹上的端到端防线：双时态撤权、零侧信道 BM25、零拷贝分叉与附带损伤 SQL 验收。</p>

---

## 核心差异化对比

业界评测沙盒通常把**非结构化检索（RAG）**与**结构化事务执行**割裂开来。PostgreSQLCompany 将四项硬能力统一进同一个关系事务内核：

| 维度 | Prompt / JSON 多主体沙盒 | 静态 RAG 语料库 | OS / 浏览器虚拟机 | **PostgreSQLCompany** |
|---|---|---|---|---|
| **状态一致性** | 内存字典尽力而为 | 只读语料 | 真实应用/系统容器 | **PG 17 ACID + GiST + Fencing** |
| **时间与回放模型** | 墙上时钟或轮次索引 | 静态或单一时间戳 | 墙上时钟顺序执行 | **四时间坐标双时态 `(S, T)`** |
| **权限与检索耦合** | Prompt 提示词过滤 | 召回后过滤或未建模 | 应用原生账号 | **库内 `O(1)` 权限 + 可见集 BM25** |
| **验收裁判** | LLM 裁判 / 定性评估 | 答案匹配 / 量表 | UI/DOM 或应用断言 | **三联只读 SQL + 五表附带损伤否决** |
| **高并发 RL Rollout** | 全局状态易污染 | 不适用 | VM 重置沉重脆弱 | **池化 `UNLOGGED` Overlay（`110.4 steps/s`）** |

---

## 选择你的入口

项目采用**“一个共享极简核心 + 两条物理可解耦路径”**架构，通过 `pyproject.toml` extras 按需独立安装，互不绑架：

<div class="grid cards" markdown>

-   :material-rocket-launch-outline:{ .lg .middle } **两分钟零 Key 上手（`pgcompany[core]`）**

    ---

    单容器 Docker Compose 拉起 PG 17，零 API Key 完成多行业公司合成、权限混合检索、受约束写入与 SQL 验卷。

    [:octicons-arrow-right-24: 快速上手指南](getting-started/quickstart.md)

-   :material-shield-lock-outline:{ .lg .middle } **核心原理与硬不变量**

    ---

    配图拆解四层事实分离、二维 `(S, T)` 双时态权限、零侧信道 BM25 与“零事务等待 LLM”五合一提交流水线。

    [:octicons-arrow-right-24: 阅读核心原理](getting-started/concepts.md)

-   :material-flask-outline:{ .lg .middle } **路径 A：RLVR 与池化 Overlay（`pgcompany[env]`）**

    ---

    程序化批量合成正交轻公司、从任意冻结 PG 公司自动抽题、在池化 `UNLOGGED` 槽位上跑 64+ 并发隔离 Rollout，并输出五类失败诊断表。

    [:octicons-arrow-right-24: 路径 A 指南](guides/rlvr-and-overlay.md)

-   :material-domain:{ .lg .middle } **路径 B：长周期仿真与控制面（`pgcompany[platform]`）**

    ---

    驱动多厂商 LLM 运行离散虚拟时间模拟，支持三层记忆、原子五步初始化、零拷贝跨季续写、受限 Director 与双透镜只读透视器。

    [:octicons-arrow-right-24: 路径 B 指南](guides/simulation-and-ops.md)

</div>

!!! info "当前进展（`pgcompany v0.1.1` 已发布 PyPI · `446` 项 CI 测试全绿）"
    **`pgcompany 0.1.1`** 已正式上线 [PyPI](https://pypi.org/project/pgcompany/)，支持随包迁移（`pgcompany-db-upgrade`）与 PEP 561 `py.typed`。**共享确定性核心**（3 套内置行业包、双时态 ACL、同库混合检索、`EvidenceBundle`、零拷贝 `fork_company()`、三联 SQL Verifier）、**完整路径 A RLVR 全栈**（程序化合成、8 槽池化 `UNLOGGED` Overlay、纯标准库 OpenEnv HTTP/WS 与 MCP `2025-06-18` Gym 服务、可选 `search_records` / `read_record_page` 与诚实 `read_scope`、`ToolShellRandomizer`、Parquet RFT/DPO 数据工厂）、以及**路径 B** 的多模型虚拟时间运行时、受限 Director/Inspector 与**双透镜四路径评测任务生成和非阻断四维 `QualityFacets`** 均已落地并通过 PostgreSQL 17 CI 验证（共 **`446` 项测试**：`266` 离线单测、`162` 真机 PG 17 集成、`18` 黄金反事实验收）。后续平台演进详见[路线图](reference/cli-and-config.md#roadmap)。
