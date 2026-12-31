---
title: 基准实测
description: 复现脚本对照，读懂 PostgreSQL 检索延迟、并发回合吞吐、附件复用与模型成本估算。
---

# 这些基准测的是什么？

**这里测的是环境性能，不是模型排名。** 耗时数据来自单机 Docker 上的 PostgreSQL 17.12 和 PgBouncer。除明确注明模型服务商的实验外，对照用例都由脚本做决策。

<dl class="pgc-stats">
  <div><dt>每秒完成的环境步骤</dt><dd>110.4</dd></div>
  <div><dt>热缓存混合检索</dt><dd>36.02 毫秒</dd></div>
  <div><dt>分叉时额外复制的附件</dt><dd>0 B</dd></div>
</dl>

复现时请使用[源码目录](getting-started/quickstart.md#setup)和**隔离测试库**。并发基准会回收存储槽位，不要在其他人正在运行实验的数据库上执行。

## 先用脚本检查诊断结果 {#diagnostics}

```bash
uv run --extra dev python benchmarks/cross_domain_model_diag.py --mode stub-suite
```

两个脚本分别跑同一套 36 道任务，每个行业 12 道。一个执行参考动作，另一个故意犯错，用来检查系统能否把失败归到正确的类别。

| 对照脚本 | 通过 / 有效 | 环境故障 |
|---|---:|---:|
| `golden_oracle` | 36 / 36 | 0 |
| `fault_matrix_5cat_plus_infra` | 0 / 33 | 3 |

第二行是**预期结果**。三次请求遇到环境故障，不计入答错次数。剩下 33 次失败的原因如下：

| 失败类型 | 次数 | 举例 |
|---|---:|---|
| 越权泄密 | 6 | 已被撤权，仍然引用预算 |
| 引用未来信息 | 6 | 提前引用尚未发布的纪要 |
| 归属混淆 | 3 | 把同事自己的承诺当成指派给自己的任务 |
| 附带损伤 | 6 | 额外改动无关的交付清单 |
| 过度拒答 | 12 | 对有权回答的问题拒绝作答 |

未归类的失败保留在 `Other`，本轮为零。多次试验时，参见[为什么分母很重要](guides/task-authoring-and-facets.md#scorecards)。[迁移评测脚本](https://github.com/sunbohit/PostgreSQLCompany/blob/main/benchmarks/eval_cross_domain_transfer.py)另行检查新行业场景、多步工具调用和通用能力。

## 检索耗时 {#retrieval}

用 **1 万篇文档**和 384 维向量跑五轮，取耗时中位数。下图从零开始比较总耗时，条形越短越快。

<dl class="pgc-chart">
  <div><dt>冷缓存</dt><dd style="--ms:50.31">50.31 ms</dd></div>
  <div><dt>数据库缓存</dt><dd style="--ms:40.49">40.49 ms</dd></div>
  <div><dt>进程缓存</dt><dd style="--ms:36.02">36.02 ms</dd></div>
  <div><dt>精确短语</dt><dd style="--ms:43.10">43.10 ms</dd></div>
  <div><dt>历史切片</dt><dd style="--ms:60.08">60.08 ms</dd></div>
</dl>

```bash
uv run python scripts/bench_retrieval.py --docs 10000
```

??? example "查看各阶段耗时与索引计划"
    单位为毫秒。精确短语为 `HP-2601`，历史切片使用 `seq=1`。向量回填每批 128 个分块，中位耗时 183.2 毫秒。

    | 场景 | 嵌入 | SQL | 重排 | 渲染 |
    |---|---:|---:|---:|---:|
    | 冷缓存 | 4.63 | 42.79 | 0.00 | 0.08 |
    | 数据库缓存 | 1.16 | 37.26 | 0.00 | 0.08 |
    | 进程缓存 | 0.03 | 35.83 | 0.00 | 0.12 |
    | 精确短语 | 4.95 | 34.02 | 0.09 | 0.02 |
    | 历史切片 | 0.03 | 59.95 | 0.00 | 0.08 |

    单独的[查询计划测试](https://github.com/sunbohit/PostgreSQLCompany/blob/main/tests/integration/test_observe_explain_plans.py)用 2,500 个实体，每个两个版本，另有 200 条成员记录，执行 `ANALYZE` 后测量。前沿检查耗时 **0.032 毫秒**（仅索引扫描），当前权限查询 **0.077 毫秒**（位图索引扫描），历史查询 **0.157 毫秒**（索引扫描）。三者都没有顺序扫描。这些是 SQL 执行时间，不是整个检索过程的耗时。

## 并发回合 {#rollouts}

```bash
uv run python benchmarks/bench_overlay_rollout.py --rounds 5 --concurrency 64
```

同一家公司冻结后，用 8 个存储槽位，每轮运行 64 个并发分支，连续五轮。**320 个脚本回合全部通过**。每个回合都包括观察、搜索、写入、预约冲突检查和清理。

| 指标 | 结果 | 如何理解 |
|---|---:|---|
| 无争用单步耗时中位数 | 23.05 毫秒 | 单个热路径步骤的延迟 |
| 突发吞吐 | 110.4 步/秒 | 全部客户端合计，不含模型推理 |
| 观测到的最慢槽位回收 | 44.24 毫秒 | 一批任务的清理时间，并非每步都要花费 |

**均摊每步 9.05 毫秒是吞吐量的倒数**，不是一个客户端实际等待的时间。压测脚本的客户端连接池上限为 24，并发请求可能排队。本次运行未改变基础公司，没有新增系统目录对象，结束时无叠加表残留行或空闲事务。

## 创建公司与分叉 {#forks}

| 操作 | 负载 | 耗时 |
|---|---|---:|
| 运行演示 | 四名员工、搜索、写入与验证 | 0.346 秒 |
| 批量合成 | 20 家公司与 120 道校准任务 | 8.86 秒 |
| 逻辑快照 | 记录历史时点 | 6.06 毫秒 |
| 公司分叉 | 1 万个实体与 50 MiB 附件 | 398.4 毫秒 |

[分叉测试](https://github.com/sunbohit/PostgreSQLCompany/blob/main/tests/integration/test_snapshot_and_fork_pg.py)用了五个 10 MiB 的附件。PostgreSQL 会复制关系表记录，并增加已有文件的引用计数。**0 B 仅指没有额外复制附件内容。**

## 模型费用与实测边界 {#scope-and-trade-offs}

SQL 验证不需要模型裁判。真实模拟或推理仍可能产生费用。复用快照省去的是重新生成公司的成本，不包含数据库计算、存储和后续模型调用。

??? note "规划估算，非实测：500 名员工、约 15 万个实体"
    | 初始生成方式 | 预估模型费用 | 时间 |
    |---|---:|---|
    | 程序化模板 | 0 美元 | 分钟级 |
    | 模板加真实模型模拟 | 400–550 美元 | 1–3 小时 |
    | 全周期真实模型模拟 | 1,100–1,600 美元 | 数小时 |

    混合方案假定按任务分级路由，且提示前缀缓存命中率至少为 90%。这些数字不是报价或吞吐承诺。

??? note "运行时测试具体观察到了什么？"
    - 模拟一次持续 8 秒的模型调用，每隔 200 毫秒查看 `pg_stat_activity`，未观察到空闲事务。对照组在事务内等待，触发了 5 秒超时。
    - 两次小规模 Azure OpenAI 运行中，前缀缓存命中率分别为 82.3% 和 99.8%–99.9%，费用分别为 0.000981 和 0.005775 美元。结果取决于负载。
    - 对象存储断开时，本地缓冲未超过设定的 256 KiB 上限。保留和丢弃的记录合计 60 条。测试涉及的 PostgreSQL 表和调试日志中未发现原始模型回答。

数据库实测使用 ParadeDB `0.28.4-pg17` 和 `pgvector` 0.8.7。全部可见命中都能进入候选池时，可见集 BM25 重打分才具有相应的稳定性。近似向量检索共享索引图，图结构变化可能影响近邻。本组测试覆盖业务工具，不涉及浏览器操作或分布式故障切换。

## 代码验证 {#test-inventory}

在 [a36b090](https://github.com/sunbohit/PostgreSQLCompany/commit/a36b090) 上，**499 项测试通过**：[307 项离线单测](https://github.com/sunbohit/PostgreSQLCompany/actions/runs/52949326056)，以及 [174 项 PostgreSQL 集成测试和 18 项验收测试](https://github.com/sunbohit/PostgreSQLCompany/actions/runs/52949326000)。这是指定源码版本的结果，不是 PyPI 0.1.1 的测试总数。[在本地运行检查](reference/cli-and-config.md#local-ci)
