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

冻结同一家公司，每轮运行 64 个并发分支，连续五轮。每轮共用 8 个预建槽位中的一个，下一轮换槽。**320 个脚本回合全部通过**。各分支审批同一笔申请、编辑同一份文档、预订同一时段的同一间会议室，互不影响。

| 指标 | 结果 | 计时口径 |
|---|---:|---|
| 预热后单步（p50） | 23.05 毫秒 | 无争用，扣除连接池等待时间 |
| 突发吞吐 | 110.4 步/秒 | 全部客户端合计，不含模型推理 |
| 最慢槽位回收 | 44.24 毫秒 | 批次清理耗时，并非每步开销 |

**均摊每步 9.05 毫秒是吞吐量的倒数**，不是一个客户端实际等待的时间。压测脚本的客户端连接池上限为 24，并发请求可能排队。本次运行未改变基础公司，没有新增系统目录对象，结束时无叠加表残留行或空闲事务。

### 哪些操作算一步？ {#rollout-timing}

[压测脚本](https://github.com/sunbohit/PostgreSQLCompany/blob/main/benchmarks/bench_overlay_rollout.py)分别计时 `read_record`、`approve_request`、`publish_document`、`schedule_meeting` 和一次独立的词法检索（`enable_vector=False`）。上表的中位数取自预热后单个无争用回合里的这五次操作，**既不是重置耗时，也不是纯写中位数**。

**吞吐量**用计时操作总数除以各轮实际总耗时。分配分支、`reset()`、最终回复、`verify()`、`release()` 和批次清理都计入整轮耗时，不计入单步计时。

**写后是否刷新？** `LocalEnvSession` 默认使用 `refresh_observation_on_write=True`：操作已提交或已排期且带有提交序号时，会重新执行 `observe()`。本次压测设为 `refresh_observation_on_write=False`，写入照常执行并返回回执，但这一步沿用上次观察。验证器仍会核对写入后的状态。

**复现时注明宿主环境。** Linux 原生 PostgreSQL 17 与 Windows 或 macOS 客户端跨虚拟机网络访问 Docker Desktop，单次往返开销可能不同。比较吞吐与延迟时，请一并报告宿主系统、客户端与数据库的部署位置、连接池上限、并发数和缓存状态。

### 五项延迟分项拆解（`--breakdown`） {#rollout-breakdown}

```bash
uv run python benchmarks/bench_overlay_rollout.py --breakdown --breakdown-iterations 10
```

以下数据在 [adf50b4](https://github.com/sunbohit/PostgreSQLCompany/commit/adf50b4)（`v0.3.0` 基线）上实测，宿主为 **Windows 11（AMD64，16 核）** 跨虚拟机网络访问 **Docker Desktop 中的 PostgreSQL 17.12（`17.12-1.pgdg13+1`）**（连接池上限 `8`、`rlvr_high_entropy` 共 `57` 个实体、并发 `1`）：

| 分项 | 样本数 | P50 (ms) | P95 (ms) | P99 (ms) | 均值 (ms) |
|---|---:|---:|---:|---:|---:|
| `reset_branch_ms` | 10 | 33.22 | 55.53 | 55.53 | 35.32 |
| `step_write_fast_ms`（`refresh=False`） | 10 | 36.27 | 42.82 | 42.82 | 35.94 |
| `step_write_full_refresh_ms`（`refresh=True`） | 10 | 53.48 | 92.44 | 92.44 | 57.06 |
| `step_search_bm25_ms` | 10 | 19.26 | 32.19 | 32.19 | 20.55 |
| `verify_and_release_ms` | 10 | 35.58 | 53.25 | 53.25 | 38.85 |

完整性校验：`pg_class_delta=0`、`base_company_unchanged=True`、`max_idle_in_txn=0`、`final_overlay_rows=0`，批次回收 `truncate_slot_ms=344.94`（一次性批量清理，并非单步开销）。关闭写后刷新观察（`refresh_observation_on_write=False`）在该宿主上将单步写入 P50 降低了 **32%**，同时保持后续读取与 SQL 验证完全准确。无虚拟机网络跳数的原生 Linux PostgreSQL 17 宿主通常具有更低的往返延迟。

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

在 [6b8928a](https://github.com/sunbohit/PostgreSQLCompany/commit/6b8928a)（`v0.3.1` 基线）上，**593 项测试通过**：[370 项离线单测](https://github.com/sunbohit/PostgreSQLCompany/actions/runs/53154126285)，以及 [205 项 PostgreSQL 集成测试和 18 项验收测试](https://github.com/sunbohit/PostgreSQLCompany/actions/runs/53154126405)。[在本地运行检查](reference/cli-and-config.md#local-ci)。
