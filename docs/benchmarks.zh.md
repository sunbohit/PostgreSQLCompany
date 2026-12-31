---
title: 实证基准
description: 真实 PostgreSQL 17 实测数据：64 并发 UNLOGGED Overlay 压测、1 万文档混合检索延迟、O(1) 双时态 EXPLAIN、零拷贝分叉、真机 LLM 前缀缓存与 500 人企业成本模型。
---

# 实证基准与成本账本

以下所有数据库实测数据均采集于单机 Docker **PostgreSQL 17.12**（`paradedb/paradedb:0.28.4-pg17`、`pgvector 0.8.7`、`btree_gist 1.7`、`intarray`）+ **PgBouncer**（`transaction` 池化模式）。全文严格区分**实测值**与**大规模推算值**。

!!! success "最新 CI 质量门禁（`main` · `446` 项测试全绿 · `0` 跳过 · `0` 告警）"
    - **`266`** 项离线单元测试（`--disable-socket`，约 `4.4 s`）
    - **`162`** 项真实 PostgreSQL 17 集成测试（40 表零僵尸行 + 零 `idle in transaction` 门禁）
    - **`18`** 项 Project Meridian 黄金反事实与崩溃注入黑盒验收测试（`0.81 s`，`$0`）
    - 全仓 **`mypy --strict`**（`0` 处 `# type: ignore`）、PEP 561 `py.typed`、`[core]`/`[env]`/`[llm]` 隔离 Wheel 检验与跨三行业 **`100%` 变异击杀率**。

---

## 1. 池化 `UNLOGGED` Overlay — 64 并发 RLVR Rollout 压测

负载：`uv run python benchmarks/bench_overlay_rollout.py --rounds 5 --concurrency 64`（5 轮 × 64 并发 = **320 条隔离分支**共享同一冻结基底公司；每轮完整执行 `observe()` → 混合检索 → 受约束写入 → 预约冲突探针 → 三联 `SQLTaskVerifier` → 释放 → 单槽 `TRUNCATE`）：

| 观测指标 | 实测结果 | 不变量 / 目标 |
|---|---|---|
| **三联验卷通过率** | **`320 / 320`（`100%`）** | `SQLTaskVerifier`（`base ⊕ branch_delta`） |
| **无争用热路径 step p50** | **`23.05 ms`** | `< 50 ms` |
| **64 并发突发吞吐** | **`110.4 steps/s`（均摊 `9.05 ms/step`）** | 零锁争用、零 WAL 写入 |
| **单槽批量 `TRUNCATE` 最慢耗时** | **`44.24 ms`** | O(1) 回收，不阻塞其他槽位 |
| **目录膨胀（`pg_class_delta`）** | **`0`** | 零动态 `CREATE TABLE` / `DROP TABLE` |
| **冻结基底公司改动** | **`0 字节`** | 28 核心表行数、最大 `commit_seq` 与内容哈希完全一致 |
| **连接与表卫生** | **`0` `idle in transaction`** | 40 张核心 + 叠加表收尾 0 残留行 |

!!! note "压测口径透明披露"
    `110.4 steps/s`（均摊 `9.05 ms/step`）为单机 Docker PG 17 + 24 连接 PgBouncer 池在 64 线程**零思考时间满载突发**下的均摊吞吐，`23.05 ms` 为无争用单步热路径 p50。真实 RL Rollout 存在秒级大模型推理间隔，并发数据库请求会自然错峰；64 线程零思考同时砸满 24 连接池时的单步排队耗时会高于无争用 p50。

---

## 2. 同库混合检索延迟（10,000 文档，5 轮中位数）

负载：`COPY` 导入 10,000 篇文档与 `HALFVEC(384)` 向量，纯净 Partial HNSW 执行计划（零 `Seq Scan`、零 `Incremental Sort`），5 轮独立运行 `uv run python scripts/bench_retrieval.py --docs 10000`（`EmbedWorker` 微批回填中位数：`128 chunks` / `183.2 ms` ≈ **`699 chunks/s`**）：

| 查询场景 | 缓存层级 | `embed_ms` | `sql_ms` | `rerank_ms` | `render_ms` | `total_ms` |
|---|---|---:|---:|---:|---:|---:|
| 冷查实时混合检索 | `computed` | `4.63` | `42.79` | `0.00` | `0.08` | **`50.31`** |
| 温查实时混合（L2 PG `UNLOGGED` 缓存） | `pg_cache` | `1.16` | `37.26` | `0.00` | `0.08` | **`40.49`** |
| 热查实时混合（L1 进程 LRU） | `lru` | `0.03` | `35.83` | `0.00` | `0.12` | **`36.02`** |
| 精确编号短语 + 词法重排（`HP-2601`） | `computed` | `4.95` | `34.02` | `0.09` | `0.02` | **`43.10`** |
| 历史双时态切片（`seq=1`） | `lru` | `0.03` | `59.95` | `0.00` | `0.08` | **`60.08`** |

---

## 3. 双时态查询执行计划（`EXPLAIN ANALYZE`，5,000 多版本行）

| 查询路径 | 主索引执行计划 | `shared hit` | 执行耗时 | `Seq Scan` |
|---|---|---:|---:|:---:|
| `FRONTIER_CHECK_SQL` | 3× `Index Only Scan`（`Heap Fetches: 0`） | 4 | **`0.032 ms`** | `0` |
| `LIVE_OBSERVE_SQL` | `Bitmap Index Scan`（`idx_ev_live_acl_gin`） | 3 | **`0.077 ms`** | `0` |
| `BITEMPORAL_OBSERVE_SQL` | `Index Scan`（`(company_id, commit_seq, entity_id)`） | 12 | **`0.157 ms`** | `0` |

---

## 4. 逻辑快照、零拷贝分叉与程序化合成吞吐

| 操作 | 负载规模 | 实测耗时 | 磁盘 / LLM 成本 |
|---|---|---|---|
| `quickstart_2min.py` | 4 人公司、权限混合检索、写入、SQL 验卷与变异证明 | **`0.346 s`** | **`$0`** |
| `synthesize_light_companies()` + 抽题 | **`20` 家跨三行业正交公司** + 5 项闭合审计 + **`120` 道校准题** | **`8.86 s`** | **`$0`** |
| `create_logical_snapshot()` | 单行 MVCC 写入（零 `companies` 行锁） | **`6.06 ms`** | **`0 B`** CAS 复制 |
| `fork_company()` | `10,000` 实体 + `50 MiB` CAS 附件（`REPEATABLE READ` + 重试） | **`398.4 ms`** | **`0 B`** CAS 复制（`ref_count: 1 -> 2`） |

---

## 5. 真机 LLM 运行时、零长事务与前缀缓存实证

| 运行时属性 | 实测环境 | 实测结果 |
|---|---|---|
| **零事务等待 LLM 门禁** | `8.0 s` 慢 LLM 期间每 `200 ms` 轮询 `pg_stat_activity` + 负对照事务内 `sleep(6.0)` | 慢 LLM 期间 `idle in transaction` 峰值 = **`0`**；事务内 `sleep(6.0)` 在 **`5 s`** 被 PG 强杀 |
| **零厂商 SDK `pgcompany[llm]`** | `[core]`/`[env]`/`[llm]` 独立 wheel 安装 + 真机 `pgcompany-llm-probe --confirm-live` | `[core]`/`[env]` 零 HTTP/SDK 泄漏；`openai_responses` 与 `openai_chat` 均 **`4/4`** 全绿 |
| **多主体前缀缓存与反假忙** | PG 17 + Azure OpenAI 真机：Meridian T1 + 5 人跨时区（`Asia/Shanghai` / `America/Los_Angeles`）演进 | KV Prefix Cache 命中 **`82.3%`**（`$0.000981`）与 **`99.8%–99.9%`**（**`$0.005775`**）；零负荷员工体面输出 `WAIT:no_actionable_work` |
| **离线 Spool 磁盘熔断** | 对象存储断网下向 `256 KiB` 上限灌入 `960 KiB` 高熵载荷 + 动态扫全库 PG 表 | 全程磁盘 **`<= 256 KiB`**；**`60/60`** 账单守恒；PG 与 `DEBUG` 日志 **`0`** 原始大模型正文 |

---

## 6. 跨三行业 36 题五类失败诊断（离线自校）

`uv run python benchmarks/cross_domain_model_diag.py`（`--mode stub-suite`）：

| 运行器（跨 3 行业 `36` 题） | 有效题 | 通过率 | 越权泄密 | 时间穿越 | 归属混淆 | 附带损伤 | 过度拒答 | 其他 | 设施异常（剔除） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stub:golden_oracle`（可解性校验） | 36 | `100.0%` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `stub:fault_matrix_5cat_plus_infra`（归因校验） | 33 | `0.0%` | 6 | 6 | 3 | 6 | 12 | 0 | 3 |

---

## 7. 500 人 / 15 万实体级规模成本与零拷贝复用账本

由于“一次性生成企业”与“下游零拷贝复用”彻底解耦，建库成本可被无限次评测、反事实实验与 RL Rollout 摊薄：

| 生成模式（500 主体 / ~15 万实体） | 数据依据 | 预估费用 | 耗时 | 下游复用费用 |
|---|---|---|---|---|
| **纯程序化**（`sample_enterprise_structures` + 确定性模板） | 内核实测 / 500 人规模推算 | **`$0`** | 分钟级 | `$0` |
| **混合模式**（程序化底座 + 真机多主体模拟） | 推算估算（分级路由 + ≥90% 前缀缓存） | **`~$400–$550`** | `1–3 小时` | `$0` |
| **全周期真机多主体模拟** | 推算估算 | **`~$1.1k–$1.6k`** | 数小时 | `$0` |
| **下游复用**（`fork_company`、`continue_company`、池化 Overlay） | 实测（分叉 `398 ms`；Overlay `110.4 steps/s`） | **`$0`** | 毫秒–秒级 | 无限次评测 / RL |

---

## 边界、取舍与非目标 {#scope-and-trade-offs}

- **单企业串行提交序**：通过更新 `companies` 行分配 `commit_seq` 消除了跨企业竞争并保证严格因果全序，代价是同一家公司内的并发写入按序串行化；
- **可见集 BM25 与近似 HNSW 边界**：当 $|V_p(q)| \le K_{\mathrm{cand}}$ 时，可见集重打分 Okapi BM25 保证 `0.000000` 字节级非干扰；混合模式下共享分区 `pgvector` HNSW 图可能存在轻微近似图拓扑边界效应；
- **不做像素级 GUI 仿真**：模拟员工通过强类型业务语义工具交互，而非渲染浏览器或桌面操作系统——与 GUI/OS 基准互补；
- **单机测量边界**：以上数据库实测均来自单机 Docker 环境；50+ 并发企业、10 万+ 实体、只读副本分离与 Pilot Light 灾备演练属于后续分布式扩容阶段。
