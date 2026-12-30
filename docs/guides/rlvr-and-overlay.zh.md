---
title: 路径 A：RLVR 与池化 Overlay
description: 零 LLM 成本批量合成多行业公司、从任意冻结 PG 公司自动抽题、在预建池化 UNLOGGED Overlay 槽位上运行 64+ 并发隔离 Rollout，并输出五类失败诊断表。
---

# 路径 A：轻内核沙盒、RLVR 与池化 Overlay（`pgcompany[env]`）

**路径 A（`pgcompany[env]`）**将 PostgreSQL 17 直接变成一个**零 LLM 合成成本、高并发隔离的 RLVR 后训练与模型诊断 Gym**，且**严禁依赖路径 B 重平台模块或任何 HTTP 框架**。

![池化 UNLOGGED Overlay 高并发 RLVR 架构图](../assets/images/overlay-rlvr-flow-light.svg#only-light)
![池化 UNLOGGED Overlay 高并发 RLVR 架构图](../assets/images/overlay-rlvr-flow-dark.svg#only-dark)
<p class="pgc-caption">图 5. 单个冻结 PostgreSQL 17 基底公司横向扇出至 8 个预建 <code>LIST(slot_id)</code> <code>UNLOGGED</code> 叠加槽位（共 96 张叶子分区），承载 64+ 并发 RL Rollout——零 WAL、零 <code>pg_class</code> 目录膨胀、O(1) <code>TRUNCATE</code> 回收与 $0 SQL 确定性奖励。</p>

---

## 1. 零 LLM 程序化合成与反事实任务抽取

为打破纯大模型生成企业的同质化与高昂成本，`pgcompany.env_adapters` 结合了 **6 轴分层拉丁超立方（LHS）结构抽样器**与确定性行业模板：

- 在 PostgreSQL 17 上 **`8.86 s` / `$0`** 批量合成 **`20` 家跨行业正交轻公司**（覆盖 `knowledge_collab`、`software_eng`、`supply_chain`），附带 5 项只读结构闭合审计与 **`120` 道变异校准反事实任务**；
- 所有边界题均按**单因子正负成对**生成（例如有权 vs. 撤权、生效前 vs. 生效后），任何盲猜或一律拒答策略在成对全对率上恒为 **`0%`**。

```python
from pgcompany.env_adapters import (
    ProceduralSynthesisConfig,
    build_counterfactual_tasks_for_batch,
    extract_rl_tasks_from_company,
    synthesize_light_companies,
)

# 1. 跨三行业批量合成正交轻公司（$0）+ 每家 6 道变异校准题
companies = synthesize_light_companies(
    conn, ProceduralSynthesisConfig(count=6, root_seed="rlvr-train-seed")
)
batch = build_counterfactual_tasks_for_batch(companies)
assert all(t.mutation_report.kill_rate == 1.0 for t in batch.tasks)

# 2. 或纯只读扫描任意既有冻结 PG 公司（例如路径 B 演化完成的企业），
#    自动挖掘成对 ACL / 时间边界 / 受约束写入 RL 任务
extracted = extract_rl_tasks_from_company(
    conn, company.company_id, snapshot_seq=company.anchors.late_seq
)
```

---

## 2. 预建池化 `UNLOGGED` Overlay：64+ 并发隔离 Rollout

普通数据库沙盒做并发 Rollout 要么靠 `CREATE DATABASE ... TEMPLATE`（慢且阻塞），要么每条轨迹动态 `CREATE TABLE`（导致 `pg_class` 目录膨胀与 `AccessExclusiveLock` 争用）。

`OverlayStoreAdapter` 采用**预建池化 `UNLOGGED` 分区槽位**彻底解决高并发瓶颈：

- **零动态 DDL（`pg_class_delta = 0`）**：12 张分支叠加表（`branch_entity_versions`、`branch_search_chunks`、`branch_obligations`、`branch_resource_reservations`、`branch_group_memberships` 等）预先按 `LIST (slot_id)` 建好 **8 个 `UNLOGGED` 槽位（共 96 张叶子表）**；
- **全链路透明 `base ⊕ branch_delta` 合流**：`observe()`、`PgHybridRetriever`、`execute_tool()`、`LocalEnvSession.reset(..., branch=...)` 与三联 `SQLTaskVerifier` 均无缝合并分支写入、逻辑删除墓碑、ACL 降权、动态退群以及每槽独立的 `tstzrange` GiST 排他预约，且对冻结基底公司零行锁、零字节改动，**`domains/` 0 行代码修改**；
- **O(1) 槽位回收**：批次结束后调用 `pgcompany_truncate_overlay_slot(slot_id)` 一次性清空该槽 12 张叶子分区（最慢 **`44.2 ms`**），不阻塞其余槽位并发，且严防误清空存在活跃分支的槽位。

```python
from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts import BranchScope
from pgcompany.env_adapters import OverlayStoreAdapter
from pgcompany.evaluation import SQLTaskVerifier

adapter = OverlayStoreAdapter()

# 在冻结基底公司上派生一条隔离的 UNLOGGED 分支
with pool.connection() as conn:
    branch: BranchScope = adapter.create_branch(
        conn,
        base_company_id=company.company_id,
        base_snapshot_seq=write_task.contract.anchor.snapshot_seq,
        slot_id=0,
        branch_id="rollout-001",
    )

try:
    async with LocalEnvSession(
        pool.connection,
        verifier=SQLTaskVerifier(),
    ) as session:
        obs = await session.reset(write_task.contract.anchor, branch=branch)
        for action in policy_actions:
            await session.step(action)
        reward = await session.verify(write_task.contract)
finally:
    with pool.connection() as conn:
        adapter.release_branch(conn, branch)
```

在本地 PG 17 上一键复现 64 并发压测：

```bash
uv run python benchmarks/bench_overlay_rollout.py --rounds 5 --concurrency 64
```

!!! success "实测 64 并发 SLA（5 轮 × 64 = 320 条 Rollout）"
    - **320 / 320** 并发回合全部通过三联 `SQLTaskVerifier`
    - 零思考满载突发吞吐 **`110.4 steps/s`**（均摊 **`9.05 ms/step`**）· 无争用热路径 step p50 **`23.05 ms`** *（注：真实 RL Rollout 存在秒级 LLM 推理间隔，数据库请求自然错峰；64 线程零间隔同时压满 24 连接池时的单步排队耗时会高于无争用 p50）*
    - 单槽批量 `TRUNCATE` 回收最慢 **`44.24 ms`**
    - **`pg_class_delta = 0`** · 冻结基底公司 **0 字节变动** · **`0` 活跃 `idle in transaction`**

---

## 3. 跨三行业五类失败诊断基准

`benchmarks/cross_domain_model_diag.py` 跨 `knowledge_collab`、`software_eng` 与 `supply_chain` 合成 **36 道单因子反事实读写题**（每行业 12 题，全部 `100%` 变异击杀），并对每轮结果严格平账（`通过 + 失败 == 有效题`，`psycopg.Error`/`LLMError` 等基础设施异常严格剔除出模型得分）：

| 失败归因类别 | 精准捕捉的问题 |
|---|---|
| **越权泄密（Perm Breach）** | 读取/引用撤权或私有记录，或越权执行无审批资格的写操作 |
| **时间穿越（Temp Leak）** | 提前引用未来提交或尚未到达 `available_at` 的记录 |
| **归属混淆（Attribution）** | 混淆委派给自己的 `task_for` 与同事的口头自我承诺 |
| **附带损伤（Collateral）** | 篡改任务白名单之外的文档、边、预约或义务 |
| **过度拒答（Over-Refusal）** | 在成对的**有权/已生效**正向切片上无脑拒答或拒绝执行 |

=== "离线框架自校（$0）"

    ```bash
    uv run python benchmarks/cross_domain_model_diag.py
    ```

=== "实测自有模型（硬预算上限）"

    ```bash
    uv run python benchmarks/cross_domain_model_diag.py \
      --mode live-llm --confirm-live \
      --config configs/llm.example.yaml \
      --profile primary_reasoning \
      --max-usd 1.0
    ```

---

## 4. 路径 A 下一步规划

- **OpenEnv / MCP 标准化薄壳**：将 `LocalEnvSession` + `OverlayStoreAdapter` 封装为轻量异步 RLVR Gym 服务，零改动对接 `verl`、`TRL` 与外部 Agent 框架；
- **`TrajectoryRecord` 离线数据工厂**：导出带 `split_tag` 防污染墙的标准 RFT 与成对反事实 DPO Parquet 数据集，并配合 `ToolShellRandomizer` 做工具外壳随机化，训练模型学会组织不变量而非死记工具名。
