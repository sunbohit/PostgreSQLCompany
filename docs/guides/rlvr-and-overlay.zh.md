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
- 权限和时间对照题每次只改变一个因素。一律拒答的智能体不可能同时通过正反两题。

下例使用[上手示例](../getting-started/quickstart.md)中已打开的应用连接 `conn`。这里创建的是训练用公司，请与评测数据分开。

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

# 2. 从已有快照抽取任务，这里使用第一家公司的快照。
company = companies[0]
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
- **槽位回收**：批次结束后，`pgcompany_truncate_overlay_slot(slot_id)` 一次清空该槽的 12 张叶子分区（实测最慢 **`44.24 ms`**）。槽内仍有活跃分支时会拒绝清空。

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

!!! success "单机压测（5 轮 × 64 = 320 条 Rollout）"
    - **320 / 320** 回合通过 `SQLTaskVerifier`。64 是每轮的并发分支数，不是物理槽位数。
    - 零思考满载突发吞吐 **`110.4 steps/s`**（均摊 **`9.05 ms/step`**）· 无争用热路径 step p50 **`23.05 ms`** *（注：真实 RL Rollout 存在秒级 LLM 推理间隔，数据库请求自然错峰；64 线程零间隔同时压满 24 连接池时的单步排队耗时会高于无争用 p50）*
    - 单槽批量 `TRUNCATE` 回收最慢 **`44.24 ms`**
    - **`pg_class_delta = 0`** · 冻结基底公司 **0 字节变动** · **`0` 活跃 `idle in transaction`**

---

## 3. 可选会话检索与长文档分页工具（`enable_retrieval_tools=True`） {#session-retrieval}

**仅 `main` 源码版。** PyPI 0.1.1 已有基底记录读取器和混合检索器。会话开关、分支分页、OpenEnv `read_page` 与 MCP `env_read_page` 均在该版本发布后才合入。

默认情况下 `LocalEnvSession` 仅暴露行业包的业务工具（`enable_retrieval_tools=False`，严格保持既有任务的 `visible_tools` 与 `prefix_sha256` 稳定）。显式开启 **`enable_retrieval_tools=True`** 后，无需改动 `domains/` 或任何数据库表，即可跨三大行业统一解锁两个只读权限安全工具，并原生支持隔离的 `UNLOGGED` Overlay `BranchScope`：

- **`search_records`**（`query_text`、`limit`、`enable_vector`）：在 `base ⊕ branch_delta` 上执行双时态 ACL 过滤的 BM25 / 混合检索；
- **`read_record_page`**（`entity_id`、`char_start`、`char_end`、`search_term`、`page_chars`）：短文档整篇直出，长文档（`> 6k` 字符）按字符偏移精确分页，返回目录地标及**诚实的单页与累计 `ReadCoverage` `read_scope`**（`'full'` 或 `'partial(start..end/total)'`）。严格参数校验（`additionalProperties=False`）自动拒绝未知字段与空区间（`char_end <= char_start`）。

### 进程内、OpenEnv HTTP/WS 与 MCP 三端完全对齐

| 接入形态 | 检索与分页入口 | 审计与安全一致性 |
|---|---|---|
| **进程内 Python** | `LocalEnvSession(..., enable_retrieval_tools=True)` → `search_records` / `read_record_page` | 完整记账累计 `ReadCoverage`、`canonical_tool_calls` 与 `shown` 可见性回执 |
| **OpenEnv HTTP / WS** | `POST /search`、`POST /read_page` 与 `WS read_page` | 统一并入会话轮次、`ReadCoverage` 与 `shown` 回执（含 `AccessDeniedError` 拒载路径），回合结束后严格返回 `409 EPISODE_DONE` |
| **MCP `2025-06-18`** | `env_search` 与 `env_read_page`（Streamable HTTP + 异步 stdio） | 与 HTTP/进程内审计口径完全一致，并自动写入导出的 `TrajectoryArtifact.visible_tools` |
| **工具外壳随机化** | `ToolShellRandomizer.randomize_pack(..., include_retrieval_tools=True)` | 同步随机化暴露工具名、参数风格与返回排版，不改动规范语义 |

```python
from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts import ActionProposal
from pgcompany.evaluation import SQLTaskVerifier

async with LocalEnvSession(
    pool.connection,
    verifier=SQLTaskVerifier(),
    enable_retrieval_tools=True,  # 显式开启 search_records + read_record_page
) as session:
    await session.reset(task.contract.anchor, branch=branch)

    # 1. 在授权的 base ⊕ branch_delta 记录上检索
    search_step = await session.step(
        ActionProposal(
            proposal_kind="tool_call",
            tool_name="search_records",
            arguments={"query_text": "delivery schedule", "limit": 5},
        )
    )

    # 2. 长文档分段续读，诚实返回 read_scope（'partial(0..2000/6400)' -> 'full'）
    page_step = await session.step(
        ActionProposal(
            proposal_kind="tool_call",
            tool_name="read_record_page",
            arguments={"entity_id": target_doc_id, "char_start": 0, "char_end": 2000},
        )
    )
```

---

## 4. OpenEnv / MCP Gym 服务、`ToolShellRandomizer` 与 Parquet RFT/DPO 工厂

完整路径 A 后训练栈已在 `pgcompany[env]` 全面落地，且**零 FastAPI / Uvicorn / HTTP 客户端框架依赖**：

- **纯标准库 `OpenEnvServer` 与 `MCPToolGateway`**：
  - `OpenEnvServer` 基于 Python 3.12 标准库 `asyncio` 实现 RFC 9112 HTTP/1.1（含 chunked 传输与 CL/TE 防走私）及 RFC 6455 WebSocket（`/reset`、`/reset/batch`、`/step`、`/verify`、`/state`、`/close`、`/schema`、`/tasks`、`/search`、`/read_page`、`/manifest`、`/pareto`、`WS /ws`）；
  - `MCPToolGateway` 实现 **MCP `2025-06-18`** JSON-RPC 2.0（Streamable HTTP `POST`/`DELETE /mcp` + 异步 stdio），内置空闲会话 TTL 回收；
  - **双层 `SplitTagFirewall`**：默认 `access_mode="train_only"`，在实时数据库查表与目录双层严封 `eval_holdout`，杜绝测试集泄漏进 RL 训练。
- **`ToolShellRandomizer` 与 `StatefulFaultInjector`**：支持 OpenAI 合规工具名风格、无碰撞参数风格、4 种返回排版及跨回合自动归零的瞬时故障注入，迫使策略学会**组织不变量**而非死记工具 Schema。
- **懒加载 `pyarrow` Parquet / RFT / 反事实 DPO 离线导出器**：
  - 提供 `export_trajectories_parquet()`、`export_rft_dataset()`、`export_counterfactual_dpo_dataset()` 与 `export_rlvr_manifest_jsonl()`（直连 `verl`、`TRL` 等训练栈）；
  - 内置代码 + SQL 双层 `eval_holdout` 防污染墙、默认单 Prompt 同外壳 DPO 数学护栏（跨上下文需显式 `allow_cross_prompt_pairs=True`）、声明式 `QualityFacetFilter` 筛选与 `HonestDataLedger` 诚实账本。

---

## 5. 跨三行业五类失败诊断与三尺迁移基准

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

在后训练迁移验证方面，`benchmarks/eval_cross_domain_transfer.py` 提供了**三尺跨行业迁移评测套件**（含安全/附带损伤 Pareto 否决、剔除设施异常的 `pass^k` 及通用能力对齐税核查）。
