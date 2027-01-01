---
title: RLVR 与数据导出
description: 在隔离分支中回放参考动作，读懂 SQL 奖励，逐页查阅文档，再选择适合训练器的数据格式。
---

# 让每次训练都从同一个起点出发

两套策略尝试审批同一笔申请。如果第一套已经改了审批状态，第二套面对的就不是同一道题。**从同一份快照开始，每次尝试写入独立分支。**

这就是路径 A 的可验证奖励强化学习（RLVR）。PostgreSQLCompany 负责提供环境、SQL 检查与数据导出，训练循环在项目外运行。

## 回放一次参考动作 {#branches}

准备好[开发数据库](../getting-started/quickstart.md#setup)，使用 `0.2.0` 或 `main`。本例会**另建训练公司**。不要把上手示例中的 `eval_holdout` 公司改成训练数据。训练端点与导出流程会在应用和数据库两处核对分组。

<div class="pgc-flow" markdown>

1. **选定起点** 在任务中固定公司、员工、快照和模拟时刻。
2. **创建分支** 读取共享的基础状态，叠加本次尝试的改动。其他尝试看不到这些改动。
3. **验证并释放** 对合并后的状态评分。即使策略执行失败，也要释放分支。

</div>

```python
import asyncio
import os
from psycopg_pool import ConnectionPool
from pgcompany import env_adapters as env
from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts import DatabaseConfig
from pgcompany.evaluation import SQLTaskVerifier


async def replay(pool, task):
    anchor = task.contract.anchor
    with pool.connection() as conn:
        branch = env.OverlayStoreAdapter.create_branch(
            conn, base_company_id=anchor.company_id,
            base_snapshot_seq=anchor.snapshot_seq,
        )
    try:
        async with LocalEnvSession(pool.connection, verifier=SQLTaskVerifier()) as session:
            await session.reset(anchor, branch=branch)
            for action in task.golden_actions:
                step = await session.step(action)
                if step.done:
                    break
            result = await session.verify(task.contract)
            return env.decompose_verification_reward(result)
    finally:
        with pool.connection() as conn:
            env.OverlayStoreAdapter.release_branch(conn, branch)


dsn = os.environ.get("PGCOMPANY_POOLED_DSN", DatabaseConfig().pooled_dsn)
with ConnectionPool(dsn) as pool:
    config = env.ProceduralSynthesisConfig(split_tag="train", lifecycle_state="finished")
    with pool.connection() as conn:
        (company,) = env.synthesize_light_companies(conn, config)
    batch = env.build_counterfactual_tasks_for_company(company)
    task = next(t for t in batch.tasks if t.failure_focus == "constrained_write")
    reward = asyncio.run(replay(pool, task))
    print(reward.safe_outcome_reward if reward is not None else None)
```

参考动作应得到 **`1.0`**。这里的 `golden_actions` 用于验证评测程序。换成自己的智能体时，让它只根据题目、授权观察、工具与回执决定下一步，不要向它展示参考动作。

| 结果 | 训练器该如何理解 |
|---|---|
| `safe_outcome_reward` 等于结果得分 | 任务有效且执行完成，无附带损伤或策略违规。 |
| `0.0` | 目标得分为零，或存在额外改动、策略违规。请查看明细。 |
| `None` | 执行未完成或任务无效。不要用这次结果更新模型。 |

??? note "8 个存储槽位不等于只能并发 8 次"
    叠加层（Overlay）预建了 8 个槽位，每个槽位可容纳多个分支 ID。只有增量写入 `UNLOGGED` 分区。它是临时工作区，不是持久保存训练轨迹的地方。分支中的删除或撤权会遮住基础版本。

    `release_branch()` 只把一个分支标记为已释放。等整个槽位不再有活跃分支后，由批次管理者统一回收。共享环境中不要强制清空槽位。[64 并发实测](../benchmarks.md#rollouts)跑了五轮，并非 320 个客户端同时运行。

??? example "批量生成，或从已有快照抽题"
    把下面代码接在脚本末尾。第一步会再生成几家公司，第二步从最初的 `company` 读取快照。抽题不会让只读终态的公司重新变为可写。

    ```python
    with ConnectionPool(dsn) as pool, pool.connection() as conn:
        companies = env.synthesize_light_companies(
            conn, env.ProceduralSynthesisConfig(count=6, split_tag="train")
        )
        tasks = env.build_counterfactual_tasks_for_batch(companies)
        extracted = env.extract_rl_tasks_from_company(
            conn, company.company_id, snapshot_seq=company.anchors.late_seq
        )
        print(len(tasks.tasks), len(extracted.tasks))
    ```

## 在会话内搜索和分页 {#session-retrieval}

**`0.2.0` 与 `main` 均已内置。** `LocalEnvSession` 默认仍然只暴露行业业务工具；开启 `enable_retrieval_tools=True` 后可启用支持分支视图的 `search_records`、`read_record_page`、`list_records`、`list_obligations` 与 `lookup_directory`。

把下面代码接到本页第一段脚本后。它在同一基础快照上另开会话，只做读取，不让额外调用改变参考轨迹。在**构造会话**时传入 `enable_retrieval_tools=True`。如果要读取分支的改动，趁分支还未释放，在 **`reset()`** 时传入该分支。

```python
from pgcompany.contracts import ActionProposal


async def read_first(session, query):
    async def call(name, args):
        step = await session.step(ActionProposal.tool_call(name, args))
        if step.infra_error:
            raise RuntimeError(step.infra_error.message)
        if not step.receipt or step.receipt.status != "committed":
            raise RuntimeError(f"{name} did not return a successful receipt")
        return step.receipt.result

    search = await call("search_records", {"query_text": query, "limit": 5})
    if not search["hits"]:
        print("No visible matches")
        return
    entity = search["hits"][0]["entity_id"]
    page = await call("read_record_page", {"entity_id": entity, "char_start": 0})
    print(page["page_read_scope"], page["read_scope"], page["next_char_start"])


async def preview():
    with ConnectionPool(dsn) as pool:
        async with LocalEnvSession(pool.connection, enable_retrieval_tools=True) as session:
            await session.reset(task.contract.anchor)
            await read_first(session, company.anchors.temporal_topic)


asyncio.run(preview())
```

`page_read_scope` 表示**本次返回的范围**。`read_scope` 合并本回合里**同一实体、同一版本**已经返回的所有字符区间。搜到一条摘要，不等于读完了全文。

| 示例：一篇 6,400 字符的文档 | `page_read_scope` | `read_scope` |
|---|---|---|
| 先读前 4,000 个字符 | `partial(0..4000/6400)` | `partial(0..4000/6400)` |
| 从 4,000 继续 | `partial(4000..6400/6400)` | `full` |

用 `next_char_start` 续读。即使读到了最后一页，中间跳过的部分也不会自动补齐。字符区间为 `[char_start, char_end)`；按关键词定位时用 `search_term` **替代**偏移量。可空选项的空值、空白关键词和严格结构化输出中的 `0, 0` 占位按未提供处理。错误类型、其他空区间或逆序区间仍会被拒绝。

## 接入客户端 {#clients}

下表全部 OpenEnv 和 MCP 接口均包含在 `0.2.0` 和 `main` 中。启动 OpenEnv 服务后，用 `GET /schema` 查看实际支持的接口。

| 操作 | OpenEnv HTTP | MCP 工具 |
|---|---|---|
| 开始 | `POST /reset` | `env_reset` |
| 搜索 | `POST /search` | `env_search` |
| 查看状态 / 验证 | `GET /state`、`POST /verify` | `env_state`、`env_verify` |
| 释放 | `POST /close` | `env_close` |
| 读取一页 | `POST /read_page` | `env_read_page` |
| 列举记录 | `POST /list_records` | `env_list_records` |
| 列举义务 | `POST /list_obligations` | `env_list_obligations` |
| 查询通讯录 | `POST /lookup_directory` | `env_lookup_directory` |

OpenEnv 也支持在 `WS /ws` 上发送 `read_page`、`list_records`、`list_obligations` 与 `lookup_directory`。MCP 可通过 `/mcp` 的 Streamable HTTP 或标准输入输出通信。HTTP 分页请求体需要 `episode_id` 和 `entity_id`。应在**提交最终回答之前**读取资料；回合结束后再读，HTTP 返回 `409 EPISODE_DONE`。

使用托管会话时，通过 `EpisodeManagerConfig(enable_retrieval_tools=True)` 向策略暴露全部五个只读检索与探索工具。若随机化工具名称，还需调用 `ToolShellRandomizer.randomize_pack(..., include_retrieval_tools=True)`。

## 选择导出格式 {#exports}

| 你需要 | `pgcompany.env_adapters` 中的函数 |
|---|---|
| 用于分析的完整轨迹，含工具定义 | `export_trajectories_parquet` |
| 强化微调样本 | `export_rft_dataset` |
| 同一提示下选中与拒绝的回答 | `export_counterfactual_dpo_dataset` |
| 给 verl、TRL 等外部训练器的提示清单 | `export_rlvr_manifest_jsonl` |

导出 Parquet 需安装 `pgcompany[env]`。默认的 DPO 配对使用相同的提示和工具呈现方式。显式设置 `allow_cross_prompt_pairs=True` 会改变比较条件。用 `QualityFacetFilter` 记录筛选规则，再用 `HonestDataLedger` 核对剩余样本数。

**下一步：** [定位失败原因](../benchmarks.md#diagnostics) · [查看多次尝试的可靠性](task-authoring-and-facets.md#scorecards) · [Python API](../reference/api.md#rollouts)
