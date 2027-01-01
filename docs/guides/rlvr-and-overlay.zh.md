---
title: RLVR 与数据导出
description: 在隔离分支中回放参考动作，读懂 SQL 奖励，逐页查阅文档，再选择适合训练器的数据格式。
---

# 让每次训练都从同一个起点出发

两套策略尝试审批同一笔申请。如果第一套已经改了审批状态，第二套面对的就不是同一道题。**从同一份快照开始，每次尝试写入独立分支。**

这就是路径 A 的可验证奖励强化学习（RLVR）。PostgreSQLCompany 负责提供环境、SQL 检查与数据导出，训练循环在项目外运行。

## 回放一次参考动作 {#branches}

准备好[开发数据库](../getting-started/quickstart.md#setup)，使用 `0.3.1` 或 `main`。本例会**另建训练公司**。不要把上手示例中的 `eval_holdout` 公司改成训练数据。训练端点与导出流程会在应用和数据库两处核对分组。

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

| 基础奖励 | 训练器该如何理解 |
|---|---|
| `safe_outcome_reward` 等于结果得分 | 任务有效且执行完成，无附带损伤或策略违规。 |
| `safe_outcome_reward` 为 `0.0` | 目标得分为零，或存在额外改动、策略违规。请查看明细。 |
| `None` | 执行未完成或任务无效，没有给出奖励。 |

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

## 确定性重置保证了什么？ {#deterministic-resets}

**固定锚点，换新分支。** 保持公司、员工、快照、模拟时刻和权限策略不变，先新建分支，再调用 `session.reset(anchor, branch=branch)`。重置会清空会话计数、历史与分页覆盖记录，**不会**撤销旧分支上已经提交的审批。

叠加层（Overlay）预建了 8 个 `UNLOGGED` 槽位，每个槽位可存放多个分支的增量。读取、检索和验证都只看冻结的基础快照与当前分支的改动。分支中的删除或撤权会遮住基础版本。每回合无需建表、启动容器或虚拟机。可重复的是**业务起点**，不是模型回答，也不保证数据库永不出错或重置耗时固定。

**审批被拒和数据库断线是两回事。** 业务拒绝会返回回执，由验证器按契约判断。若某一步出现 `infra_error`，验证时会得到 `execution_status="env_error"`，此时 `decompose_verification_reward()` 返回 `None`。训练器应把这个回合排除在梯度更新之外，绝不能替换成 `0.0`。

??? note "什么时候可以回收整个槽位？"
    `session.release()` 清理会话状态，`release_branch()` 把一个分支标记为已释放。只有槽位里所有分支都不再活跃，批次管理者才能用 `TRUNCATE` 统一回收。不要在共享环境中强制清空槽位。叠加层是临时工作区，不能用来持久保存训练轨迹。[64 并发实测](../benchmarks.md#rollouts)跑了五轮，并非 320 个客户端同时运行。

### 如何防范奖励投机（Reward Hacking）？ {#reward-guards}

| 投机方式 | 环境如何检查 |
|---|---|
| 掩盖泄密或被拒的试探 | [策略检查](../getting-started/concepts.md#verification)会扫描已提交的旧版本，并把操作日志与轨迹逐项核对。 |
| 靠改动无关记录完成任务 | 对五张业务表的写入只要超出任务白名单，即使目标正确，安全奖励也归零。 |
| 利用什么答案都放行的检查 | 路径 A 在接纳合成或抽取的任务前，要求参考执行通过，且**生成的变异反例 100% 被检出**。空检查集也不能通过。 |
| 一律拒答、背工具名或刷步数 | 正负反事实双胞胎要求做出相反决策。`ToolShellRandomizer` 可改换工具名与参数名，检验策略是否只靠死记名字。多走几步不会加分。 |

这些机制不能从数学上保证任意自由文本都安全。要把[预算题](../getting-started/concepts.md#bitemporal)的正负两例放在一起测：拒答对 Maya 是正确决定，对 Priya 却是失败。为识别先拒答、再拿草稿冒充终版的替代幻觉，可在任务的 `expected_outcome_spec` 中用 `forbidden_substitution_values` 列出已知干扰值。[了解任务校准](task-authoring-and-facets.md#facets)。

??? note "可选反投机奖励整形（0.3.1 与 main 均已内置）"
    [compute_anti_hacking_reward()](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/env_adapters/reward_shaping.py) 可对盲猜 ID、先试写后拒答、拿干扰值冒充答案等行为扣分，不给探索步数加分。出现附带损伤或策略违规时，整形奖励为 `-1.0`，区别于上例的 `0.0`。两条路径遇到 `env_error` 都返回 `None`。

## 在会话内搜索和分页 {#session-retrieval}

**`0.3.1` 与 `main` 均已内置。** `LocalEnvSession` 默认仍然只暴露行业业务工具；开启 `enable_retrieval_tools=True` 后可启用支持分支视图的 `search_records`、`read_record_page`、`list_records`、`list_obligations` 与 `lookup_directory`。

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

下表全部 OpenEnv 和 MCP 接口均包含在 `0.3.1` 和 `main` 中。启动 OpenEnv 服务后，用 `GET /schema` 查看实际支持的接口（含可选 `step_mode="reactive_sim"` 与 `refresh_observation_on_write=False`）。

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
