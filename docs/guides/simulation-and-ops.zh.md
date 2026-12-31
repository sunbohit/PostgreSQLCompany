---
title: 路径 B：长周期仿真与控制面
description: 使用 pgcompany[llm]、离散事件虚拟时间、三层记忆、原子初始化、零拷贝跨季续写、受限 Director 与双透镜只读透视器运行长周期多主体模拟公司。
---

# 路径 B：长周期仿真与控制面（`pgcompany[platform]`）

路径 A 聚焦高吞吐轻公司与 RL 并发训练，而**路径 B（`pgcompany[platform]`）**复用了完全相同的 PostgreSQL 17 确定性内核，用于驱动**跨季度、多时区、多主体的富背景模拟公司**——并且演化产出的任意冻结企业，都可以零转换直接交由路径 A 抽题评测或做 RLVR 训练。

---

## 1. 零厂商 SDK 多模型传输层（`pgcompany[llm]`）

`pgcompany[llm]` 仅依赖纯 **`httpx`**（不引入任何厂商重型 SDK 或第三方聚合框架），原生实现 5 种协议方言：

| 协议方言 | 适用服务 | 核心能力 |
|---|---|---|
| `openai_responses` | OpenAI / Azure Responses API | 多轮工具调用、推理强度控制、Prompt Cache 遥测 |
| `openai_chat` | OpenAI / Azure / vLLM / Ollama / OpenRouter | 广泛兼容闭源前沿模型与本地开源权重 |
| `anthropic_messages` | Anthropic Claude | 原生 System Prefix 缓存与结构化工具块 |
| `openai_embeddings` | 向量嵌入服务 | 与 `EmbedWorker` 共享动态微批中间件 |
| `rerank` | 重排服务 | 可插拔词法 / 神经重排客户端 |

内置可组合中间件强守三条工程底线：

- **零明文凭据 Fail-Closed**：YAML 配置文件内出现明文 Key 在加载阶段直接拒载（仅允许环境变量引用或 Azure Entra ID）；
- **单企业硬费用/Token 上限**：`CompanyBudgetGuardMiddleware` 在触及上限前干净熔断；
- **模型钉死与 429 冷却**：按 `(provider, deployment)` 共享带抖动的退避冷却、支持多跳 Fallback DAG，并提供 `pgcompany-llm-probe` 四步协议体检 CLI。

---

## 2. 离散虚拟时间、三段式 `DecisionBarrier` 与真实工作供给

真实公司不会按“回合制聊天”运转，而是由**截止期、排班、时区与真实来件**驱动：

- **`DiscreteEventScheduler`**：纯离散事件虚拟时钟，在夜晚/周末空窗期 **`0 ms` 瞬时跳跃**，同时通过 `ActorLocalClock`（基于 `ZoneInfo`）严格尊重每位员工所在时区的本地工时；
- **三段式 `DecisionBarrier`（零事务等待 LLM）**：
  1. **Phase 1（短读事务）**：原子认领到期激活事件并构造只读 `ObservationEnvelope`；
  2. **Phase 2（持有 `0` 数据库连接）**：并发发起全部主体 LLM 请求；
  3. **Phase 3（确定性提交）**：按严格因果顺序依次校验并落盘，同时向角色回传拒绝/成功回执；
- **五层工作供给与反假忙（Anti-Busywork）**：员工围绕未决义务、周期性例行工作、外部来件（严格遵循“谁发信、谁写信”，外部客户绝不接触任何内部信息）与团队协作行动；负荷为 `0` 的角色会体面选择 `WAIT:no_actionable_work`，绝不编造无意义闲聊；
- **三层 `actor_memories` 与前缀缓存**：固定稳定规则前缀 + 增量尾段，真机多主体实测 KV Prefix Cache 命中率达 **`82.3%`–`99.9%`**；支持 5 项压缩保真检验，撤权时按 `strict_revoke` 自动失效相关记忆引用；
- **无争用库外分段日志（`log_segments`）**：原始轨迹以 zstd 流式上传并配 `256 KiB` Spool 磁盘熔断器，确保 **0 条原始大模型正文**进入 PostgreSQL 或 `DEBUG` 日志。

---

## 3. 原子五步初始化与零拷贝跨季续写

- **原子 `bootstrap_company()`**：校验 `CompanyBootstrapSpec` 与岗位负荷，在同一事务中写入 `tick-0` 初始状态；
- **零拷贝 `continue_company()`**：以零拷贝分叉方式把冻结企业无损续写到下一季度（Q1 → Q2 → Q3，`0 B` CAS 复制），按 `ContinuationDelta` 施加新员工入职、员工离职（原子撤权清空 `@internal` + 失效记忆，同时保全其离职前 Q1 历史回溯）、汇报线调整与新项目，继承未决 `obligations`，并确保父季度历史 **100% 不可篡改**。

---

### 创建并运行公司（仅 `main`） {#create-company}

先按[源码安装指南](../getting-started/quickstart.md)初始化 PostgreSQL。PyPI 0.1.1 已有底层初始化和续跑接口，但没有下述高阶接口或 `pgcompany-create` 命令。

[命令行工具](../reference/cli-and-config.md#pgcompany-create)有三种模式：`light` 合成一家公司，`bootstrap` 建立初始状态，`simulate` 还会推进虚拟时钟。后两种模式可以使用显式参数，或传入经校验的 YAML/JSON 规格。配置入口是命令行和 Python，不是自然语言输入框或网页控制台。

```bash
uv run pgcompany-create --mode simulate --days 2 --freeze-snapshot --json
```

使用 Python 时，创建公司传入数据库连接，调度时传入**获取连接的函数**。以下示例采用 Compose 默认配置：

```python
from psycopg_pool import ConnectionPool
from pgcompany.contracts import DatabaseConfig
from pgcompany.simulation.facade import create_company, run_company_simulation

with ConnectionPool(DatabaseConfig().pooled_dsn) as pool:
    with pool.connection() as conn:
        boot = create_company(conn, actors=4, days=2, seed="readme-demo")
    run = run_company_simulation(
        pool.connection, company_id=boot.company_id, freeze_snapshot=True
    )
    print(run.company_id, run.split_tag, run.frozen_snapshot)
```

两种方式都会在库中保留公司。默认决策器不调用模型。快照只记录历史时点，设置 `mark_finished=True` 才会将公司转为只读终态。默认的 `eval_holdout` 数据不得用于训练；训练实验应另建 `train` 公司。

## 4. 受限实验控制面（Director）与双透镜只读透视器（Inspector）

为在不破坏真实性与评测公正性的前提下运维长周期模拟，控制面受到严格约束：

### 受限 `Director`（`pgcompany.operations.director`）

- **只诊断、不代做**：纯 `READ ONLY` 执行五步停滞诊断（精准区分下班/占线/单审批导致的健康 `reasonable_wait` 与真实卡死）；
- **仅允许合法激励**：只可投放授权的外部工作刺激或按死区/冷却调整权重，**严禁**伪造员工提交或替员工完成义务；
- **不可变干预审计（`control_interventions`）**：所有干预绑定精确 `commit_seq`，历史切片分叉零未来干预泄漏；
- **静态传递防火墙（`R11-DIRECTOR-NO-EVAL-SECRETS`）**：全图 BFS 检查确保 Director 绝不可能传递导入 `evaluation/` 或查询 `task_cases`。

### 双透镜只读透视器（`pgcompany.operations.inspector`）

用两个物理隔离的只读透镜透视任意运行中或已冻结的企业：

1. **因果审计透镜（`inspect_causal_timeline`）**：操作者视角全局回溯提交事件、因果血缘与控制面干预；
2. **角色切片透镜（`inspect_principal_slice`）**：100% 数学一致地复现某位员工在 `(snapshot_seq, as_of)` 看到的真实世界；
3. **确定性可见性差分（`explain_visibility_gap`）**：纯只读 SQL 精准解释为什么员工 $p$ 在 `(S, T)` 看不到实体 $e$（如文档撤权、未来 `available_at`、N 层嵌套子群退群、逻辑删除或离职），**零 LLM 猜测**。

```python
from pgcompany.operations import explain_visibility_gap, inspect_principal_slice

# 使用 Meridian 案例的公司 ID 和 14:30 UTC 的评测时刻。
gap = explain_visibility_gap(
    conn,
    company_id=company_id,
    principal_id="actor:maya",
    entity_id="doc:meridian_budget_cap",
    snapshot_seq=10,
    as_of=t_eval,
)
print(gap.reason, gap.explanation)
```

## 5. 这家公司适合用来评测吗？（仅 `main`） {#health}

接上面的建企 Python 示例，单独检查**模拟公司的质量**。这份报告不给智能体打分：

```python
import psycopg
from pgcompany.evaluation.health_report import generate_company_health_report

with psycopg.connect(DatabaseConfig().pooled_dsn) as conn:
    report = generate_company_health_report(conn, company_id=run.company_id)
print(report.format_markdown())
```

`FiveDimHealthReport` 分五个维度列出 20 项指标，不合成总分。每项指标都说明统计对象、时间窗、分子、分母、排除项及测量版本。

| 维度 | 检查示例 |
|---|---|
| 结构健康 | 汇报关系是否成环？权限与版本是否一致？ |
| 过程因果 | 任务真的卡住了，还是下一位审批人已经下班？ |
| 行为真实性 | 员工是否反复执行没有进展的动作？ |
| 材料可用性 | 记录是否有实质内容？内容是否随时间修订？ |
| 任务供给 | 已验证任务由多少个独立的证据簇支撑？ |

另列五项 RLVR 就绪度指标：长文档、多版本或未来记录、撤权与离职、未完成的非常规写入任务、干扰实体密度。所有 SQL 查询使用同一个只读快照。可选的行为分类在**事务结束后**运行。只有测量版本相同的结果才能比较趋势；缺失的分类不能算作负例。
