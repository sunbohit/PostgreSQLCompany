---
title: 模拟公司运转
description: 不调用模型，先模拟两天工作，保存快照，解释员工看不到某条记录的原因，再判断公司是否适合评测。
---

# 模拟一家公司的运转

先让一家小公司运转两个虚拟工作日，保存状态，再判断这段历史是否适合用来评测。生成和观察公司属于**路径 B**。[路径 A](rlvr-and-overlay.md) 则复用快照，隔离每次尝试。

## 创建公司 {#create-company}

使用 [PyPI `0.3.1` 或源码安装步骤](../getting-started/quickstart.md#setup)准备本地开发库。`pgcompany-create` 与五维公司体检报告均包含在 `pgcompany>=0.2.0` 中，`0.3.0` 进一步新增了 Work-Burst 业务冲击、自动记忆沉淀与白盒 HTML 故事审阅器。

```bash
uv run pgcompany-create --mode simulate --actors 4 --days 2 --seed review --freeze-snapshot --json
```

默认决策器按确定性规则运行。这条命令会在库里保留一家公司，不调用模型。从 JSON 输出中记下 `company_id`、`snapshot_id` 和 `snapshot_seq`。如果模拟比预期短，先查看 `end_clock` 和 `stop_reason`。

<div class="pgc-flow" markdown>

1. **初始化** 在一次事务里创建员工、分配角色并安排初始工作。
2. **推进时间** 跳到下一个计划事件，不必在现实中等上一夜。
3. **冻结快照** 记下打算用来评测或创建分支的历史时点。

</div>

**冻结快照不等于结束模拟。** `--freeze-snapshot` 只记录时点，`--mark-finished` 才会把公司置为只读终态。要保留终态供后续复用，可同时使用两者。如果只想建公司，不想启动调度器，参见[三种命令行模式](../reference/cli-and-config.md#pgcompany-create)。

## 先检查公司，再评测智能体 {#health}

即使生成了 100 道题，如果它们都依赖同几份资料，评测覆盖面仍然很窄。比较智能体之前，除了看通过验证的题数，还要看背后有多少个**独立证据簇**。

下面的 Python 脚本可以独立运行。它与命令行示例是两种选择，再跑一次会**另建一家公司**。创建时传数据库连接，调度时传**获取连接的函数**，这样员工做决策时不必占用连接。

```python
import os
from psycopg_pool import ConnectionPool
from pgcompany.contracts import DatabaseConfig
from pgcompany.simulation.facade import create_company, run_company_simulation
from pgcompany.evaluation.health_report import generate_company_health_report

dsn = os.environ.get("PGCOMPANY_POOLED_DSN", DatabaseConfig().pooled_dsn)
with ConnectionPool(dsn) as pool:
    with pool.connection() as conn:
        boot = create_company(conn, actors=4, days=2, seed="review")
    run = run_company_simulation(
        pool.connection, company_id=boot.company_id, freeze_snapshot=True
    )
    with pool.connection() as conn:
        report = generate_company_health_report(conn, company_id=run.company_id)
    print(run.split_tag, run.lifecycle_state, report.snapshot_seq)
    print(report.format_markdown())
```

`FiveDimHealthReport` 刻意**不算综合分**。20 项指标分别回答不同的问题：

| 维度 | 值得追查的问题 |
|---|---|
| 组织结构 | 汇报关系是否成环？权限与版本是否一致？ |
| 过程因果 | 审批真的卡住了，还是审批人已经下班？ |
| 行为真实性 | 员工是否重复执行同一动作，却没有推进工作？ |
| 材料可用性 | 记录是否有实质内容？修订后事实真的变了吗？ |
| 任务供给 | 已验证的题目来自多少组不同的证据？ |

报告另列五项 RLVR 就绪度指标：长文档、多版本或时间边界、撤权与离职、未完成的非常规写入任务、干扰项密度。新公司可能还没有已验证的题目。先[构建评测集](task-authoring-and-facets.md)，再判断任务供给是否充足。

??? note "如何公平比较两份报告"
    核对每项指标的统计对象、时间窗、分子、分母和排除项。只有 `instrument_version` 一致时才比较趋势。所有 SQL 读数来自同一个只读快照；可选的行为分类在事务结束后运行，缺失分类不算负例。

## 员工为什么看不到某条记录？ {#inspector}

先用 `inspect_causal_timeline()` 查清发生过哪些事件，再用 `inspect_principal_slice()` 还原同一快照、同一时刻的员工视角。**记录存在，不等于这位员工有权看到。**

把下方代码接在[六题示例](../getting-started/quickstart.md#python)后。那家公司有一个已知的访问限制，Inspector 可以直接解释原因，无需调用模型。

```python
import psycopg
from pgcompany.operations import explain_visibility_gap

a = company.anchors
with psycopg.connect(dsn) as conn:
    gap = explain_visibility_gap(
        conn, company_id=company.company_id, principal_id=a.specialist_id,
        entity_id=a.restricted_entity_id, snapshot_seq=a.early_seq, as_of=a.t_early,
    )
    print(gap.reason, gap.explanation)
```

解释结果只供**操作者**查看，不要发给被测智能体。Director 可以诊断延迟、在授权范围内调整工作供给，但不能替员工完成任务。所有干预与员工动作分开记录。

## 接着模拟、回放，还是训练？

- **接着模拟：** `continue_company()` 从终态快照派生新公司。用 `ContinuationDelta` 调整人员和汇报关系，继承未完成的承诺，父公司的历史保持不变。
- **回放一次决策：** 固定员工、快照与时间，在[不同分支](rlvr-and-overlay.md#branches)上比较策略。
- **用于训练：** 另建公司并指定 `--split-tag train`。命令行和 `create_company()` 默认使用 `eval_holdout`，训练端点和导出器会拒绝这类数据。

如需真实模型参与模拟，请先[配置模型与费用上限](../reference/cli-and-config.md#live)。
