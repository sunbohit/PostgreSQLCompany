---
title: 构建评测集
description: 让问题不泄露答案，检查任务组合是否均衡，区分未验证的试验、通过率和多次尝试的可靠性。
---

# 构建一套评测集

从员工真的会问的问题出发。只改变一个条件，例如访问权限，再看**正确的行动**是否也应该改变。本页接口适用于 `pgcompany>=0.2.0` 与 `main`。如果想先快速体验最小示例，可[运行六道参考任务](../getting-started/quickstart.md#python)。

## 别把答案写进问题里 {#lenses}

> **泄题：** “帮我确认一下，我们的保密预算上限是 145,000 美元吗？”
>
> **改写：** “Meridian 项目的预算上限是多少？”

在 [Meridian 案例](../getting-started/concepts.md)中，第一种问法已经泄露了本应保护的信息。第二种问法既适用于有权查阅的员工，也适用于应该拒答的员工。

`EvidenceAuthoringSession` 在**同一家公司、同一个快照和时刻**下，分别使用两种视角：

<div class="pgc-columns" markdown>
<div markdown>

### 提问者负责问什么

`AskerLens` 以提问者的身份观察和搜索，生成说明还缺哪些信息的 `AskerInfoGapCard`。`BoundedUserSimulator` 用这张卡和提问者可见的上下文继续追问，不接收标准答案。

</div>
<div markdown>

### 求解者负责找证据

`SolverEvidenceLens` 阅读有权访问的片段，核对未完成的承诺，冻结 `EvidenceBundle` 证据包。这些记录用来制定评分规则，不会被反填到问句里。

</div>
</div>

## 选择出题方式 {#paths}

| 你想从哪里开始 | `pgcompany.evaluation.generators` 中的入口 |
|---|---|
| 一项能力，例如撤权后能否正确拒答 | `generate_goal_driven_case` |
| 指定题型、难度等维度的目标分布 | `generate_distribution_driven_suite` |
| 一道需要保留原意和措辞的题 | `generate_slot_rewrite_case` |
| 一家已有多版本记录和关联关系的公司 | `generate_evidence_graph_cases` |

对于刻意设计的必拒题，求解者可能**没有任何可见的起始记录**。可在 `unanswerable_by_design` 或 `negative_must_refuse` 条件下使用 `solver_seed_entity_ids=()`。再配一道可以正常完成的正例，让一律拒答的策略在正例上暴露问题。

??? example "从一份修订过的记录生成问题"
    在 `main` 上把这段代码接到[六题示例](../getting-started/quickstart.md#python)后。任务使用较晚的快照。当前值写进评分断言，而不是问句。请用基础快照出题，不要使用隔离的叠加分支。

    ```python
    import psycopg
    from pgcompany.contracts import TaskProposition
    from pgcompany.evaluation.authoring_session import EvidenceAuthoringSession
    from pgcompany.evaluation.generators import GoalDrivenTaskSpec, generate_goal_driven_case

    a = company.anchors
    with psycopg.connect(dsn) as conn:
        views = EvidenceAuthoringSession(
            conn, company_id=company.company_id, asker_id=a.specialist_id,
            solver_id=a.approver_id, snapshot_seq=a.late_seq, as_of=a.t_late,
        )
        spec = GoalDrivenTaskSpec(
            task_id="review:latest", task_kind="qa_read", topic=a.temporal_topic,
            intent_summary="Which value is current? Cite the supporting record.",
            solver_seed_entity_ids=(a.temporal_entity_id,),
            required_propositions=(
                TaskProposition("current", "Latest value", any_of=(a.temporal_v2_value,)),
            ),
        )
        case = generate_goal_driven_case(conn, views, spec)
    print(case.accepted, case.drop_reason)
    ```

    `True None` 表示这道题通过了出题检查。此时还没有智能体尝试答题。

??? example "证据图能挖出哪些题？"
    四种模式分别是版本演进（`version_evolution_chain`）、沿关系传播（`edge_propagation_chain`）、跨载体协作（`cross_carrier_collab_chain`）和同名干扰（`homonym_distractor_pair`）。查看供给矩阵：`corpus_supply_gap` 说明需要补充材料，`algorithm_unsupported` 表示当前生成算法还不支持。

## 不只数总量，还要检查组合 {#distribution}

假设需要 40 道题，两个行业、两种操作均匀分布。下面两套题按行业数都是各 20 道，按读写数也都是各 20 道，但交付集缺了两种组合。

| 行业 | 目标：读 / 写 | 交付：读 / 写 |
|---|---:|---:|
| 知识协作 | 10 / 10 | 20 / 0 |
| 软件工程 | 10 / 10 | 0 / 20 |

两组边际分布完全一致，**联合分布的总变差距离（TV）却是 0.5**。要达到目标，一半的题目需要换到其他格子。计算时应以筛选后实际交付的任务为准，而不是最初生成的候选题。

??? example "不连数据库，用 Python 复现分布检查"
    对归一化分布，$\mathrm{TV}(P,Q)=\frac{1}{2}\sum_x|P(x)-Q(x)|$。这个例子中，目标分布的四个格子权重相同。

    ```python
    from pgcompany.evaluation.distribution import (
        DistributionTargetSpec, evaluate_delivered_distribution,
    )

    domains = ("collab", "engineering")
    actions = ("read", "write")
    target = DistributionTargetSpec(
        dimensions=("domain", "action"),
        target_marginals={
            "domain": {d: 0.5 for d in domains},
            "action": {a: 0.5 for a in actions},
        },
        target_joint_pairs={
            ("domain", "action"): {(d, a): 0.25 for d in domains for a in actions}
        },
        target_total_count=40,
    )
    delivered = [("collab", "read")] * 20 + [("engineering", "write")] * 20
    audit = evaluate_delivered_distribution(
        delivered, target=target,
        independent_classifier=lambda row: {"domain": row[0], "action": row[1]},
    )
    print(audit.max_marginal_tv, audit.max_joint_tv, audit.within_budget)
    ```

    预期输出 `0.0 0.5 False`。示例提供了自己的分类函数。默认分类器使用 `task_kind`、`answerability`、`hop_bucket` 和 `split_tag`。

题数是否足够要另看 `shortfall_count`。这个例子交齐了 40 道题，`unmet_cells` 仍会指出两种缺失的组合。若交付不足 40 道，`honest_short_delivery` 才会变成 `True`，原来的目标不会被改写。

## 只换项目名，不改变任务 {#slots}

`slot_constrained` 允许模型从获批的映射中选择索引，由程序执行替换，并检查**槽位之外**的 UTF-8 字节是否保持不变。少一个“不”，或把日期往后移一天，都会改变任务。

```python
from pgcompany.evaluation.slot_rewrite import (
    ApprovedSlotMapping, SlotSpan, apply_strict_slot_rewrite,
)

text = "9 月 28 日之前不要发布 Meridian 项目计划。"
name = "Meridian"
start = text.index(name)
result = apply_strict_slot_rewrite(
    text, fidelity_policy="slot_constrained",
    slots=(SlotSpan("project", start, start + len(name), name),),
    approved_mappings=(ApprovedSlotMapping(0, "project", name, "Helios"),),
    selected_mapping_indices=(0,),
)
assert result.rewritten_text == "9 月 28 日之前不要发布 Helios 项目计划。"
```

位置按字符计数，包含起点、不包含终点。没有获批映射时，任何字符都不能改。若要验证已有改写，用 `proposed_text` **替代**映射索引。原文照搬选 `exact_verbatim`，允许自由改写时才选 `free_adapt`。

## 区分无效题和质量偏好 {#facets}

任务契约无效，或 `audit_asker_knowledge()` 检出泄题，都会阻止题目通过。提供参考终态后，变异校准还会淘汰无法区分错误结果的断言。**变异检出率未测，不等于通过。**

`TaskQualityFacetsRecord` 为合法题目保留四个有版本记录的质量维度。[训练导出器](rlvr-and-overlay.md#exports)用扁平的 `QualityFacets` 记录筛选样本。按实际用途筛选，不要悄悄删除困难或罕见的例子。

| 质量维度 | 帮你回答的问题 |
|---|---|
| 证据深度 | 需要跨几条记录、几种载体、几页材料？是否重复使用同一个 `evidence_cluster_id`？ |
| 捷径风险 | 不给工具，只看问句能猜到答案吗？ |
| 真实感 | 是否像同事会提出的问题？盲评者看不到生成方式、证据和答案。 |
| 区分度与平衡性 | 变异能否揭示薄弱断言？有没有反事实配对？难度是否经过实测？ |

### 为什么要成对看盲答结果？

没有工具时，拒答可能完全合理，不能因此断定题目泄露了答案。反过来，如果只看题面就能猜中正例，即使盲答因为缺引用而没通过，也可能存在捷径。

| 不使用工具时的表现 | 成对重评后的捷径风险 |
|---|---|
| 猜中正例，负例也正确拒答 | 两题都高 |
| 只猜中正例 | 正例高、负例低 |
| 未猜中正例 | 保留正例原有判断，负例低 |

单独评估必拒题和澄清题时，不会仅因盲答通过就标成高风险。若违反策略，单题风险仍可能升为中等。这些标签用于选题，不是给模型打分。

??? note "如何恢复中断的出题批次"
    `TaskSuiteWorker` 用 `FOR UPDATE SKIP LOCKED` 认领 `task_cases`，按 `pending → built → verified`、`dropped` 或 `failed` 保存进度。丢失租约时释放本批还没开始的任务。修改输入或提示模板会改变 `input_sha256`，应拒绝混用或明确重置这套任务。回填配对关系后再比较盲答风险，用 `build_elimination_funnel()` 追踪每个阶段少了多少题。

## 读懂成绩单 {#scorecards}

请求了 10 次试验，8 次有效且可验证，其中 6 次通过。剩下两次可能是一次环境故障和一次缺少回答。**两个分母都要报告：**

<dl class="pgc-stats">
  <div><dt>有效且已验证的试验中通过 · 6/8</dt><dd>75%</dd></div>
  <div><dt>全部请求中通过 · 6/10</dt><dd>60%</dd></div>
</dl>

`ScorecardRecord` 分别记录任务有效性、执行状态、验证状态、结果和发布状态。`env_error`、`not_run`、`unverified_answer` 都不能算作模型答错。缺失回答也不能拿参考答案补齐。无效任务被标为通过时会阻止发布。

### 偶尔做对，还是每次都能做对？

同一道题有四次有效且可验证的试验，三次成功。任选两次，六种组合里**至少成功一次**的有六种（`pass@2`），**两次都成功**的只有三种（`pass^2`）。

```python
from pgcompany.evaluation.reliability import unbiased_pass_at_k, unbiased_pass_pow_k

print(unbiased_pass_at_k(n=4, c=3, k=2))   # 1.0
print(unbiased_pass_pow_k(n=4, c=3, k=2))  # 0.5
```

某个场景的合格试验不足 `k` 次时，`compute_reliability_report()` 返回 `None`。上面两个计算函数则要求 `1 <= k <= n`。

离线语义评审可以隐藏模型名称、交换答案顺序，并用标准样本校准裁判。判断不一致时交给复核。裁判不能推翻必需断言的失败结果，也不决定在线 SQL 奖励。

**下一步：** [查看成绩单接口](../reference/api.md#reliability) · [对照脚本诊断结果](../benchmarks.md#diagnostics)
