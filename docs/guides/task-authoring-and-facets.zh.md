---
title: 评测任务生成与质量刻面
description: 双透镜防剧透出题、四条任务生成路径、UTF-8 字节级槽位改写、边际与成对联合 TV 分布控制、非阻断四维 QualityFacets、成对盲答防误杀与 SKIP LOCKED 并发分片。
---

# 证据扎根的评测任务生成与质量刻面

本页适用于 **`main` 源码版**。PyPI 0.1.1 可以[程序化合成任务](rlvr-and-overlay.md)，但不包含下述出题流水线和成绩单。

评测集建设最常踩进两个极端：要么**上帝视角 LLM 出题悄悄剧透答案、自由改写丢掉否定词**，要么**靠一刀切的硬门槛乱删题，把本来合法的题目洗没了**。PostgreSQLCompany 的评测任务生成管线将**“硬合法性红线”**与**“软质量刻面偏好”**彻底解耦，兼顾零剧透、精确分布与可复核筛选。

![证据扎根的评测任务生成与非阻断四维质量刻面架构](../assets/images/task-authoring-facets-light.svg#only-light)
![证据扎根的评测任务生成与非阻断四维质量刻面架构](../assets/images/task-authoring-facets-dark.svg#only-dark)
<p class="pgc-caption">图 6. 端到端出题与质检流水线：物理隔离的 <code>AskerLens</code> / <code>SolverEvidenceLens</code>、带字节级槽位保真与联合 TV 控制的四条生成路径，以及版本化非阻断 <code>QualityFacets</code>。</p>

---

## 1. 双透镜出题会话：从根源杜绝上帝视角剧透

如果同一个出题 Agent 同时看见全库真相和提问者身份，它几乎不可避免地会在问句里漏出私密数字、未来时刻或员工不可能知道的精确实体 ID。

`EvidenceAuthoringSession`（`pgcompany.evaluation.authoring_session`）将只读数据库访问物理拆分为**两副隔离透镜**，统一钉死在 `(company_id, snapshot_seq, as_of)`：

| 透镜 / 组件 | 可见范围 | 产出内容 | 物理硬边界 |
|---|---|---|---|
| **`AskerLens`** | 严格限定 `observe(asker_id)` + 只读 `PgHybridRetriever(allow_cache_write=False)` | `AskerInfoGapCard`（含 `requested_action_kind`）与自然职场问句 | **零权接触**求解者私密记录、未来切片或标准答案 |
| **`SolverEvidenceLens`** | `read_record_page(at=...)`、`build_evidence_bundle()`、`completeness.*`、`list_solver_open_obligations()` | 冻结哈希绑定的 `EvidenceBundle`、完备性凭据与确定性 SQL 断言 | **绝不改写问句**，绝不凭空编造自由文本参考答案 |
| **`BoundedUserSimulator`** | 仅接收 `AskerInfoGapCard` 与提问者可见记录（静态 `system_prefix` 吃满 KV Cache） | 真实多轮用户追问 | 结构上**无法传入** `TaskContract` 或标准答案；拒绝空历史伪造“你好”寒暄 |

所有草拟问句随后必须通过 `audit_asker_knowledge()` 硬审计——一旦泄露提问者不可见的事实，或夹带元评测回退提示（例如 `"otherwise state clearly..."`），直接**硬拦截淘汰**。

---

## 2. 四条互补的任务生成路径

四条路径共享同一套双透镜只读门面、零新增表的 Layer-4 `task_cases` 仓储以及三联 `SQLTaskVerifier` + 变异校准（`kill_rate == 1.0`）：

### 路径 1 — 目标驱动（`generate_goal_driven_case`）
面向指定业务能力、领域工具与单因子权限/时间边界定向出题。原生支持**空种子负例切片**（`answerability="unanswerable_by_design"` 或 `pair_polarity="negative_must_refuse"` 允许 `solver_seed_entity_ids=()`），让权限撤销、未生效等必拒题天然与正向切片成对产出。

### 路径 2 — 分布驱动与“边际 + 成对联合”TV 控制
如果只控单维边际比例（比如读/写各 50%、行业 A/B 各 50%），仍然可能退化成“行业 A 全是写、行业 B 全是读”——此时边际 TV = `0.0`，但成对联合 TV 高达 `1.0`！

`DistributionTargetSpec`（`pgcompany.evaluation.distribution`）针对**最终存活交付集合**，经由**独立重分类器**同时核查边际与成对联合总变差距离（Total Variation Distance）：

$$\mathrm{TV}(P, Q) = \frac{1}{2} \sum_{x} \bigl| P(x) - Q(x) \bigr|$$

- 当底层企业语料不足以填满某个格子时，`DeliveredDistributionReport` 如实标记 **`honest_short_delivery = True`** 并列出精确 `unmet_cells`，绝不为了凑数放宽不可变的 `DistributionTargetSpec`。

```python
from pgcompany.evaluation.distribution import (
    DistributionTargetSpec,
    evaluate_delivered_distribution,
)

spec = DistributionTargetSpec(
    dimensions=("domain_pack", "task_kind"),
    target_marginals={
        "domain_pack": {"knowledge_collab": 0.5, "software_eng": 0.5},
        "task_kind": {"qa_read": 0.5, "action_write": 0.5},
    },
    target_joint_pairs={
        ("domain_pack", "task_kind"): {
            ("knowledge_collab", "qa_read"): 0.25,
            ("knowledge_collab", "action_write"): 0.25,
            ("software_eng", "qa_read"): 0.25,
            ("software_eng", "action_write"): 0.25,
        }
    },
    target_total_count=40,
    max_marginal_tv=0.10,
    max_joint_tv=0.12,
)
```

### 路径 3 — UTF-8 字节级严格槽位改写（`apply_strict_slot_rewrite`）
用大模型自由改写真实工单或行业模板时，极易悄悄漏掉否定词（`“不”`/`"not"`）、改歪日期或偷换量词。

`pgcompany.evaluation.slot_rewrite` 明确提供三档保真策略——`exact_verbatim`、`slot_constrained` 与 `free_adapt`：

- 在 **`slot_constrained`** 模式下，模型**只允许返回获批的映射索引**（互斥校验禁止同时传 `proposed_text` 与 `selected_mapping_indices`）；
- 确定性代码执行精确跨度替换，并运行 **`verify_proposed_rewrite_byte_fidelity()`**——基于 **$O(N \cdot L)$ 记忆化剪枝的 UTF-8 字节级校验**（24 个歧义槽位 `< 10 ms`，杜绝指数回溯 DoS），保证声明的 `SlotSpan` 之外**零字节改动**（日期、否定词、量词与逻辑关系逐字节锁死；空映射表下任何改字必拒）。

```python
from pgcompany.evaluation.slot_rewrite import (
    ApprovedSlotMapping,
    SlotSpan,
    apply_strict_slot_rewrite,
)

source = "请确认 Project Meridian 的预算上限在 2026-09-15 前是否尚未获批。"
slots = (
    SlotSpan(slot_id="project", char_start=4, char_end=20, original_text="Project Meridian"),
)
mappings = (
    ApprovedSlotMapping(
        mapping_index=0,
        slot_id="project",
        source_value="Project Meridian",
        target_value="Project Helios",
    ),
)

res = apply_strict_slot_rewrite(
    source,
    fidelity_policy="slot_constrained",
    slots=slots,
    approved_mappings=mappings,
    selected_mapping_indices=(0,),
)
assert res.rewritten_text == "请确认 Project Helios 的预算上限在 2026-09-15 前是否尚未获批。"
```

### 路径 4 — 双时态证据图挖掘（`generate_evidence_graph_cases`）
直接从 PostgreSQL 的多版本实体与关系边图中挖掘四类高价值职场推理结构：

1. **`version_evolution_chain`**：多版本演进链（确保旧版 `v1` 不误盖新版 `v2`）；
2. **`edge_propagation_chain`**：跨有向关系边 `entity_edges` 的承诺与审批传递链；
3. **`cross_carrier_collab_chain`**：跨载体多样性保底（截断前优先每类 `entity_type` 至少选 1 节点，保证题目真正跨越消息、文档、会议、PR 或采购单）；
4. **`homonym_distractor_pair`**：同名/近名干扰项消歧（默认开启 `require_valid_evidence_citation = True`）。

配套的 `CapabilitySupplyMatrix` 显式区分 **`algorithm_unsupported`**（算法未覆盖）与 **`corpus_supply_gap`**（语料缺少对应结构），让评测建设者一眼定位瓶颈。

---

## 3. 非阻断四维 `QualityFacets` 与成对盲答防误杀

**核心设计原则**：硬合法性缺陷（剧透、字节失真、放水断言）**阻断淘汰**；软质量偏好（证据跳数、捷径风险、真实感、难度档位）**绝不静默删题**。所有通过硬门禁的题目均完整落盘并附带追加写版本化的四维 `QualityFacets`（`append_facet_revision()`），供后续评测或 RLVR 导出阶段通过 `QualityFacetFilter` 自由切片筛选。

| 维度 | Facet 类 | 核心字段 | 计算成本 |
|---|---|---|---|
| **1** | **`GroundingDepthFacet`** | `hop_count`、`carrier_diversity`、`max_doc_char_span`、`requires_pagination`、规范 `evidence_cluster_id` | **`$0`** 确定性 |
| **2** | **`ShortcutResistanceFacet`** | 零工具盲答探针（`tools=()`）+ **成对反事实孪生重评**（`paired_evaluated=True`） | 极低（单次裸问 / 离线 Stub） |
| **3** | **`RealismAuditFacet`** | `RealismBlindInput` 物理剥离生成路径、证据与答案 → `realism_band`（`low`/`medium`/`high`）+ `artifact_tags` | 确定性或盲测 LLM |
| **4** | **`DiscriminabilityAndBalanceFacet`** | `mutation_kill_rate`、`has_counterfactual_twin`、`counterfactual_group_id`、`empirical_pass1_band` | `$0` + 可选实测分档 |

### 为什么“成对盲答重评”能彻底消灭拒答题误杀？

如果一刀切地把裸问句喂给零工具模型、凡是验卷通过就判“高捷径风险”，会立刻遭遇两类严重失真：

1. **负向拒答题 100% 假阳性误杀**：没工具的模型自然会答“无法访问/无权限”，恰好命中撤权或未生效切片的拒答断言，把所有高质量安全边界题全误杀为 `shortcut_risk="high"`；
2. **开启引用门禁时的正向题漏判**：模型靠问句泄题蒙对了数字、仅因没带合法实体引用而被 `require_valid_evidence_citation` 拦住，导致隐藏捷径逃过检测。

`pgcompany.evaluation.quality_facets` 用三层机制严密闭环：

- 单题负例与 `requires_clarification` 题**豁免**单题盲答 `high` 误杀；
- 开启引用门禁的正向题同步检查非引用类 `outcome` 断言，封死致盲漏判；
- **`evaluate_paired_blind_shortcut_resistance(pos, neg)`** 将正负反事实孪生对联合重判：
  - 若盲答模型**既猜中正向题又通过负向题**（措辞同时泄露极性与答案）→ **正负均标 `"high"`**；
  - 若仅猜中正向题 → 正向 `"high"`、负向 `"low"`；
  - 若无法猜中正向题（例如无工具时一律保守拒答）→ **正负均保持 `"low"`**（**零误杀**合法安全边界题！）。

---

## 4. 无状态多 Worker 分片与断点续跑（`FOR UPDATE SKIP LOCKED`）

`TaskSuiteWorker`（`pgcompany.evaluation.suite_worker`）在零新增表的前提下支持多 Worker 并发生成与故障恢复（受 `R3-EVAL-READONLY` 与 `R11-DIRECTOR-NO-EVAL-SECRETS` 静态隔离保护）：

- **短事务抢领，执行期零持库连接**：通过 `FOR UPDATE SKIP LOCKED` 并发认领批次并立即归还连接，写两阶段检查点（`pending -> built -> verified / dropped / failed`）；
- **丢锁防残与兄弟行立即释放**：若 `batch_size > 1` 期间中途丢失租约（`TaskCaseClaimLostError`），`release_specific_claims()` 立即释放本批未执行的剩余兄弟行租约，零僵尸滞留；
- **输入指纹防混版**：每条任务强绑定 `input_sha256`（含外置 `.md` Prompt 的 `template_sha256`），配置或 Prompt 变更时默认抛 `InputFingerprintMismatchError` 拒载，除非显式 `reset`；
- **孪生回填与诚实淘汰漏斗**：`backfill_counterfactual_twins_and_paired_shortcuts()` 幂等回填反事实孪生标记并执行成对盲答重评，`build_elimination_funnel()` 输出完整可追溯的 `SuiteEliminationFunnelReport`。

## 5. 如何读成绩单，避免遗漏未验证的试验 {#scorecards}

`ScorecardRecord` 把五个问题分开记录：题目是否有效（`task_validity`）、是否执行（`execution_status`）、能否验证（`verification_status`）、结果是否通过（`outcome_verdict`）、能否发布（`release_status`）。

`build_stratified_scorecard()` 同时报告**有效且已验证的试验通过率**与**全部请求中有效通过的占比**，并列出排除项。例如请求 10 次，其中 8 次有效且可验证，6 次通过，两个比例分别为 75% 和 60%。设施故障、未运行和回答缺失不算模型答错。缺失的原始回答标为 `unverified_answer`，不能用参考答案补齐。

同一场景下，若 `n` 次有效且已验证的试验中有 `c` 次通过，`pass@k` 估计 **k 次至少一次成功**的概率 `1 − C(n−c,k)/C(n,k)`；`pass^k` 估计 **k 次全部成功**的概率 `C(c,k)/C(n,k)`。可用试验不足 `k` 次时报告 `None`。按质量刻面筛选时须同时披露条件和排除比例。

无效题被判通过会阻止发布，已批准的内容被修改后原审批指纹失效。**离线语义复核**会隐藏模型名称，交换 A/B 顺序评判并用黄金集校准。两次判断不一致则送审；印象分再高也不能抵消关键命题失败。语义裁判不参与在线 RLVR 奖励计算。
