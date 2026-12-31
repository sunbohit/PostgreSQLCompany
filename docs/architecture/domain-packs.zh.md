---
title: 行业领域包与扩展
description: 了解内置的 3 套行业 Domain Pack（共 30 个语义业务工具），以及如何零内核改动扩展新行业垂直领域。
---

# 行业领域包（Domain Pack）与扩展

在 PostgreSQLCompany 中，模拟角色永远拿不到裸 SQL 或通用 CRUD 工具（如 `upsert_row`）。每个行业通过声明式 **`DomainPack`** 插件注入**强类型业务语义工具**与**领域硬不变量**。

在 `knowledge_collab` 之后先后接入 **`software_eng`** 和 **`supply_chain`**，对 `contracts/`、`kernel/`、`simulation/`、`agents/` 与 `evaluation/` 全部保持 **0 行修改**。

---

## 1. 三套内置行业包

三套行业包定义了 **18 种实体**，共注册 **30 个业务工具**（14 + 9 + 7）。三个包均注册了 `read_record`，因此去重后是 28 个工具名。[可选的会话检索工具](../guides/rlvr-and-overlay.md#session-retrieval)另计。

| 行业包 | 实体类型 | 业务语义工具 | 内置硬不变量 |
|---|---|---|---|
| **`knowledge_collab`** | `message`、`document`、`doc_comment`、`meeting`、`meeting_minutes`、`transcript`、`approval_request`、`venue_receipt` **（8 类）** | `read_record`、`send_message`、`publish_document`、`update_document_acl`、`rename_document`、`comment_on_document`、`delete_document_comment`、`schedule_meeting`、`cancel_meeting`、`complete_meeting`、`publish_meeting_transcript`、`record_venue_action`、`approve_request`、`manage_group_membership` **（14 个）** | 不可变消息（多跳转发溯源 + 发信时刻冻结邮件组 ACL）；不可伪造文档动作账本（改 ACL/重命名 ≠ 改正文）；评论 `@mentions` 不自动扩权；三阶段会议（`[start, end)` GiST 排他、审计取消、会后 `transcript` 门控在 `available_at >= end_at`）；仅限与会者的线下 `venue_receipt`（`is_written_publication=False`）；反自批 |
| **`software_eng`** | `issue`、`pull_request`、`code_review`、`release`、`oncall_shift` **（5 类）** | `read_record`、`create_issue`、`disclose_issue`、`open_pull_request`、`submit_code_review`、`merge_pull_request`、`create_release`、`schedule_oncall_shift`、`cancel_oncall_shift` **（9 个）** | PR 作者及贡献者均禁止自批；新 `head_sha` 自动作废旧批准；原子合并自动关闭关联 Issue；发布窗口与值班 `tstzrange` 排他；隔离 `space:secops` 外部安全报告 |
| **`supply_chain`** | `rfq`、`vendor_quote`、`purchase_order`、`inventory_lot`、`shipment_slot` **（5 类）** | `read_record`、`issue_rfq`、`submit_vendor_quote`、`approve_purchase_order`、`allocate_inventory_lot`、`reserve_warehouse_dock`、`cancel_warehouse_dock` **（7 个）** | `procurement_approver` 审批角色门控与 RFQ `budget_cap_usd` 硬预算上限 + 同步关闭义务；受 `max_units` 守卫的乐观锁库存批次分配；仓库月台 `[start, end)` `tstzrange` GiST 排他；供应商报价线程严格隔离 |

---

## 2. 确定性 `tool_compile` 如何守住防线

每当 Agent 发出工具调用，`pgcompany.kernel.tool_compile.execute_tool()` 绝不轻信模型自报的身份或时间戳：

1. **防伪造剥离**：自动剥除可伪造系统字段（`actor_id`、`sender`、`approver_id`、`occurred_at`、`commit_seq`、`origin_kind`、`worker_epoch`），统一注入内核可信主体身份与虚拟时钟时刻；
2. **严格契约校验**：所有工具入参必须通过 `extra="forbid"` 的 Pydantic v2 模型校验后才编译为 `KernelCommand`；
3. **写前鉴权与领域守卫**：在精确的 `(snapshot_seq, as_of)` 切片（或 Overlay 分支的 `base ⊕ branch_delta`）上执行读权、角色门控、反自批、预算上限与防跨类型覆盖校验；
4. **中性 Fail-Closed 拒载**：越权操作仅向角色返回中性的 `Resource unavailable` 或结构化业务拒绝，不泄露私密标题与数值，详细诊断仅落操作者审计日志。

---

## 3. 编写你自己的行业 `DomainPack`

你可以零内核改动地扩展**医疗协作、财务审计、法务取证或智能制造**等任意垂直行业：

```python
from pgcompany.domains import build_default_registry
from pgcompany.kernel.domain_pack import DomainPackRegistry

# 查看所有已注册的内置行业包及语义工具清单
registry: DomainPackRegistry = build_default_registry()
for pack_id in registry.list_packs():
    pack = registry.get(pack_id)
    tool_names = [spec.canonical_name for spec in pack.canonical_tools()]
    print(f"{pack_id}: {len(tool_names)} tools -> {', '.join(tool_names)}")
```

### 新增行业包五步清单

1. **建立独立子包** `src/pgcompany/domains/<your_pack>/`（`R5-DOMAINS-ISOLATED` 保证它仅依赖 `pgcompany.contracts.*` 与 `pgcompany.kernel.*`）；
2. **定义 Pydantic v2 结构化元数据模型**（`ConfigDict(extra="forbid", frozen=True)`），确保每条 `entity_versions.metadata_json` 100% Round-Trip；
3. **声明业务语义工具名**（严禁 `create_entity`、`update_row`、`sql_exec` 等裸 CRUD 名称，由 `is_forbidden_crud_tool_name()` 自动拦截）；
4. **实现确定性 `compile_tool()` 处理器**，输出由 `EntityWrite`、`EdgeWrite`、`ObligationWrite`、`ReservationSpec` 与 `EventSpec` 组成的 `KernelCommand`；
5. **注册至 `DomainPackRegistry`**——`observe()`、`PgHybridRetriever`、`fork_company()`、`OverlayStoreAdapter`、`LocalEnvSession` 与 `SQLTaskVerifier` **全部自动开箱支持，零内核改动**！
