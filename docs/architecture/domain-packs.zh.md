---
title: 行业包与扩展
description: 对照交付计划、代码评审和采购单的业务约束。查看工具注册表，了解如何扩展新行业。
---

# 员工可以做什么？

开发者可以发起评审，却不能批准自己的代码。采购员看得到报价，也不能批准超预算的订单。**行业包（Domain Pack）**定义一个工作场景中的记录、动作和规则。

## 对照三个行业 {#packs}

=== "知识协作"

    **更新交付计划，不扩大预算文档的可见范围。** 在评论中提及同事不会自动授予访问权限。改名和修改权限也不等于编辑正文。

    `knowledge_collab` · 8 类记录 · 14 个工具

    | 任务 | 工具 |
    |---|---|
    | 阅读与沟通 | `read_record`、`send_message` |
    | 管理文档 | `publish_document`、`update_document_acl`、`rename_document`、`comment_on_document`、`delete_document_comment` |
    | 组织会议 | `schedule_meeting`、`cancel_meeting`、`complete_meeting`、`publish_meeting_transcript` |
    | 记录其他动作 | `record_venue_action`、`approve_request`、`manage_group_membership` |

    开会之前可以看到邀请，但会议结束前不能发布转写稿。

=== "软件工程"

    **独立评审通过后再合并变更。** 作者和代码贡献者都不能自批。提交新版本后，`head_sha` 改变，旧批准失效。

    `software_eng` · 5 类记录 · 9 个工具

    | 任务 | 工具 |
    |---|---|
    | 调查问题 | `read_record`、`create_issue`、`disclose_issue` |
    | 评审与发布 | `open_pull_request`、`submit_code_review`、`merge_pull_request`、`create_release` |
    | 安排值班 | `schedule_oncall_shift`、`cancel_oncall_shift` |

    合并变更和关闭关联问题在同一事务中完成。同一资源的值班时段不能重叠。

=== "供应链"

    **在预算内批准采购单。** 操作者需要 `procurement_approver` 角色，订单金额也不能超过询价单设定的 `budget_cap_usd`。

    `supply_chain` · 5 类记录 · 7 个工具

    | 任务 | 工具 |
    |---|---|
    | 询价、报价与审批 | `read_record`、`issue_rfq`、`submit_vendor_quote`、`approve_purchase_order` |
    | 分配库存 | `allocate_inventory_lot` |
    | 预约仓库月台 | `reserve_warehouse_dock`、`cancel_warehouse_dock` |

    分配库存时检查当前版本和 `max_units`。同一月台不能被重复预约到重叠时段。

## 查看工具注册表 {#registry}

这段代码不需要数据库。三个行业包**共注册 30 个工具，去重后有 28 个名称**，因为每个包都有 `read_record`。[可选会话检索工具](../guides/rlvr-and-overlay.md#session-retrieval)另计。注册表列出全部能力，不代表某位员工都能使用。

```python
from pgcompany.domains import build_default_registry

registry = build_default_registry()
for pack_id in registry.list_packs():
    pack = registry.get(pack_id)
    print(pack_id, len(pack.canonical_tools()), pack.entity_types)
```

## 扩展新行业 {#extend}

先设计**一组允许与拒绝的对照**。例如，定义谁能批准报销，再让报销申请人尝试批准同一张单据。

1. 实现 [DomainPack 协议](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/kernel/domain_pack.py)。声明 `pack_id`、`pack_version`、`entity_types` 和 `edge_kinds`，用强类型元数据表达行业特有字段。
2. 在 `canonical_tools()` 中列出业务动作，用 `is_tool_authorized()` 判断角色和能力。注册表拒绝通用数据库操作和重名工具。
3. 用只读上下文实现 `compile_tool()`，返回 `CompiledToolAction`，表示读取结果、拒绝或交给内核的命令。身份与时间由内核提供，不能由模型自报。
4. 调用 `registry.register(pack)` 注册行业包，并把注册表传给会话。测试允许、拒绝、版本过期和额外写入四种情况。

注册行业包只定义了工具，**不会自动生成**新行业的场景、合成模板和评分规则。接下来可以[根据证据构造评测任务](../guides/task-authoring-and-facets.md)。
