---
title: Domain packs
description: Compare the business rules for a delivery plan, a pull request and a purchase order. Inspect the registry and learn how to add a domain.
---

# What can an employee do?

A developer can request a review, but cannot approve their own change. A buyer may see a quote, but cannot approve an order above budget. A **domain pack** defines the records, actions and rules for one workplace.

## Compare three workplaces {#packs}

=== "Collaboration"

    **Update a delivery plan without granting access to the budget.** Mentioning someone in a comment doesn’t give them access. Renaming a document or changing its permissions is not a body edit.

    `knowledge_collab` · 8 record types · 14 tools

    | Work | Tools |
    |---|---|
    | Read and communicate | `read_record`, `send_message` |
    | Manage documents | `publish_document`, `update_document_acl`, `rename_document`, `comment_on_document`, `delete_document_comment` |
    | Run a meeting | `schedule_meeting`, `cancel_meeting`, `complete_meeting`, `publish_meeting_transcript` |
    | Record other actions | `record_venue_action`, `approve_request`, `manage_group_membership` |

    A meeting invitation can be visible before the meeting. A transcript cannot be published before it ends.

=== "Software"

    **Merge a change after an independent review.** Neither the author nor a contributor can self-approve. A new `head_sha` invalidates earlier approvals.

    `software_eng` · 5 record types · 9 tools

    | Work | Tools |
    |---|---|
    | Investigate an issue | `read_record`, `create_issue`, `disclose_issue` |
    | Review and ship | `open_pull_request`, `submit_code_review`, `merge_pull_request`, `create_release` |
    | Manage on-call coverage | `schedule_oncall_shift`, `cancel_oncall_shift` |

    Merging closes the linked issues atomically. Shift reservations cannot overlap for the same resource.

=== "Procurement"

    **Approve a vendor quote within budget.** The actor needs the `procurement_approver` role. The order must respect the request’s `budget_cap_usd`.

    `supply_chain` · 5 record types · 7 tools

    | Work | Tools |
    |---|---|
    | Request and approve quotes | `read_record`, `issue_rfq`, `submit_vendor_quote`, `approve_purchase_order` |
    | Allocate inventory | `allocate_inventory_lot` |
    | Book a warehouse dock | `reserve_warehouse_dock`, `cancel_warehouse_dock` |

    Inventory allocation checks the current version and `max_units`. A dock cannot be reserved twice for overlapping times.

## Inspect the registry {#registry}

This runs without a database. The three packs register **30 tools under 28 distinct names** because each includes `read_record`. The [optional session tools](../guides/rlvr-and-overlay.md#session-retrieval) are separate. The registry is not the list of tools any one employee may use.

```python
from pgcompany.domains import build_default_registry

registry = build_default_registry()
for pack_id in registry.list_packs():
    pack = registry.get(pack_id)
    print(pack_id, len(pack.canonical_tools()), pack.entity_types)
```

## Add a domain {#extend}

Start with **one allowed action and one refusal**. For example, define who may approve an expense, then test the same request as its submitter.

1. Implement the [DomainPack protocol](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/kernel/domain_pack.py). Declare `pack_id`, `pack_version`, `entity_types` and `edge_kinds`. Keep industry fields in typed metadata.
2. List business actions in `canonical_tools()` and define role and capability checks in `is_tool_authorized()`. The registry rejects generic database operations and duplicate names.
3. Implement `compile_tool()` using the read-only context. Return a `CompiledToolAction`: a read result, a rejection or a command for the kernel. The kernel supplies identity and time, not the model.
4. Register the pack with `registry.register(pack)` and pass that registry to the session. Test the allowed and denied paths, stale versions and unintended writes.

Adding a pack defines its tools. It does **not** automatically supply scenarios, synthesis templates or grading rules for a new industry. [Build those tests from evidence](../guides/task-authoring-and-facets.md).
