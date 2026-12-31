---
title: Domain Packs & Extensibility
description: Explore the 3 built-in Domain Packs (30 semantic business tools) and learn how to add a new industry vertical with zero kernel edits.
---

# Domain Packs & Extensibility

Simulated employees never receive raw SQL or generic `upsert_row` CRUD tools. Instead, every vertical injects **typed, business-semantic tools** and **domain invariants** through a declarative `DomainPack` plugin.

Adding both **`software_eng`** and **`supply_chain`** on top of `knowledge_collab` required **0 lines modified** in `contracts/`, `kernel/`, `simulation/`, `agents/`, or `evaluation/`.

---

## 1. Three built-in domain packs

The packs define **18 entity types** and register **30 business tools** (14 + 9 + 7). `read_record` appears in all three, so there are 28 distinct names. The [optional session tools](../guides/rlvr-and-overlay.md#session-retrieval) are counted separately.

| Domain Pack | Entity Types | Business Semantic Tools | Enforced Domain Invariants |
|---|---|---|---|
| **`knowledge_collab`** | `message`, `document`, `doc_comment`, `meeting`, `meeting_minutes`, `transcript`, `approval_request`, `venue_receipt` **(8)** | `read_record`, `send_message`, `publish_document`, `update_document_acl`, `rename_document`, `comment_on_document`, `delete_document_comment`, `schedule_meeting`, `cancel_meeting`, `complete_meeting`, `publish_meeting_transcript`, `record_venue_action`, `approve_request`, `manage_group_membership` **(14)** | Immutable messages with multi-hop forward provenance & frozen mail-group ACLs; non-spoofable document action ledger (ACL/rename != body edit); non-granting `@mentions` on comments; 3-stage meetings (`[start, end)` GiST exclusion, audited cancel, post-meeting `transcript` gated to `available_at >= end_at`); participant-only non-digital `venue_receipt` (`is_written_publication=False`); anti-self-approval |
| **`software_eng`** | `issue`, `pull_request`, `code_review`, `release`, `oncall_shift` **(5)** | `read_record`, `create_issue`, `disclose_issue`, `open_pull_request`, `submit_code_review`, `merge_pull_request`, `create_release`, `schedule_oncall_shift`, `cancel_oncall_shift` **(9)** | Anti-self-approval across PR authors & contributors; new `head_sha` invalidates prior approvals; atomic merge closes linked issues; deploy-window & on-call `tstzrange` exclusion; isolated `space:secops` external reports |
| **`supply_chain`** | `rfq`, `vendor_quote`, `purchase_order`, `inventory_lot`, `shipment_slot` **(5)** | `read_record`, `issue_rfq`, `submit_vendor_quote`, `approve_purchase_order`, `allocate_inventory_lot`, `reserve_warehouse_dock`, `cancel_warehouse_dock` **(7)** | `procurement_approver` role gating & hard RFQ `budget_cap_usd` ceiling on PO approval + obligation closure; optimistic-locked `inventory_lot` allocation guarded by `max_units`; warehouse dock `[start, end)` `tstzrange` GiST exclusion; isolated vendor quote threads |

---

## 2. How Deterministic `tool_compile` Protects Integrity

When an agent outputs a tool call, `pgcompany.kernel.tool_compile.execute_tool()` never trusts agent-supplied identity or time fields:

1. **Anti-Spoofing Sanitization**: Strips any spoofable system arguments (`actor_id`, `sender`, `approver_id`, `occurred_at`, `commit_seq`, `origin_kind`, `worker_epoch`) and injects kernel-trusted principal identity and virtual-clock timestamps.
2. **Strict Schema Validation**: Every tool payload validates through `extra="forbid"` Pydantic v2 models before compiling a `KernelCommand`.
3. **Pre-Write Authorization & Domain Rules**: Verifies principal visibility, role permissions, anti-self-approval, budget ceilings, and cross-type overwrite protection on the exact `(snapshot_seq, as_of)` slice (or `base ⊕ branch_delta` when running on an `UNLOGGED` Overlay).
4. **Neutral Fail-Closed Rejection**: Unauthorized reads or writes return a neutral `Resource unavailable` / structured domain rejection to the actor — leaking zero private titles or values — while logging detailed root causes for operators.

---

## 3. Authoring a Custom `DomainPack`

You can model **Healthcare**, **Financial Audit**, **Legal Discovery**, or **Manufacturing** without touching a single line of kernel code:

```python
from pgcompany.domains import build_default_registry
from pgcompany.kernel.domain_pack import DomainPackRegistry

# Inspect all registered built-in packs and their semantic tools
registry: DomainPackRegistry = build_default_registry()
for pack_id in registry.list_packs():
    pack = registry.get(pack_id)
    tool_names = [spec.canonical_name for spec in pack.canonical_tools()]
    print(f"{pack_id}: {len(tool_names)} tools -> {', '.join(tool_names)}")
```

### Checklist for Adding Your Own Industry Pack

1. **Create a self-contained subpackage** under `src/pgcompany/domains/<your_pack>/` (rule `R5-DOMAINS-ISOLATED` ensures it depends only on `pgcompany.contracts.*` and `pgcompany.kernel.*`).
2. **Define typed entity metadata models** using Pydantic v2 (`ConfigDict(extra="forbid", frozen=True)`) so every `entity_versions.metadata_json` round-trips cleanly.
3. **Declare canonical business-semantic tools** (never raw CRUD names like `create_entity`, `update_row`, or `sql_exec` — enforced automatically by `is_forbidden_crud_tool_name()`).
4. **Implement deterministic `compile_tool()` handlers** returning `KernelCommand` (combining `EntityWrite`, `EdgeWrite`, `ObligationWrite`, `ReservationSpec`, and `EventSpec`).
5. **Register the pack** in `DomainPackRegistry` — `observe()`, `PgHybridRetriever`, `fork_company()`, `OverlayStoreAdapter`, `LocalEnvSession`, and `SQLTaskVerifier` work out of the box with **0 kernel changes**!
