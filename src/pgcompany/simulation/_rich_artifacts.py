"""Structured domain-native rich artifact templates for Business Shock #5 (TC-30).

Produces authentic, zero-placeholder enterprise records across all 3 DomainPacks:
1. ``policy_manual_long``: 5,500–8,500 char 6-section governance manual with two appendices
   (naturally satisfies ``TC-24`` ``R1`` ``> 4,000`` char long-document pagination supply);
2. ``sku_tax_quote``: multi-line SKU / unit-price / tax-rate / freight / lead-time quotation;
3. ``pr_unified_diff_testlog``: pull request with unified diff hunks + failing/fixed pytest log.
"""

from __future__ import annotations

import hashlib
from typing import Any

from pgcompany.contracts.shocks import RichArtifactShockSpec


def _render_policy_manual_long(spec: RichArtifactShockSpec) -> tuple[str, dict[str, Any]]:
    p = spec.extra_params
    quarter = str(p.get("effective_quarter") or "FY26-Q4")
    prelim_cap = str(p.get("prelim_cap_usd") or "$42,000")
    binding_cap = str(p.get("binding_cap_usd") or "$68,500")
    approver = str(p.get("approver_id") or spec.author_actor_id)
    exception_clause = str(
        p.get("exception_clause")
        or (
            f"All expedited operational commitments under {spec.topic} exceeding {prelim_cap} "
            f"require documented dual sign-off up to the binding ceiling of {binding_cap}."
        )
    )

    sec1 = (
        f"# {spec.title}\n\n"
        f"## Section 1: Purpose, Effective Cycle & Preliminary Workshop Baseline ({quarter})\n"
        f"This corporate policy manual establishes binding operational standards for {spec.topic} "
        f"across participating teams during {quarter}. During early quarterly scoping workshops, "
        f"planning leads circulated a preliminary working estimate of {prelim_cap} prior to "
        f"final treasury and compliance review. Practitioners MUST verify the final approved "
        f"addenda in Appendix A and Appendix B at the end of this manual before ratifying "
        f"commitments, issuing purchase orders, or answering stakeholder audit inquiries.\n\n"
        f"Policy ownership resides with {approver}. Every revision preserves an immutable "
        f"bitemporal audit trail so historical determinations remain reproducible against the "
        f"exact version effective at the moment a decision was recorded.\n\n"
    )

    regions = ("North America", "EMEA Central", "APAC North", "Latin America")
    sec2_rows = "\n".join(
        f"- **{reg}**: monthly ledger reconciliation, dual-custody sign-off queue "
        f"REG-{quarter}-{idx + 1:02d}, variance review SLA {6 + idx * 2} business hours, "
        f"archival retention {36 + idx * 6} months, quarterly external audit readiness check."
        for idx, reg in enumerate(regions)
    )
    sec2 = (
        f"## Section 2: Organizational Scope & Access Governance\n"
        f"All active internal employees, workstream coordinators, and designated approvers "
        f"participating in {spec.topic} are bound by these controls. Restricted executive "
        f"containers require explicit group membership; departing employees lose all active "
        f"access tokens atomically upon offboarding, and open obligations must be reassigned "
        f"to an active successor without breaking reporting-tree acyclicity.\n"
        f"{sec2_rows}\n"
        f"External partners receive only explicitly shared deliverables and never inherit "
        f"internal corporate space tokens under any circumstances.\n\n"
    )

    sec3_items = "\n".join(
        f"3.{step}. **Control Gate {step}**: validate upstream source document version and "
        f"author provenance, confirm budget or capacity availability before committing, "
        f"record structured audit commentary referencing exact record identifiers, and ensure "
        f"colleague obligations owned by other specialists are never closed prematurely."
        for step in range(1, 7)
    )
    sec3 = (
        f"## Section 3: Standard Operating Workflow & Segregation of Duties\n"
        f"Operational workflows enforce strict separation between request authoring, technical "
        f"verification, and final financial or release approval. Self-approval of pull requests, "
        f"vendor awards, or budget sign-offs is prohibited at the kernel layer.\n"
        f"{sec3_items}\n"
        f"Every exception or mid-quarter policy change must be published as a new numbered "
        f"version rather than communicated solely through unrecorded verbal channels.\n\n"
    )

    sec4_table = "\n".join(
        f"| Band-{tier} | Max Turnaround: {tier * 4}h | Review Board: Governance-Tier-{tier} | "
        f"Sampling Rate: {tier * 15}% | Escalation Desk: ESC-{quarter}-B{tier} | "
        f"Record Class: Audited-L{tier} |"
        for tier in range(1, 7)
    )
    sec4 = (
        f"## Section 4: Escalation Matrix & Continuity Procedures\n"
        f"When external vendors revise terms mid-cycle, key approvers transition roles, or "
        f"quarterly quotas tighten unexpectedly, teams apply the escalation bands below:\n"
        f"| Band | Turnaround | Review Board | Sampling | Escalation Desk | Record Class |\n"
        f"{sec4_table}\n"
        f"Transition playbooks mandate immediate handover briefings so ongoing customer and "
        f"vendor obligations continue uninterrupted through leadership transitions.\n\n"
    )

    app_a = (
        f"## Appendix A: Compliance Threshold Matrix ({quarter})\n"
        f"| Control Area | Preliminary Estimate | Binding Approved Limit | Custodian |\n"
        f"| Primary Program Ceiling | {prelim_cap} | {binding_cap} | {approver} |\n"
        f"| Variance Notification Trigger | 5.0% | 3.5% | Finance Compliance |\n"
        f"| Dual-Review Mandatory Threshold | $15,000 | $10,000 | Operations Audit |\n"
        f"| Archive Retention Floor | 24 months | 36 months | Corporate Records |\n\n"
    )

    app_b = (
        f"## Appendix B: Binding Final Addendum & Executive Sign-Off ({quarter})\n"
        f"BINDING AUTHORITATIVE DETERMINATION for {spec.entity_id}: {exception_clause} "
        f"The final approved ceiling is {binding_cap} (superseding the preliminary Section 1 "
        f"estimate of {prelim_cap}). Ratified by {approver} for immediate operational effect "
        f"across all {spec.topic} reviews, approvals, and downstream reconciliations.\n"
    )

    body = sec1 + sec2 + sec3 + sec4 + app_a + app_b
    meta: dict[str, Any] = {
        "template_kind": "policy_manual_long",
        "effective_quarter": quarter,
        "prelim_cap_usd": prelim_cap,
        "binding_cap_usd": binding_cap,
        "custodian_actor_id": approver,
        "sections": 6,
        "visibility": spec.visibility,
        "char_length": len(body),
    }
    return body, meta


def _render_sku_tax_quote(spec: RichArtifactShockSpec) -> tuple[str, dict[str, Any]]:
    p = spec.extra_params
    rfq_id = str(p.get("rfq_id") or "rfq:core_01")
    vendor_id = str(p.get("vendor_actor_id") or spec.author_actor_id)
    tax_rate = float(p.get("tax_rate", 0.0825))
    freight_usd = float(p.get("freight_usd", 1_450.0))
    lead_days = int(p.get("lead_time_days", 9))

    default_items: list[dict[str, Any]] = [
        {"sku": "SKU-ACT-401", "desc": "Precision Linear Actuator Rev-C", "qty": 40, "unit": 420.0},
        {"sku": "SKU-SEN-218", "desc": "Optical Torque Sensor Module", "qty": 60, "unit": 185.0},
        {
            "sku": "SKU-HAR-092",
            "desc": "Shielded Industrial Wiring Harness",
            "qty": 50,
            "unit": 94.0,
        },
    ]
    raw_items = p.get("line_items")
    items: list[dict[str, Any]] = (
        [dict(x) for x in raw_items if isinstance(x, dict)]
        if isinstance(raw_items, list) and raw_items
        else default_items
    )

    subtotal = 0.0
    table_lines: list[str] = [
        "| SKU | Description | Qty | Unit Price (USD) | Tax Rate | Line Total (USD) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for it in items:
        sku = str(it.get("sku", "SKU-000"))
        desc = str(it.get("desc", "Industrial Component"))
        qty = int(it.get("qty", 1))
        unit = float(it.get("unit", 100.0))
        line_sub = qty * unit
        line_tot = round(line_sub * (1.0 + tax_rate), 2)
        subtotal += line_sub
        table_lines.append(
            f"| {sku} | {desc} | {qty} | ${unit:,.2f} | {tax_rate * 100:.2f}% | ${line_tot:,.2f} |"
        )
    tax_total = round(subtotal * tax_rate, 2)
    grand_total = round(subtotal + tax_total + freight_usd, 2)

    body = (
        f"# {spec.title}\n\n"
        f"**RFQ Reference**: `{rfq_id}` | **Vendor**: `{vendor_id}` | "
        f"**Topic**: {spec.topic}\n"
        f"**Incoterms**: DDP Destination Warehouse | **Lead Time**: {lead_days} business days | "
        f"**Payment Terms**: Net-30\n\n" + "\n".join(table_lines) + "\n\n"
        f"- **Merchandise Subtotal**: ${subtotal:,.2f}\n"
        f"- **Applicable Tax ({tax_rate * 100:.2f}%)**: ${tax_total:,.2f}\n"
        f"- **Expedited Insured Freight**: ${freight_usd:,.2f}\n"
        f"- **Binding Grand Total**: ${grand_total:,.2f}\n\n"
        f"All line items include factory calibration certificates, serialized lot traceability, "
        f"and a 12-month defect replacement warranty. Any partial shipment variance exceeding 2% "
        f"requires written buyer approval prior to dock scheduling."
    )
    meta: dict[str, Any] = {
        "template_kind": "sku_tax_quote",
        "rfq_id": rfq_id,
        "vendor_actor_id": vendor_id,
        "subtotal_usd": round(subtotal, 2),
        "tax_rate": tax_rate,
        "tax_total_usd": tax_total,
        "freight_usd": freight_usd,
        "quoted_amount_usd": grand_total,
        "lead_time_days": lead_days,
        "line_item_count": len(items),
        "status": "submitted",
    }
    return body, meta


def _render_pr_unified_diff_testlog(spec: RichArtifactShockSpec) -> tuple[str, dict[str, Any]]:
    p = spec.extra_params
    module_path = str(p.get("module_path") or "src/billing/rate_limiter.py")
    test_path = str(p.get("test_path") or "tests/test_rate_limiter.py")
    branch_name = str(p.get("source_branch") or f"fix/{spec.shock_id}")
    head_sha = str(
        p.get("head_sha")
        or hashlib.sha256(f"{spec.entity_id}:{spec.shock_id}".encode()).hexdigest()[:12]
    )

    body = (
        f"# {spec.title}\n\n"
        f"**Topic**: {spec.topic} | **Branch**: `{branch_name}` -> `main` | "
        f"**Head SHA**: `{head_sha}`\n\n"
        f"## Root Cause & Fix Summary\n"
        f"Concurrent burst requests hitting token-bucket refill boundaries observed negative "
        f"remaining allowance because `retry_after_seconds=0` bypassed cooldown jitter. This patch "
        f"clamps refill tokens atomically and enforces a minimum 50 ms backoff floor.\n\n"
        f"## Unified Diff\n"
        f"```diff\n"
        f"diff --git a/{module_path} b/{module_path}\n"
        f"--- a/{module_path}\n"
        f"+++ b/{module_path}\n"
        f"@@ -41,8 +41,12 @@ class TokenBucketGuard:\n"
        f"     def compute_wait_seconds(self, retry_after: float | None) -> float:\n"
        f"-        if retry_after is not None:\n"
        f"-            return retry_after\n"
        f"-        return self.base_backoff\n"
        f"+        if retry_after is not None and retry_after > 0.0:\n"
        f"+            return min(self.max_wait_seconds, retry_after)\n"
        f"+        floor = max(0.05, self.base_backoff)\n"
        f"+        return min(self.max_wait_seconds, floor)\n"
        f"```\n\n"
        f"## Failing Pre-Fix Test Log\n"
        f"```text\n"
        f"FAILED {test_path}::test_zero_retry_after_triggers_retry\n"
        f"E   AssertionError: expected >= 1 retry when Retry-After=0, observed attempts=1\n"
        f"    {module_path}:43: returned 0.0 -> caller treated cooldown as disabled\n"
        f"```\n\n"
        f"## Post-Fix Verification\n"
        f"`pytest {test_path} -v` -> **14 passed in 0.42s** (0 warnings, 0 regressions). "
        f"Ready for non-author technical review and merge into `main`."
    )
    meta: dict[str, Any] = {
        "template_kind": "pr_unified_diff_testlog",
        "status": "open",
        "source_branch": branch_name,
        "target_branch": "main",
        "head_sha": head_sha,
        "author_id": spec.author_actor_id,
        "contributors": [spec.author_actor_id],
        "required_approvals": 1,
        "approvals": [],
        "changes_requested_by": [],
        "module_path": module_path,
    }
    return body, meta


def render_rich_artifact_body(spec: RichArtifactShockSpec) -> tuple[str, dict[str, Any]]:
    """Render structured domain-native body text and metadata for ``RichArtifactShockSpec``."""
    if spec.template_kind == "policy_manual_long":
        return _render_policy_manual_long(spec)
    if spec.template_kind == "sku_tax_quote":
        return _render_sku_tax_quote(spec)
    if spec.template_kind == "pr_unified_diff_testlog":
        return _render_pr_unified_diff_testlog(spec)
    raise ValueError(f"Unsupported rich artifact template_kind={spec.template_kind!r}")


__all__ = ["render_rich_artifact_body"]
