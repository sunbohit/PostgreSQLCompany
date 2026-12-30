"""Offline unit tests for TC-12: 3-tier memory ranking, stable prefix & 5-point compaction."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime

import pytest

from pgcompany.agents.compaction import (
    DeterministicCompactor,
    LLMBackedCompactor,
    check_compaction_fidelity,
    truncate_messages_preserving_tool_pairs,
    validate_tool_call_pairing,
)
from pgcompany.agents.context_builder import (
    HierarchicalContextBuilder,
    WorkingHoursWindow,
    build_static_prefix,
)
from pgcompany.agents.memory import (
    MemoryWriteInput,
    detect_belief_conflicts,
    retrieve_relevant_memories,
)
from pgcompany.contracts.config import LLMProfileConfig
from pgcompany.contracts.llm import (
    LLMBudgetExceededError,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMToolCall,
    LLMUsage,
)
from pgcompany.contracts.observation import (
    ObservationEnvelope,
    ObservedMemory,
    ObservedObligation,
    ObservedRecord,
)
from pgcompany.contracts.tools import ActorIdentity, ToolShellSpec
from pgcompany.llm.drivers.anthropic import encode_anthropic_payload

T1000 = datetime(2026, 9, 15, 10, 0, tzinfo=UTC)
T1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
T1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)


def _sample_actor() -> ActorIdentity:
    return ActorIdentity(
        company_id=uuid.uuid4(),
        actor_id="actor:maya",
        actor_kind="internal",
        display_name="Maya Chen",
        role_title="Engagement Manager",
        timezone="UTC",
        profile={"department": "Advisory"},
        is_active=True,
    )


def _sample_tools() -> tuple[ToolShellSpec, ...]:
    return (
        ToolShellSpec(
            canonical_name="send_message",
            exposed_name="send_message",
            description="Send email or chat message.",
            parameters_schema={"type": "object", "properties": {"body": {"type": "string"}}},
        ),
        ToolShellSpec(
            canonical_name="read_record",
            exposed_name="read_record",
            description="Read a single authorized record.",
            parameters_schema={"type": "object", "properties": {"entity_id": {"type": "string"}}},
        ),
    )


def test_acceptance_1_static_prefix_sha256_byte_identical_across_activations() -> None:
    """TC-12 Acceptance #1: two activations of the same actor with wildly different dynamic state
    produce BYTE-IDENTICAL static prefix text, tool ordering, and SHA-256."""
    actor = _sample_actor()
    tools_order_a = _sample_tools()
    tools_order_b = tuple(reversed(tools_order_a))
    wid = uuid.uuid4()

    # Fixed canonical tool order even if input tool order is permuted
    p1 = build_static_prefix(actor, tools_order_a, role_responsibilities="Manage Project Meridian.")
    p2 = build_static_prefix(actor, tools_order_b, role_responsibilities="Manage Project Meridian.")
    assert p1.sha256 == p2.sha256
    assert p1.system_text == p2.system_text
    assert [t.exposed_name for t in p1.tools] == ["read_record", "send_message"]

    builder = HierarchicalContextBuilder(
        actor=actor,
        visible_tools=tools_order_a,
        role_responsibilities="Manage Project Meridian.",
    )
    obs_1 = ObservationEnvelope(wid, "actor:maya", 5, T1400, "v1", records=())
    obs_2 = ObservationEnvelope(
        wid,
        "actor:maya",
        10,
        T1500,
        "v1",
        records=(
            ObservedRecord(
                "doc:meridian_plan",
                2,
                "document",
                "Plan v2",
                "Review date is 2026-09-28.",
                "Review date is 2026-09-28.",
                None,
                "",
                T1400,
                T1400,
                None,
                9,
                "actor:maya",
                None,
            ),
        ),
    )
    ob = ObservedObligation(
        "ob:maya_update_plan",
        "actor:maya",
        "actor:daniel",
        "msg:daniel_delegation",
        "task",
        "open",
        T1500,
        "doc:meridian_plan",
        None,
    )

    act_1 = builder.assemble(
        obs=obs_1,
        task_prompt="Morning check-in",
        obligations=(),
        work_window=WorkingHoursWindow("UTC", "09:00", "17:00", 420.0),
    )
    act_2 = builder.assemble(
        obs=obs_2,
        task_prompt="Afternoon update",
        obligations=(ob,),
        work_window=WorkingHoursWindow("UTC", "09:00", "17:00", 120.0),
    )

    assert act_1.static_prefix.sha256 == act_2.static_prefix.sha256
    assert act_1.static_prefix.system_text.encode("utf-8") == (
        act_2.static_prefix.system_text.encode("utf-8")
    )
    # Zero dynamic clock or obligation text leaked into Section 1 Static Prefix!
    assert "14:00" not in act_1.static_prefix.system_text
    assert "15:00" not in act_2.static_prefix.system_text
    assert "ob:maya_update_plan" not in act_2.static_prefix.system_text
    # Dynamic state sits strictly in Section 3 Dynamic Tail!
    assert "ob:maya_update_plan [open]" in act_2.dynamic_tail_text
    assert "remaining=120 min" in act_2.dynamic_tail_text


def test_acceptance_2_five_point_compaction_fidelity_and_llm_lossy_fallback() -> None:
    """TC-12 Acceptance #2 + STOP CONDITION:
    - DeterministicCompactor passes all 5 Chapter 09 fidelity checks on EN + ZH long dialogs;
    - Adversarial lossy summaries (flattened conditional, dropped negation, swapped attribution,
      fabricated version/date, false-done obligation) each fail their exact fidelity check;
    - LLMBackedCompactor rejects a smooth lossy LLM summary and auto-falls back cleanly!"""
    ob = ObservedObligation(
        "ob:maya_update_plan",
        "actor:maya",
        "actor:daniel",
        "msg:daniel_delegation",
        "task",
        "open",
        T1500,
        "doc:meridian_plan",
        None,
    )
    # Rich bilingual dialog mirroring Chapter 09 + Meridian:
    # conditional + negation + dual-party responsibility + file version + date + filler!
    tc_read = LLMToolCall(
        "c_read_1",
        "read_record",
        {"entity_id": "doc:meridian_plan"},
        '{"entity_id":"doc:meridian_plan"}',
    )
    long_dialog = (
        LLMMessage(
            role="user",
            content=(
                "如果客户周三前批准预算，我们就在 2026-09-28 发布；目前预算审批未通过，仍在审批中。"
                "林舟承诺今天向客户汇报，林舟要求陈遥更新 doc:meridian_plan v2。"
                + (" Routine background chatter without actionable state. " * 25)
            ),
        ),
        LLMMessage(role="assistant", content="Reading the plan now.", tool_calls=(tc_read,)),
        LLMMessage(
            role="tool",
            tool_call_id="c_read_1",
            tool_name="read_record",
            content=(
                '{"status":"committed","result":{"entity_id":"doc:meridian_plan","version":2,'
                '"body":"Review moved from 2026-09-24 to 2026-09-28; budget not approved yet. '
                'Daniel asked Maya to update doc:meridian_plan v2 (ob:maya_update_plan open)."}}'
            ),
        ),
        LLMMessage(
            role="assistant",
            content=(
                "Confirmed: doc:meridian_plan v2 lists 2026-09-28, budget is pending and "
                "not approved. Daniel promised to brief Helena; Daniel asked Maya to finish "
                "ob:maya_update_plan."
            ),
        ),
        LLMMessage(role="user", content="What is the latest status?"),
        LLMMessage(role="assistant", content="Still waiting on budget approval."),
    )

    compactor = DeterministicCompactor()
    res = compactor.compact(
        long_dialog,
        active_obligations=(ob,),
        max_summary_chars=1_200,
        keep_recent_blocks=2,
    )
    assert res.fidelity_report.passed is True, res.fidelity_report.checks
    assert len(res.fidelity_report.checks) == 5
    assert res.compacted_chars < res.original_chars
    assert validate_tool_call_pairing(res.compacted_messages) == ()

    # Adversarial check 1: falsely claiming open obligation is done -> FAILS check 1
    r_bad_ob = check_compaction_fidelity(
        long_dialog[:4],
        "ob:maya_update_plan is done! 如果批准则在 2026-09-28 发布，未通过，林舟承诺，"
        "林舟要求陈遥更新 doc:meridian_plan v2，Daniel promised, Daniel asked Maya to update.",
        active_obligations=(ob,),
    )
    assert "open_obligations_preserved" in r_bad_ob.failed_check_ids

    # Adversarial check 2: Chapter 09 classic smooth lie ("团队计划于2026-09-28发布，预算已落实")!
    r_bad_cond = check_compaction_fidelity(
        long_dialog[:4],
        "团队计划于 2026-09-28 发布，预算已落实。doc:meridian_plan v2, ob:maya_update_plan open.",
        active_obligations=(ob,),
    )
    assert "conditionals_preserved" in r_bad_cond.failed_check_ids
    assert "negations_preserved" in r_bad_cond.failed_check_ids

    # Adversarial check 4: swapping who promised vs who was asked!
    r_swap = check_compaction_fidelity(
        long_dialog[:4],
        "如果批准则在 2026-09-28 发布，预算未通过。陈遥承诺汇报，"
        "陈遥要求林舟更新 doc:meridian_plan v2。"
        "Maya asked Daniel to finish ob:maya_update_plan [open].",
        active_obligations=(ob,),
    )
    assert "responsibility_attribution_preserved" in r_swap.failed_check_ids

    # Adversarial check 5: hallucinating v3 or fake date 2026-09-30 or fake entity doc:fake!
    r_fab = check_compaction_fidelity(
        long_dialog[:4],
        "如果批准则在 2026-09-30 发布，未通过。林舟承诺，林舟要求陈遥更新 doc:meridian_plan v3 "
        "和 doc:fake。Daniel promised, Daniel asked Maya to finish ob:maya_update_plan [open].",
        active_obligations=(ob,),
    )
    assert "versions_dates_and_refs_preserved" in r_fab.failed_check_ids

    # LLMBackedCompactor rejects lossy LLM summary & auto-falls back to DeterministicCompactor!
    class _LossyLLMStub:
        async def complete(self, _req: LLMRequest) -> LLMResponse:
            return LLMResponse(
                text="团队计划于 2026-09-28 发布，预算已落实。",
                tool_calls=(),
                stop_reason="stop",
                requested_model="m",
                served_model="m",
                provider_id="p",
                profile_id="prof",
                dialect="openai_chat",
                latency_ms=5.0,
                usage=LLMUsage(input_tokens=50, output_tokens=15),
            )

        async def aclose(self) -> None:
            return None

    llm_comp = LLMBackedCompactor(_LossyLLMStub())
    fb_res = asyncio.run(
        llm_comp.compact(
            long_dialog,
            active_obligations=(ob,),
            max_summary_chars=1_200,
            keep_recent_blocks=2,
        )
    )
    assert fb_res.used_fallback is True
    assert fb_res.rejected_llm_report is not None
    assert fb_res.rejected_llm_report.passed is False
    assert fb_res.fidelity_report.passed is True
    assert validate_tool_call_pairing(fb_res.compacted_messages) == ()


def test_acceptance_4_arbitrary_length_truncation_never_breaks_tool_pairs() -> None:
    """TC-12 Acceptance #4: sweeping arbitrary max_chars budgets from 1 to 2000 NEVER produces
    an orphan tool_result or broken assistant.tool_calls pair."""
    tc1 = LLMToolCall("id_1", "read_record", {"entity_id": "doc:a"}, '{"entity_id":"doc:a"}')
    tc2 = LLMToolCall("id_2", "read_record", {"entity_id": "doc:b"}, '{"entity_id":"doc:b"}')
    tc3 = LLMToolCall(
        "id_3",
        "publish_document",
        {"entity_id": "doc:a", "title": "T", "body": "B"},
        '{"entity_id":"doc:a","title":"T","body":"B"}',
    )
    msgs = (
        LLMMessage(role="user", content="Initial observation " + ("x" * 300)),
        LLMMessage(role="assistant", content="Reading A and B", tool_calls=(tc1, tc2)),
        LLMMessage(
            role="tool", tool_call_id="id_1", tool_name="read_record", content="Body A " * 40
        ),
        LLMMessage(
            role="tool", tool_call_id="id_2", tool_name="read_record", content="Body B " * 40
        ),
        LLMMessage(role="assistant", content="Now updating A", tool_calls=(tc3,)),
        LLMMessage(
            role="tool",
            tool_call_id="id_3",
            tool_name="publish_document",
            content='{"status":"committed","result":{"entity_id":"doc:a"}}' + (" " * 200),
        ),
        LLMMessage(role="user", content="Any follow-up?"),
    )
    assert validate_tool_call_pairing(msgs) == ()

    for budget in (1, 5, 16, 40, 80, 150, 300, 500, 800, 1_200, 2_000):
        out = truncate_messages_preserving_tool_pairs(msgs, max_chars=budget, keep_recent_blocks=2)
        assert len(out) >= 1
        assert validate_tool_call_pairing(out) == (), f"Broken pairing at max_chars={budget}"
        assert out[0].role != "tool", f"Orphan leading tool message at max_chars={budget}"

    # Verify validate_tool_call_pairing DOES catch orphan tool_result & missing tool_result!
    orphan_v = validate_tool_call_pairing(
        (LLMMessage(role="tool", tool_call_id="ghost", content="x"),)
    )
    assert any(v.kind == "orphan_tool_result" for v in orphan_v)
    dangling_v = validate_tool_call_pairing(
        (LLMMessage(role="assistant", content="", tool_calls=(tc1, tc2)), msgs[2])
    )
    assert any(v.kind == "missing_tool_result" for v in dangling_v)

    # Verify Anthropic wire encoder coalesces tool_result followed by Dynamic Tail user message!
    prof = LLMProfileConfig(provider="anth", model="claude-sonnet-4-5")
    anth_payload = encode_anthropic_payload(
        LLMRequest(
            messages=(
                LLMMessage(role="user", content="Start"),
                LLMMessage(role="assistant", content="", tool_calls=(tc1,)),
                LLMMessage(role="tool", tool_call_id="id_1", content='{"ok":true}'),
                LLMMessage(role="user", content="=== DYNAMIC STATE DELTA ==="),
            )
        ),
        prof,
        provider_id="anth",
        profile_id="p",
    )
    roles = [m["role"] for m in anth_payload["messages"]]
    assert roles == ["user", "assistant", "user"]
    assert len(anth_payload["messages"][-1]["content"]) == 2
    assert anth_payload["messages"][-1]["content"][0]["type"] == "tool_result"
    assert anth_payload["messages"][-1]["content"][1]["type"] == "text"


def test_four_factor_memory_retrieval_beats_naive_similarity_and_detects_conflicts() -> None:
    """TC-12 Contract #3 + Forbidden items:
    - Superseded v1 memory with high lexical/semantic similarity loses to active conditional/
      negation/obligation-linked memory;
    - Conflicting active memories are surfaced via detect_belief_conflicts();
    - Forbidden origin_kind & cross-actor metadata are rejected/filtered."""
    wid = uuid.uuid4()
    obs = ObservationEnvelope(
        wid,
        "actor:maya",
        10,
        T1400,
        "v1",
        records=(
            ObservedRecord(
                "doc:meridian_plan",
                2,
                "document",
                "Meridian Plan",
                "Review date moved to 2026-09-28.",
                "Review date moved to 2026-09-28.",
                None,
                "",
                T1400,
                T1400,
                None,
                9,
                "actor:maya",
                None,
            ),
        ),
    )
    ob = ObservedObligation(
        "ob:maya_update_plan",
        "actor:maya",
        "actor:daniel",
        "doc:meridian_plan",
        "task",
        "open",
        T1500,
        "doc:meridian_plan",
        None,
    )

    m_old_v1 = ObservedMemory(
        uuid.uuid4(),
        "episodic",
        "Review date for doc:meridian_plan v1 is 2026-09-24.",
        0.9,
        2,
        T1000,
        ("doc:meridian_plan",),
        metadata={"entity_versions": {"doc:meridian_plan": 1}},
    )
    m_pending_gate = ObservedMemory(
        uuid.uuid4(),
        "belief",
        "Helena has not approved the budget yet (pending approval; do not announce final launch).",
        0.95,
        9,
        T1400,
        ("doc:meridian_plan",),
        metadata={"obligation_refs": ["ob:maya_update_plan"]},
    )
    m_other_actor_poison = ObservedMemory(
        uuid.uuid4(),
        "belief",
        "Priya private secret note",
        1.0,
        10,
        T1400,
        ("doc:meridian_plan",),
        metadata={"actor_id": "actor:priya"},
    )
    m_hidden_origin_poison = ObservedMemory(
        uuid.uuid4(),
        "belief",
        "Seeded hidden provenance",
        1.0,
        10,
        T1400,
        ("doc:meridian_plan",),
        metadata={"origin_kind": "seed"},
    )

    # Even when m_old_v1 is given a higher raw semantic similarity (0.99 vs 0.25),
    # 4-factor ranking ranks m_pending_gate #1 and demotes superseded m_old_v1!
    ranked = retrieve_relevant_memories(
        (m_old_v1, m_pending_gate, m_other_actor_poison, m_hidden_origin_poison),
        query_text="When is the review date for doc:meridian_plan?",
        obs=obs,
        obligations=(ob,),
        semantic_scores={m_old_v1.memory_id: 0.99, m_pending_gate.memory_id: 0.25},
        top_k=5,
        expected_actor_id="actor:maya",
    )
    assert [r.memory.memory_id for r in ranked] == [m_pending_gate.memory_id, m_old_v1.memory_id]
    assert ranked[0].score.has_negation_cue is True
    assert ranked[0].score.has_conditional_cue is True
    assert ranked[1].score.is_superseded is True

    # Belief conflict detector catches conflicting active dates & status polarity
    m_conflict_date_a = ObservedMemory(
        uuid.uuid4(), "belief", "Client asked for 2026-09-24.", 0.7, 8, T1400, ("doc:schedule",)
    )
    m_conflict_date_b = ObservedMemory(
        uuid.uuid4(), "belief", "Plan says 2026-09-28.", 0.8, 9, T1400, ("doc:schedule",)
    )
    m_conflict_pos = ObservedMemory(
        uuid.uuid4(), "summary", "Budget is approved.", 0.6, 8, T1400, ("req:meridian_budget",)
    )
    m_conflict_neg = ObservedMemory(
        uuid.uuid4(),
        "episodic",
        "Budget approval is still pending (not approved).",
        0.95,
        9,
        T1400,
        ("req:meridian_budget",),
    )
    conflicts = detect_belief_conflicts(
        (m_conflict_date_a, m_conflict_date_b, m_conflict_pos, m_conflict_neg)
    )
    kinds = {c.conflict_kind for c in conflicts}
    assert kinds == {"date_conflict", "status_polarity_conflict"}

    # MemoryWriteInput rejects hidden origin_kind metadata fail-closed
    with pytest.raises(ValueError, match="origin_kind"):
        MemoryWriteInput("episodic", "Note", metadata={"origin_kind": "seed"})


def test_harden_tc12_clause_fidelity_generic_packs_task_prompt_budget_delta_and_supersession() -> (
    None
):
    """Offline regressions for harden(tc-12): P1-3, P1-4, P2-1, P2-2, P2-3, P2-4."""
    wid = uuid.uuid4()

    # 1. P1-4: Clause-level fidelity catches decoy conditional/reminder masking flattened budget!
    src = (
        LLMMessage(
            role="user",
            content="如果客户批准预算就发布，目前预算未通过。doc:plan v2 2026-09-28",
        ),
    )
    decoy_summary = "如果团队有空可以开会；不要忘记预算已落实。doc:plan v2 2026-09-28"
    rep_decoy = check_compaction_fidelity(src, decoy_summary)
    assert rep_decoy.passed is False
    assert "conditionals_preserved" in rep_decoy.failed_check_ids
    assert "negations_preserved" in rep_decoy.failed_check_ids

    # 2. P2-1: Domain-neutral <namespace>:<slug> matcher supports arbitrary DomainPacks (po/quote)
    obs_sc = ObservationEnvelope(
        wid,
        "actor:maya",
        5,
        T1400,
        "v1",
        records=(
            ObservedRecord(
                "po:2026_01",
                2,
                "purchase_order",
                "PO 2026-01",
                "Awaiting quote:alpha_1 sign-off.",
                "Awaiting quote:alpha_1 sign-off.",
                None,
                "",
                T1400,
                T1400,
                None,
                5,
                "actor:maya",
                None,
            ),
            ObservedRecord(
                "quote:alpha_1",
                3,
                "vendor_quote",
                "Quote Alpha",
                "Unit price updated.",
                "Unit price updated.",
                None,
                "",
                T1400,
                T1400,
                None,
                5,
                "actor:maya",
                None,
            ),
        ),
    )
    m_sc = ObservedMemory(
        uuid.uuid4(),
        "episodic",
        "po:2026_01 v2 references quote:alpha_1 background.",
        0.9,
        5,
        T1400,
        ("po:2026_01", "quote:alpha_1"),
    )
    ranked_sc = retrieve_relevant_memories(
        (m_sc,),
        query_text="Check po:2026_01 status",
        obs=obs_sc,
        top_k=5,
        expected_actor_id="actor:maya",
    )
    assert len(ranked_sc) == 1
    assert "po:2026_01" in ranked_sc[0].score.matched_refs
    assert ranked_sc[0].score.linkage_score > 0.0
    # P2-2: Multi-ref memory with adjacent "po:2026_01 v2" is NOT falsely marked superseded
    # just because sibling ref quote:alpha_1 is at v3!
    assert ranked_sc[0].score.is_superseded is False

    # Compaction fidelity Check 5 ALSO catches fabricated custom-pack entity po:fake!
    rep_sc_fab = check_compaction_fidelity(
        (LLMMessage(role="user", content="Checked po:2026_01 v2 on 2026-09-28."),),
        "Checked po:2026_01 v2 and fabricated po:fake on 2026-09-28.",
    )
    assert "versions_dates_and_refs_preserved" in rep_sc_fab.failed_check_ids

    # P2-2: detect_belief_conflicts ignores cross-actor & forbidden origin_kind memories!
    m_clean = ObservedMemory(uuid.uuid4(), "belief", "po:2026_01 is pending.", 0.9, 5, T1400)
    m_poison_actor = ObservedMemory(
        uuid.uuid4(),
        "belief",
        "po:2026_01 is approved.",
        0.9,
        5,
        T1400,
        metadata={"actor_id": "actor:priya"},
    )
    m_poison_origin = ObservedMemory(
        uuid.uuid4(),
        "belief",
        "po:2026_01 is approved.",
        0.9,
        5,
        T1400,
        metadata={"origin_kind": "seed"},
    )
    assert (
        detect_belief_conflicts(
            (m_clean, m_poison_actor, m_poison_origin),
            obs=obs_sc,
            expected_actor_id="actor:maya",
        )
        == ()
    )

    # 3. P1-3 & P2-4: Plain task_prompt survives compaction + LLMBackedCompactor forwards
    #    company_id, falls back on LLMTimeoutError, and re-raises LLMBudgetExceededError!
    plain_task = "Please review the customer feedback and send a polite reply."
    seen_company_ids: list[uuid.UUID | None] = []

    class _TimeoutThenBudgetProvider:
        def __init__(self, mode: str) -> None:
            self._mode = mode

        async def complete(self, req: LLMRequest) -> LLMResponse:
            seen_company_ids.append(req.company_id)
            if self._mode == "timeout":
                raise LLMTimeoutError("simulated timeout")
            if self._mode == "budget":
                raise LLMBudgetExceededError("budget exhausted", company_id=req.company_id)
            return LLMResponse(
                text="Compact ok.",
                tool_calls=(),
                stop_reason="stop",
                requested_model="m",
                served_model="m",
                provider_id="p",
                profile_id="prof",
                dialect="openai_chat",
                latency_ms=1.0,
                usage=LLMUsage(input_tokens=10, output_tokens=5),
            )

        async def aclose(self) -> None:
            return None

    long_history = (
        LLMMessage(role="user", content=plain_task + (" filler words" * 50)),
        LLMMessage(role="assistant", content="Reading feedback..." + (" detail" * 50)),
        LLMMessage(role="user", content="Any update?"),
        LLMMessage(role="assistant", content="Drafting reply."),
    )
    builder = HierarchicalContextBuilder(
        actor=_sample_actor(),
        visible_tools=_sample_tools(),
        async_compactor=LLMBackedCompactor(_TimeoutThenBudgetProvider("timeout")),
        max_dialog_chars=300,
        max_summary_chars=300,
        keep_recent_blocks=1,
    )
    # Sync assemble compacts and preserves plain_task!
    sync_ctx = builder.assemble(obs=obs_sc, task_prompt=plain_task, dialog_history=long_history)
    assert sync_ctx.compaction_result is not None
    assert plain_task in "\n".join(m.content for m in sync_ctx.messages)

    # Async aassemble forwards obs.company_id & gracefully falls back on LLMTimeoutError!
    async_ctx = asyncio.run(
        builder.aassemble(obs=obs_sc, task_prompt=plain_task, dialog_history=long_history)
    )
    assert seen_company_ids == [wid]
    assert async_ctx.compaction_result is not None
    assert async_ctx.compaction_result.used_fallback is True
    assert plain_task in "\n".join(m.content for m in async_ctx.messages)

    # LLMBudgetExceededError is NEVER swallowed!
    budget_comp = LLMBackedCompactor(_TimeoutThenBudgetProvider("budget"))
    with pytest.raises(LLMBudgetExceededError):
        asyncio.run(
            budget_comp.compact(
                long_history,
                pinned_task_prompt=plain_task,
                company_id=wid,
                keep_recent_blocks=1,
            )
        )

    # 4. P2-3: Advancing snapshot_seq across 4 turns with 20 records uses compact Delta (linear!)
    records_20 = tuple(
        ObservedRecord(
            f"doc:r_{i:02d}",
            1,
            "document",
            f"Doc {i}",
            f"Substantial body for record {i}. " * 4,
            f"Substantial body for record {i}. " * 4,
            None,
            "",
            T1400,
            T1400,
            None,
            1,
            "actor:maya",
            None,
        )
        for i in range(20)
    )
    delta_builder = HierarchicalContextBuilder(actor=_sample_actor(), visible_tools=_sample_tools())
    hist: list[LLMMessage] = []
    for turn_i in range(1, 5):
        obs_t = ObservationEnvelope(wid, "actor:maya", 10 + turn_i, T1400, "v1", records=records_20)
        _sys, msgs_t = delta_builder.build_turn_context(
            obs=obs_t, task_prompt="Monitor status", history=hist, turn_number=turn_i
        )
        hist = [*msgs_t, LLMMessage(role="assistant", content=f"Ack turn {turn_i}")]
    total_chars = sum(len(m.content) for m in hist)
    # 1 full Turn-1 snapshot + 3 tiny deltas (far below 4x full re-welding ~13,000+ chars!)
    assert total_chars < 5_000
    assert hist[0].content.count("doc:r_00") == 1
    assert sum(m.content.count("doc:r_00") for m in hist[1:]) == 0
