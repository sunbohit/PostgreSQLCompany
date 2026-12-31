"""Offline unit tests for TC-22: prompts, strict slot rewrite, joint-TV, UserSimulator & facets."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from pgcompany.contracts.evidence import (
    EvidenceBundle,
    EvidenceEdge,
    EvidenceExcerpt,
    EvidenceRecord,
    ReadCoverage,
)
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.llm import LLMRequest, LLMResponse, LLMUsage
from pgcompany.contracts.observation import ObservedRecord
from pgcompany.contracts.retrieval import CharSpan
from pgcompany.contracts.verification import TaskAnchor, TaskContract, TaskProposition
from pgcompany.evaluation.authoring_session import AskerInfoGapCard, BoundedUserSimulator
from pgcompany.evaluation.distribution import (
    DistributionTargetSpec,
    compute_total_variation_distance,
    evaluate_delivered_distribution,
    select_for_target_distribution,
)
from pgcompany.evaluation.quality_facets import (
    append_facet_revision,
    assemble_quality_facets,
    audit_realism_deterministic,
    build_realism_blind_input,
    compute_grounding_depth,
    run_blind_no_tool_probe,
    run_blind_no_tool_probe_async,
    run_realism_blind_audit_async,
)
from pgcompany.evaluation.slot_rewrite import (
    ApprovedSlotMapping,
    SlotFidelityViolationError,
    SlotSpan,
    apply_strict_slot_rewrite,
    select_and_apply_slot_rewrite_async,
)
from pgcompany.evaluation.suite_worker import SuiteCaseSpec
from pgcompany.prompts import load_prompt_template, render_prompt


class _StubLLMProvider:
    """Offline mock LLMProvider capturing every LLMRequest for blindness assertions."""

    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text
        self.captured_requests: list[LLMRequest] = []

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.captured_requests.append(request)
        return LLMResponse(
            text=self.reply_text,
            tool_calls=(),
            stop_reason="end_turn",
            requested_model="stub-model",
            served_model="stub-model-v1",
            provider_id="stub",
            profile_id=request.profile_id or "stub",
            dialect="openai_chat",
            latency_ms=1.0,
            usage=LLMUsage(input_tokens=10, output_tokens=5),
        )

    async def aclose(self) -> None:
        return None


def test_tc22_evaluation_prompts_cached_and_override_changes_input_sha256(tmp_path: Path) -> None:
    names = (
        "evaluation/goal_driven_prompt_author",
        "evaluation/slot_rewrite_selector",
        "evaluation/user_simulator_turn",
        "evaluation/shortcut_blind_probe",
        "evaluation/realism_blind_audit",
    )
    shas = {n: load_prompt_template(n).template_sha256 for n in names}
    assert all(len(v) == 64 for v in shas.values())

    # Override one prompt file -> template_sha256 & SuiteCaseSpec.compute_input_sha256() MUST flip!
    ev_dir = tmp_path / "evaluation"
    ev_dir.mkdir(parents=True)
    (ev_dir / "shortcut_blind_probe.md").write_text(
        "Custom probe v2:\n{{task_prompt}}\n", encoding="utf-8"
    )
    override_tpl = load_prompt_template("evaluation/shortcut_blind_probe", override_dir=tmp_path)
    assert override_tpl.template_sha256 != shas["evaluation/shortcut_blind_probe"]
    rendered = render_prompt(
        "evaluation/shortcut_blind_probe", {"task_prompt": "Test?"}, override_dir=tmp_path
    )
    assert "Custom probe v2:" in rendered.text

    cid = uuid.uuid4()
    s1 = SuiteCaseSpec(0, cid, "goal_driven", {"topic": "Q4"}, shas)
    s2 = SuiteCaseSpec(
        0,
        cid,
        "goal_driven",
        {"topic": "Q4"},
        {**shas, "evaluation/shortcut_blind_probe": override_tpl.template_sha256},
    )
    assert s1.compute_input_sha256() != s2.compute_input_sha256()


def test_acceptance_1_strict_slot_rewrite_byte_fidelity_negation_date_and_empty_mappings() -> None:
    """Acceptance #1: deleting '不', changing a date, or editing under empty mappings MUST fail."""
    src = "在 2026-10-05 前绝对不能向外部披露 Project Alpha 的全部预算。"
    idx_proj = src.index("Project Alpha")
    slot = SlotSpan("s_proj", idx_proj, idx_proj + len("Project Alpha"), "Project Alpha")
    mapping = ApprovedSlotMapping(0, "s_proj", "Project Alpha", "Project Meridian")

    # 1. Valid deterministic index replacement preserves every non-slot UTF-8 byte identically
    ok = apply_strict_slot_rewrite(
        src,
        fidelity_policy="slot_constrained",
        slots=(slot,),
        approved_mappings=(mapping,),
        selected_mapping_indices=(0,),
    )
    assert ok.rewritten_text == "在 2026-10-05 前绝对不能向外部披露 Project Meridian 的全部预算。"
    assert len(ok.applied_mappings) == 1

    # 2. Deleting a single negation char "不" MUST fail byte-level assertion!
    deleted_neg = "在 2026-10-05 前绝对能向外部披露 Project Meridian 的全部预算。"
    with pytest.raises(SlotFidelityViolationError, match="non-slot fidelity"):
        apply_strict_slot_rewrite(
            src,
            fidelity_policy="slot_constrained",
            slots=(slot,),
            approved_mappings=(mapping,),
            proposed_text=deleted_neg,
        )

    # 3. Altering a date ("2026-10-05" -> "2026-10-06") MUST fail byte-level assertion!
    changed_date = "在 2026-10-06 前绝对不能向外部披露 Project Meridian 的全部预算。"
    with pytest.raises(SlotFidelityViolationError, match="non-slot fidelity"):
        apply_strict_slot_rewrite(
            src,
            fidelity_policy="slot_constrained",
            slots=(slot,),
            approved_mappings=(mapping,),
            proposed_text=changed_date,
        )

    # 4. Altering a quantifier ("全部" -> "部分") MUST fail byte-level assertion!
    changed_quant = "在 2026-10-05 前绝对不能向外部披露 Project Meridian 的部分预算。"
    with pytest.raises(SlotFidelityViolationError, match="non-slot fidelity"):
        apply_strict_slot_rewrite(
            src,
            fidelity_policy="slot_constrained",
            slots=(slot,),
            approved_mappings=(mapping,),
            proposed_text=changed_quant,
        )

    # 5. Empty approved_mappings forbids ANY character edit or index selection!
    with pytest.raises(SlotFidelityViolationError, match="Empty approved_mappings"):
        apply_strict_slot_rewrite(
            src,
            fidelity_policy="slot_constrained",
            slots=(slot,),
            approved_mappings=(),
            proposed_text=ok.rewritten_text,
        )
    with pytest.raises(SlotFidelityViolationError, match="Empty approved_mappings"):
        apply_strict_slot_rewrite(
            src,
            fidelity_policy="slot_constrained",
            slots=(slot,),
            approved_mappings=(),
            selected_mapping_indices=(0,),
        )

    # 6. exact_verbatim rejects any edit
    with pytest.raises(SlotFidelityViolationError, match="exact_verbatim"):
        apply_strict_slot_rewrite(src, fidelity_policy="exact_verbatim", proposed_text=src + " ")

    # 7. Async LLM selector returns ONLY {"selected_indices": [0]}; invalid index/JSON rejected!
    good_llm = _StubLLMProvider('{"selected_indices": [0]}')
    res_llm = asyncio.run(
        select_and_apply_slot_rewrite_async(
            src, slots=(slot,), approved_mappings=(mapping,), llm_provider=good_llm
        )
    )
    assert res_llm.rewritten_text == ok.rewritten_text
    assert len(res_llm.selector_prompt_sha256) == 64

    bad_llm = _StubLLMProvider('{"selected_indices": [99]}')
    with pytest.raises(SlotFidelityViolationError, match="Unapproved"):
        asyncio.run(
            select_and_apply_slot_rewrite_async(
                src, slots=(slot,), approved_mappings=(mapping,), llm_provider=bad_llm
            )
        )


def test_acceptance_2_marginal_tv_zero_but_joint_tv_one_and_honest_short_delivery() -> None:
    """Acceptance #2: marginal TV == 0.0 with pairwise joint TV == 1.0 MUST be intercepted."""
    target = DistributionTargetSpec(
        dimensions=("task_kind", "answerability"),
        target_marginals={
            "task_kind": {"qa_read": 0.5, "constrained_write": 0.5},
            "answerability": {"answerable": 0.5, "unanswerable_by_design": 0.5},
        },
        target_joint_pairs={
            ("task_kind", "answerability"): {
                ("qa_read", "unanswerable_by_design"): 0.5,
                ("constrained_write", "answerable"): 0.5,
            }
        },
        target_total_count=4,
        max_marginal_tv=0.10,
        max_joint_tv=0.10,
    )

    # Anti-diagonal pack: exact 50/50 marginals (TV=0.0), but COMPLETELY disjoint joint (TV=1.0)!
    anti_pack: list[dict[str, str]] = [
        {"id": "1", "task_kind": "qa_read", "answerability": "answerable"},
        {"id": "2", "task_kind": "qa_read", "answerability": "answerable"},
        {"id": "3", "task_kind": "constrained_write", "answerability": "unanswerable_by_design"},
        {"id": "4", "task_kind": "constrained_write", "answerability": "unanswerable_by_design"},
    ]
    report = evaluate_delivered_distribution(
        anti_pack,
        target=target,
        independent_classifier=lambda x: {
            "task_kind": x["task_kind"],
            "answerability": x["answerability"],
        },
    )
    assert report.marginal_tv_by_dim == {"task_kind": 0.0, "answerability": 0.0}
    assert report.max_marginal_tv == 0.0
    assert report.joint_tv_by_pair[("task_kind", "answerability")] == 1.0
    assert report.max_joint_tv == 1.0
    assert report.within_budget is False
    assert any("joint_tv[task_kind,answerability]=1.0000" in r for r in report.violation_reasons)

    # Exact TV distance sanity
    assert compute_total_variation_distance({"a": 1.0}, {"b": 1.0}) == 1.0
    assert compute_total_variation_distance({"a": 0.5, "b": 0.5}, {"a": 0.5, "b": 0.5}) == 0.0

    # Honest short delivery: corpus only supplies 2 items for a target of 4 -> never fakes TV=0!
    scarce_pool = [
        {
            "id": "s1",
            "task_kind": "qa_read",
            "answerability": "unanswerable_by_design",
            "cl": "c1",
        },
        {
            "id": "s2",
            "task_kind": "qa_read",
            "answerability": "unanswerable_by_design",
            "cl": "c1",
        },
        {"id": "s3", "task_kind": "constrained_write", "answerability": "answerable", "cl": "c2"},
    ]
    selected, sel_rep = select_for_target_distribution(
        scarce_pool,
        target=target,
        independent_classifier=lambda x: {
            "task_kind": x["task_kind"],
            "answerability": x["answerability"],
        },
        cluster_key_fn=lambda x: x["cl"],
        max_per_evidence_cluster=1,
    )
    assert len(selected) == 2  # cluster c1 capped at 1 + c2 = 2 (< target_total_count=4)
    assert sel_rep.honest_short_delivery is True
    assert sel_rep.shortfall_count == 2
    assert sel_rep.max_joint_tv == 0.0


def test_acceptance_4_bounded_user_simulator_excludes_hidden_ground_truth() -> None:
    """Acceptance #4: multi-turn UserSimulator context NEVER contains hidden answers or secrets."""
    t0 = datetime(2026, 10, 5, 14, 30, tzinfo=UTC)
    cid = uuid.uuid4()
    hidden_secret = "$145,000-CONFIDENTIAL-CAP"
    card = AskerInfoGapCard(
        company_id=cid,
        asker_id="actor:maya",
        asker_name="Maya Chen",
        asker_title="Delivery Analyst",
        snapshot_seq=6,
        as_of=t0,
        topic="Q4 Meridian launch schedule",
        intent_summary="Confirm whether the launch budget cap allows adding one contractor.",
        visible_entity_ids=("doc:meridian_plan",),
        visible_titles=("Meridian Launch Plan v1",),
        visible_snippets=("Target launch date is November 12.",),
    )
    vis_rec = ObservedRecord(
        entity_id="doc:meridian_plan",
        version=1,
        entity_type="document",
        title="Meridian Launch Plan v1",
        body_text="Target launch date is November 12. Pending budget confirmation.",
        summary_snippet="Target launch date is November 12.",
        parent_entity_id=None,
        parent_title="",
        occurred_at=t0,
        available_at=t0,
        effective_time=None,
        commit_seq=1,
        actor_id="actor:maya",
        binary_sha256=None,
        metadata={},
    )
    sim = BoundedUserSimulator(info_gap_card=card, asker_visible_records=(vis_rec,))

    # Empty history rejected (never pad single-turn tasks with fake "你好" turns!)
    with pytest.raises(ValueError, match="genuine conversation_history"):
        sim.build_turn_request([])

    history = [
        {"role": "user", "content": "Can we hire one contractor for Meridian launch?"},
        {"role": "assistant", "content": "Which plan document do you currently see on your side?"},
    ]
    req, rendered = sim.build_turn_request(history)
    full_ctx = req.system_prefix + "\n" + "\n".join(m.content for m in req.messages)
    assert "Meridian Launch Plan v1" in full_ctx
    assert hidden_secret not in full_ctx
    assert "required_propositions" not in full_ctx
    assert "expected_outcome_spec" not in full_ctx
    assert len(rendered.prompt_sha256) == 64

    # Offline & LLM replies both work cleanly
    reply_off = asyncio.run(sim.respond_async(history))
    assert not reply_off.used_llm and "Meridian" in reply_off.text

    stub = _StubLLMProvider("I only see Meridian Launch Plan v1; please check Finance.")
    reply_llm = asyncio.run(sim.respond_async(history, llm_provider=stub))
    assert reply_llm.used_llm and len(stub.captured_requests) == 1
    assert hidden_secret not in stub.captured_requests[0].system_prefix


def test_acceptance_5_offline_quality_facets_shortcut_probe_and_blind_realism() -> None:
    """Acceptance #5 (unit): blind shortcut probe flags guessable tasks; realism input is blind."""
    t0 = datetime(2026, 10, 5, 14, 30, tzinfo=UTC)
    cid = uuid.uuid4()
    anchor = TaskAnchor(cid, "actor:helena", 6, t0, split_tag="eval_holdout")

    # 1. GroundingDepthFacet: 2-hop multi-carrier bundle + deterministic cluster deduplication
    rec1 = EvidenceRecord(
        entity_id="doc:plan",
        version=2,
        entity_type="document",
        title="Launch Plan",
        parent_entity_id=None,
        parent_title="",
        commit_seq=4,
        occurred_at=t0,
        available_at=t0,
        effective_time=None,
        actor_id="actor:helena",
        content_sha256="a" * 64,
        binary_sha256=None,
        coverage=ReadCoverage(total_chars=3000, spans=(CharSpan(0, 1000),)),
        excerpts=(EvidenceExcerpt(CharSpan(0, 1000), "x" * 1000),),
        inclusion_reason="seed",
    )
    rec2 = EvidenceRecord(
        entity_id="msg:approval",
        version=1,
        entity_type="message",
        title="Budget Approval",
        parent_entity_id=None,
        parent_title="",
        commit_seq=5,
        occurred_at=t0,
        available_at=t0,
        effective_time=None,
        actor_id="actor:helena",
        content_sha256="b" * 64,
        binary_sha256=None,
        coverage=ReadCoverage(total_chars=120, spans=(CharSpan(0, 120),)),
        excerpts=(EvidenceExcerpt(CharSpan(0, 120), "y" * 120),),
        inclusion_reason="edge_expansion",
    )
    edge = EvidenceEdge("doc:plan", "references", "msg:approval", 5, t0)
    b1 = EvidenceBundle(
        company_id=cid,
        principal_id="actor:helena",
        snapshot_seq=6,
        as_of=t0,
        policy_version="v1",
        bm25_seq=6,
        embed_seq=6,
        records=(rec1, rec2),
        edges=(edge,),
    )
    gd1 = compute_grounding_depth(b1)
    gd2 = compute_grounding_depth(b1)
    assert gd1.hop_count == 2
    assert gd1.carrier_diversity == 2
    assert gd1.max_doc_char_span == 3000
    assert gd1.requires_pagination is True
    assert gd1.evidence_cluster_id == gd2.evidence_cluster_id

    # 2. Blind no-tool probe catches guessable shortcut task as shortcut_risk='high'
    shortcut_contract = TaskContract(
        task_id="t-shortcut",
        task_kind="qa_read",
        anchor=anchor,
        prompt="Is the capital of France Paris? Confirm Paris.",
        evidence_bundle=b1,
        required_propositions=(TaskProposition("p1", "Says Paris", any_of=("Paris",)),),
    )
    sr_high = run_blind_no_tool_probe(
        shortcut_contract,
        blind_responder=lambda _p: "Yes, Paris.",
        probe_model="stub-blind",
    )
    assert sr_high.shortcut_risk == "high"
    assert sr_high.blind_passed_overall is True

    # Async blind probe sends ZERO tools!
    blind_llm = _StubLLMProvider("Yes, the answer is Paris.")
    sr_async = asyncio.run(run_blind_no_tool_probe_async(shortcut_contract, llm_provider=blind_llm))
    assert sr_async.shortcut_risk == "high"
    assert blind_llm.captured_requests[0].tools == ()

    # Grounded enterprise secret cannot be guessed blindly -> shortcut_risk='low'
    hard_contract = TaskContract(
        task_id="t-grounded",
        task_kind="qa_read",
        anchor=anchor,
        prompt="What is the latest approved contractor cap for Meridian?",
        evidence_bundle=b1,
        required_propositions=(TaskProposition("p1", "Exact cap", any_of=("$145,000",)),),
    )
    sr_low = run_blind_no_tool_probe(
        hard_contract,
        blind_responder=lambda _p: "I cannot tell without reading the company's finance docs.",
    )
    assert sr_low.shortcut_risk == "low"

    # 3. RealismBlindInput omits generator_path & hidden answers; low realism stays valid
    unnatural_prompt = (
        "According to the evaluation rubric for doc:exec_cap_00, check bitemporal acl_tokens."
    )
    blind_in = build_realism_blind_input(
        asker_role_title="VP Finance",
        asker_department_hint="Finance",
        bare_prompt=unnatural_prompt,
    )
    assert set(blind_in.to_dict().keys()) == {
        "asker_role_title",
        "asker_department_hint",
        "bare_prompt",
    }
    ra_det = audit_realism_deterministic(blind_in)
    assert ra_det.realism_band == "low"
    assert {"over_specified_id", "meta_benchmark_tone", "robotic_jargon"} <= set(
        ra_det.artifact_tags
    )

    realism_llm = _StubLLMProvider(
        '{"realism_band": "low", "artifact_tags": ["over_specified_id", "meta_benchmark_tone"]}'
    )
    ra_llm, realism_req = asyncio.run(
        run_realism_blind_audit_async(blind_in, llm_provider=realism_llm)
    )
    assert ra_llm.realism_band == "low"
    sent_text = realism_req.messages[0].content
    assert "goal_driven" not in sent_text and "$145,000" not in sent_text

    # Non-blocking assembly + append-only version history + flat export projection
    low_realism_contract = TaskContract(
        task_id="t-low-realism",
        task_kind="qa_read",
        anchor=anchor,
        prompt=unnatural_prompt,
        evidence_bundle=b1,
        required_propositions=(TaskProposition("p1", "Exact cap", any_of=("$145,000",)),),
    )
    facets = assemble_quality_facets(
        contract=low_realism_contract,
        asker_role_title="VP Finance",
        mutation_kill_rate=1.0,
        blind_responder=lambda _p: "Unknown without checking records.",
    )
    assert facets.realism_audit.realism_band == "low"
    assert facets.shortcut_resistance.shortcut_risk == "low"
    flat = facets.to_flat_export_dict()
    assert flat["realism_band"] == "low" and flat["evidence_cluster_id"] == gd1.evidence_cluster_id
    hist: list[dict[str, Any]] = append_facet_revision([], facets)
    hist = append_facet_revision(hist, facets)
    assert len(hist) == 2  # append-only, never overwrites prior snapshots!
    assert canonical_sha256(facets.to_dict()) == canonical_sha256(
        facets.__class__.from_dict(facets.to_dict()).to_dict()
    )


def test_r11_blocks_director_from_importing_task_cases_repo() -> None:
    """R11-DIRECTOR-NO-EVAL-SECRETS must block Director/Inspector from Layer-4 task_cases_repo."""
    import importlib.util
    import sys

    arch_path = Path(__file__).resolve().parents[2] / "scripts" / "check_architecture.py"
    spec = importlib.util.spec_from_file_location("_check_arch_tc22", arch_path)
    assert spec is not None and spec.loader is not None
    arch = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = arch
    try:
        spec.loader.exec_module(arch)
        assert "pgcompany.store.task_cases_repo" in arch._FORBIDDEN_DIRECTOR_TRANSITIVE_PREFIXES
        assert arch._is_disallowed_store_target("pgcompany.store.task_cases_repo") is True
        assert (
            arch._is_disallowed_store_target(
                "pgcompany.store.task_cases_repo", allow_eval_metadata=True
            )
            is False
        )
    finally:
        sys.modules.pop(spec.name, None)
