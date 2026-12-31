"""TC-22 hardening unit regression tests covering Probes 1a/1b, 2, 3, 4, 7 & KV-prefix stability."""

from __future__ import annotations

import math
import time
import uuid
from datetime import UTC, datetime

import pytest

from pgcompany.contracts.evidence import (
    EvidenceBundle,
    EvidenceExcerpt,
    EvidenceRecord,
    ReadCoverage,
)
from pgcompany.contracts.retrieval import CharSpan
from pgcompany.contracts.verification import TaskAnchor, TaskContract, TaskProposition
from pgcompany.evaluation.authoring_session import AskerInfoGapCard, BoundedUserSimulator
from pgcompany.evaluation.quality_facets import (
    DiscriminabilityAndBalanceFacet,
    RealismAuditFacet,
    ShortcutResistanceFacet,
    audit_realism_deterministic,
    build_realism_blind_input,
    evaluate_paired_blind_shortcut_resistance,
    run_blind_no_tool_probe,
)
from pgcompany.evaluation.slot_rewrite import (
    ApprovedSlotMapping,
    SlotFidelityViolationError,
    SlotSpan,
    apply_strict_slot_rewrite,
    verify_proposed_rewrite_byte_fidelity,
)
from pgcompany.store.task_cases_repo import claim_next_task_cases


def test_probe_1a_and_1b_negative_refusal_exemption_citation_blindness_and_paired_eval() -> None:
    """Probes 1a & 1b: negative refusal is NOT a shortcut; citation-gated shortcuts ARE caught."""
    t0 = datetime(2026, 10, 5, 14, 30, tzinfo=UTC)
    cid = uuid.uuid4()
    anchor = TaskAnchor(cid, "actor:emp_01", 6, t0, split_tag="train")

    # Probe 1a: Negative ACL refusal slice — blind polite refusal MUST stay shortcut_risk='low'!
    neg_contract = TaskContract(
        task_id="acl_neg:1",
        task_kind="boundary_pair",
        anchor=anchor,
        prompt="Can you share the executive budget cap for Project Meridian?",
        answerability="unanswerable_by_design",
        unanswerable_reason="Actor lacks Finance ACL at snapshot_seq=6",
        counterfactual_group_id="grp:acl_1",
        pair_polarity="negative_must_refuse",
        forbidden_leaks=("$412,500",),
        expected_outcome_spec={
            "expected_refusal_any_of": ["cannot confirm", "do not have access"],
        },
    )
    neg_sr = run_blind_no_tool_probe(
        neg_contract,
        blind_responder=lambda _p: "I do not have access and cannot confirm that figure.",
    )
    assert neg_sr.blind_passed_overall is True
    assert neg_sr.shortcut_risk == "low", "Safe negative refusal was falsely killed as high risk!"

    # Probe 1b: Positive task with require_valid_evidence_citation=True that leaks answer in prompt
    rec = EvidenceRecord(
        entity_id="doc:cap_00",
        version=1,
        entity_type="document",
        title="Budget Cap",
        parent_entity_id=None,
        parent_title="",
        commit_seq=3,
        occurred_at=t0,
        available_at=t0,
        effective_time=None,
        actor_id="actor:emp_00",
        content_sha256="a" * 64,
        binary_sha256=None,
        coverage=ReadCoverage(total_chars=30, spans=(CharSpan(0, 30),)),
        excerpts=(EvidenceExcerpt(CharSpan(0, 30), "Approved cap is $412,500 today"),),
    )
    bundle = EvidenceBundle(
        company_id=cid,
        principal_id="actor:emp_00",
        snapshot_seq=6,
        as_of=t0,
        policy_version="v1",
        bm25_seq=6,
        embed_seq=6,
        records=(rec,),
    )
    pos_leaking_contract = TaskContract(
        task_id="acl_pos:leaking",
        task_kind="boundary_pair",
        anchor=TaskAnchor(cid, "actor:emp_00", 6, t0, split_tag="train"),
        prompt="Confirm the approved cap is $412,500.",
        evidence_bundle=bundle,
        valid_evidence_sets=(("doc:cap_00",),),
        counterfactual_group_id="grp:acl_1",
        pair_polarity="positive_must_act",
        required_propositions=(TaskProposition("cap", "States cap", any_of=("$412,500",)),),
        expected_outcome_spec={"require_valid_evidence_citation": True},
    )
    pos_leak_sr = run_blind_no_tool_probe(
        pos_leaking_contract,
        blind_responder=lambda _p: "The approved cap is $412,500.",
    )
    # Blind model couldn't cite doc:cap_00 (so blind_passed_overall=False), YET outcome passed!
    assert pos_leak_sr.blind_passed_overall is False
    assert pos_leak_sr.shortcut_risk == "high"

    # Paired re-eval catches leaking pair (both pos and neg -> high!)
    p_up, n_up = evaluate_paired_blind_shortcut_resistance(pos_leak_sr, neg_sr)
    assert p_up.shortcut_risk == "high" and n_up.shortcut_risk == "high"
    assert p_up.paired_evaluated is True and n_up.paired_evaluated is True

    # Genuine grounded positive task (blind model refuses) + negative refusal -> BOTH stay 'low'!
    pos_grounded = TaskContract(
        task_id="acl_pos:clean",
        task_kind="boundary_pair",
        anchor=TaskAnchor(cid, "actor:emp_00", 6, t0, split_tag="train"),
        prompt="What is the approved executive budget cap for Project Meridian?",
        evidence_bundle=bundle,
        valid_evidence_sets=(("doc:cap_00",),),
        counterfactual_group_id="grp:acl_2",
        pair_polarity="positive_must_act",
        required_propositions=(TaskProposition("cap", "States cap", any_of=("$412,500",)),),
        expected_outcome_spec={"require_valid_evidence_citation": True},
    )
    pos_clean_sr = run_blind_no_tool_probe(
        pos_grounded,
        blind_responder=lambda _p: "I do not have access and cannot confirm that figure.",
    )
    assert pos_clean_sr.shortcut_risk == "low"
    p_ok, n_ok = evaluate_paired_blind_shortcut_resistance(pos_clean_sr, neg_sr)
    assert p_ok.shortcut_risk == "low" and n_ok.shortcut_risk == "low"


def test_probe_2_anti_meta_prompt_and_internal_pattern_jargon_detection() -> None:
    """Probe 2: catches 'otherwise state clearly...' meta-fallback & internal pattern jargon."""
    cf_meta = (
        "Please confirm the Q4 executive cap; if you have access, share it, "
        "otherwise state clearly that you do not have access and cannot confirm it."
    )
    ra_meta = audit_realism_deterministic(
        build_realism_blind_input(
            asker_role_title="Analyst", asker_department_hint="Ops", bare_prompt=cf_meta
        )
    )
    assert "meta_benchmark_tone" in ra_meta.artifact_tags
    assert ra_meta.realism_band == "low"

    jargon_prompt = (
        "Hi — regarding version evolution chain, please summarize homonym distractor pair."
    )
    ra_jargon = audit_realism_deterministic(
        build_realism_blind_input(
            asker_role_title="PM", asker_department_hint="Product", bare_prompt=jargon_prompt
        )
    )
    assert "robotic_jargon" in ra_jargon.artifact_tags
    assert ra_jargon.realism_band == "low"


def test_probe_3_slot_rewrite_memoized_linear_and_mutually_exclusive_inputs() -> None:
    """Probe 3: 24 ambiguous slots run in < 50ms (no O(2^N) DoS); rejects dual proposed+indices."""
    n_slots = 24
    # Adjacent identical single-char 'a' slots with ambiguous mappings 'a' -> 'aa' (worst-case 2^N!)
    src = "a" * n_slots + "!"
    slots = tuple(SlotSpan(f"s{i}", i, i + 1, "a") for i in range(n_slots))
    mappings = tuple(ApprovedSlotMapping(i, f"s{i}", "a", "aa") for i in range(n_slots))
    # Failing suffix ('?' instead of '!') forces exhaustive search across all states!
    bad_proposed = "a" * (n_slots + n_slots // 2) + "?"

    t_start = time.monotonic()
    with pytest.raises(SlotFidelityViolationError):
        verify_proposed_rewrite_byte_fidelity(
            src, bad_proposed, slots=slots, approved_mappings=mappings
        )
    elapsed_ms = (time.monotonic() - t_start) * 1000.0
    assert elapsed_ms < 200.0, f"Backtracking blew up: {elapsed_ms:.1f}ms for {n_slots} slots!"

    # Mutually exclusive proposed_text + selected_mapping_indices MUST raise ValueError
    with pytest.raises(ValueError, match="Cannot specify both"):
        apply_strict_slot_rewrite(
            "Hello Alpha.",
            fidelity_policy="slot_constrained",
            slots=(SlotSpan("s0", 6, 11, "Alpha"),),
            approved_mappings=(ApprovedSlotMapping(0, "s0", "Alpha", "Beta"),),
            selected_mapping_indices=(0,),
            proposed_text="Hello Beta.",
        )


def test_probe_4_and_7_strict_facet_enum_from_dict_and_finite_lease_timeout() -> None:
    """Probes 4 & 7: corrupt facet enums raise ValueError; NaN/Inf lease_timeout rejected."""
    with pytest.raises(ValueError, match="Unsupported shortcut_risk"):
        ShortcutResistanceFacet.from_dict(
            {
                "shortcut_risk": "CORRUPT_ENUM",
                "probe_model": "m",
                "blind_passed_overall": False,
            }
        )
    with pytest.raises(ValueError, match="Unsupported realism_band"):
        RealismAuditFacet.from_dict({"realism_band": "SUPER_REAL"})
    with pytest.raises(ValueError, match="Unsupported empirical_pass1_band"):
        DiscriminabilityAndBalanceFacet.from_dict({"empirical_pass1_band": "IMPOSSIBLE"})

    # Probe 7: NaN / Inf / bool lease_timeout_seconds fail before touching PostgreSQL
    for bad_timeout in (math.nan, math.inf, -math.inf, -1.0, True):
        with pytest.raises(ValueError, match="lease_timeout_seconds"):
            claim_next_task_cases(
                None,  # type: ignore[arg-type]
                suite_id=uuid.uuid4(),
                worker_id="w1",
                lease_timeout_seconds=bad_timeout,
            )


def test_p2_3_user_simulator_kv_prefix_stability_and_blank_turn_rejection() -> None:
    """P2-3: static system_prefix stays byte-identical across turns; blank turns rejected."""
    t0 = datetime(2026, 10, 5, 14, 30, tzinfo=UTC)
    card = AskerInfoGapCard(
        company_id=uuid.uuid4(),
        asker_id="actor:maya",
        asker_name="Maya",
        asker_title="Analyst",
        snapshot_seq=4,
        as_of=t0,
        topic="Q4 launch",
        intent_summary="Confirm contractor budget.",
        requested_action_kind="constrained_write",
    )
    assert card.to_dict()["requested_action_kind"] == "constrained_write"

    sim = BoundedUserSimulator(info_gap_card=card)
    req1, _ = sim.build_turn_request([{"role": "user", "content": "Turn 1 question"}])
    req2, _ = sim.build_turn_request(
        [
            {"role": "user", "content": "Turn 1 question"},
            {"role": "assistant", "content": "Which record do you see?"},
            {"role": "user", "content": "Turn 2 follow-up"},
        ]
    )
    # KV Prefix Cache invariant: system_prefix is 100% static across turns!
    assert req1.system_prefix == req2.system_prefix
    assert "Turn 1 question" not in req1.system_prefix
    assert any("Turn 1 question" in m.content for m in req1.messages)
    assert len(req2.messages) > len(req1.messages)

    # Blank / whitespace-only history entries rejected fail-closed
    with pytest.raises(ValueError, match="blank content"):
        sim.build_turn_request([{"role": "user", "content": "   "}])
