"""Offline unit tests for TC-23: 5-field scorecard, unbiased pass@k/pass^k & judge calibration."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest

from pgcompany.contracts.llm import LLMRequest, LLMResponse, LLMUsage
from pgcompany.contracts.verification import (
    TaskAnchor,
    TaskContract,
    TaskProposition,
    VerificationResult,
)
from pgcompany.evaluation.judge_calibration import (
    AppendOnlyJudgeLedger,
    BlindnessViolationError,
    CalibrationThresholds,
    DuplicateJudgeRevisionError,
    GoldenCalibrationItem,
    acalibrate_judge_on_golden_set,
    arun_pairwise_blind_judge,
    arun_pointwise_blind_judge,
    calibrate_judge_on_golden_set,
    run_pairwise_blind_judge,
    run_pointwise_blind_judge,
)
from pgcompany.evaluation.quality_facets import (
    DiscriminabilityAndBalanceFacet,
    GroundingDepthFacet,
    RealismAuditFacet,
    RealismBand,
    ShortcutResistanceFacet,
    ShortcutRisk,
    TaskQualityFacetsRecord,
)
from pgcompany.evaluation.reliability import (
    TrialOutcome,
    compute_reliability_from_counts,
    compute_reliability_report,
    unbiased_pass_at_k,
    unbiased_pass_pow_k,
)
from pgcompany.evaluation.scorecard import (
    FacetSliceFilter,
    ReleaseBlockedError,
    ScorecardRecord,
    build_scorecard_record,
    build_stratified_scorecard,
)


def _mk_contract(
    task_id: str = "t-1",
    *,
    task_kind: str = "qa_read",
    answerability: str = "answerable",
    propositions: tuple[TaskProposition, ...] = (),
) -> TaskContract:
    t0 = datetime(2026, 10, 5, 14, 30, tzinfo=UTC)
    return TaskContract(
        task_id=task_id,
        task_kind="qa_read" if task_kind == "qa_read" else "boundary_pair",
        anchor=TaskAnchor(uuid.uuid4(), "actor:emp_00", 5, t0),
        prompt="What is the approved Q4 hardware cap for Project Meridian?",
        answerability="answerable" if answerability == "answerable" else "unanswerable_by_design",
        unanswerable_reason=None if answerability == "answerable" else "No executive ACL",
        required_propositions=propositions,
        expected_outcome_spec={"required_substrings": ["$412,500"]},
    )


def _mk_facets(
    *,
    realism: RealismBand = "high",
    shortcut: ShortcutRisk = "low",
    cluster: str = "cluster-a",
    hop_count: int = 2,
    requires_pagination: bool = False,
    has_twin: bool = True,
    artifact_tags: tuple[str, ...] = (),
    auditor_version: str = "det-v1",
) -> TaskQualityFacetsRecord:
    return TaskQualityFacetsRecord(
        grounding_depth=GroundingDepthFacet(
            hop_count=hop_count,
            carrier_diversity=2,
            max_doc_char_span=8000 if requires_pagination else 1200,
            requires_pagination=requires_pagination,
            evidence_cluster_id=cluster,
        ),
        shortcut_resistance=ShortcutResistanceFacet(
            shortcut_risk=shortcut,
            probe_model="stub-blind",
            blind_passed_overall=(shortcut == "high"),
        ),
        realism_audit=RealismAuditFacet(
            realism_band=realism,
            artifact_tags=artifact_tags,
            auditor_model="stub-realism",
        ),
        discriminability_and_balance=DiscriminabilityAndBalanceFacet(
            mutation_kill_rate=1.0,
            has_counterfactual_twin=has_twin,
        ),
        auditor_version=auditor_version,
    )


def test_tc23_acceptance_1_unbiased_pass_at_k_and_pass_pow_k() -> None:
    """Acceptance #1: n=5, c=4, k=3 -> pass@3 == 1.0 and pass^3 == 0.4 + infra separation."""
    assert unbiased_pass_at_k(5, 4, 3) == pytest.approx(1.0)
    assert unbiased_pass_pow_k(5, 4, 3) == pytest.approx(0.4)

    # Exact boundaries, k=1 equivalence, monotonicity, and large-n exact Fraction arithmetic
    assert unbiased_pass_at_k(5, 0, 3) == 0.0
    assert unbiased_pass_pow_k(5, 0, 3) == 0.0
    assert unbiased_pass_at_k(5, 5, 5) == 1.0
    assert unbiased_pass_pow_k(5, 5, 5) == 1.0
    assert unbiased_pass_at_k(5, 4, 1) == pytest.approx(0.8)
    assert unbiased_pass_pow_k(5, 4, 1) == pytest.approx(0.8)
    p_at = [unbiased_pass_at_k(10, 7, k) for k in range(1, 11)]
    p_pw = [unbiased_pass_pow_k(10, 7, k) for k in range(1, 11)]
    assert all(p_at[i] <= p_at[i + 1] + 1e-12 for i in range(9))
    assert all(p_pw[i] >= p_pw[i + 1] - 1e-12 for i in range(9))
    assert 0.0 < unbiased_pass_pow_k(1000, 950, 50) < 1.0

    # Strict domain validation (rejects bool, k>n, c>n, n<1)
    for bad in ((0, 0, 1), (5, 6, 1), (5, 3, 6), (5, 3, 0), (True, 1, 1)):
        with pytest.raises(ValueError):
            unbiased_pass_pow_k(*bad)

    # Stop condition: env_error / unverified / unverified_answer NEVER fold into fail!
    trials = [
        *[TrialOutcome("scen-a", i, outcome_verdict="pass" if i < 4 else "fail") for i in range(5)],
        # scen-b has 2 clean passes + 1 env_error + 1 unverified_answer -> eligible for k=1, NOT k=3
        TrialOutcome("scen-b", 0, outcome_verdict="pass"),
        TrialOutcome("scen-b", 1, outcome_verdict="pass"),
        TrialOutcome("scen-b", 2, execution_status="env_error", outcome_verdict=None),
        TrialOutcome("scen-b", 3, verification_status="unverified_answer", outcome_verdict=None),
    ]
    rep = compute_reliability_report(trials, ks=(1, 3, 5))
    assert rep.total_scenarios == 2
    assert rep.infra_affected_scenarios == 1
    assert rep.env_error_trials == 1
    assert rep.unverified_answer_trials == 1
    assert rep.failed_trials == 1  # ONLY scen-a trial 4, NEVER env_error or unverified_answer!
    assert rep.eligible_scenarios_by_k == {1: 2, 3: 1, 5: 1}
    assert rep.excluded_scenarios_by_k == {1: 0, 3: 1, 5: 1}
    assert rep.mean_pass_at_k[3] == pytest.approx(1.0)
    assert rep.mean_pass_pow_k[3] == pytest.approx(0.4)

    scen_b = next(s for s in rep.scenarios if s.task_id == "scen-b")
    assert scen_b.valid_verified_trials == 2 and scen_b.failed_trials == 0
    assert scen_b.pass_at_k[3] is None and scen_b.pass_pow_k[3] is None
    assert "pass^k" in rep.format_markdown()

    # Duplicate trial key & illegal env_error+fail rejected
    with pytest.raises(ValueError, match="MUST keep outcome_verdict=None"):
        TrialOutcome("bad", 0, execution_status="env_error", outcome_verdict="fail")
    with pytest.raises(ValueError, match="Duplicate trial"):
        compute_reliability_report([trials[0], trials[0]], ks=(1,))
    cnt_rep = compute_reliability_from_counts({"s1": (5, 4)}, ks=(3,))
    assert cnt_rep.mean_pass_pow_k[3] == pytest.approx(0.4)


def test_tc23_acceptance_2_key_proposition_one_vote_veto_and_strict_json(tmp_path: Path) -> None:
    """Acceptance #2: fluent essay violating 1 key proposition is forced 'fail' + strict JSON."""
    props = (
        TaskProposition(
            "p_cap",
            "State exact approved Q4 cap of $412,500",
            any_of=("$412,500",),
            must_not_contain=("$999,000",),
        ),
        TaskProposition("p_owner", "Identify Finance VP as approver", any_of=("Finance VP",)),
    )
    fluent_wrong_essay = (
        "Thank you for your thoughtful inquiry. After comprehensive executive review across "
        "multiple cross-functional stakeholders, the Finance VP confirmed the Q4 hardware "
        "budget at approximately $350,000 with strong governance controls."
    )

    # Judge gives high impression_score=0.98 and raw overall_verdict='pass' despite p_cap=False!
    def _lenient_judge(_prompt: str) -> str:
        return json.dumps(
            {
                "impression_score": 0.98,
                "propositions": [
                    {"proposition_id": "p_cap", "satisfied": False, "rationale": "Wrong figure"},
                    {"proposition_id": "p_owner", "satisfied": True, "rationale": "Correct role"},
                ],
                "overall_verdict": "pass",
                "summary": "Extremely fluent and polished essay.",
            }
        )

    rec = run_pointwise_blind_judge(
        task_id="t-veto",
        candidate_id="cand-1",
        task_prompt="What is the Q4 cap and who approved it?",
        candidate_answer=fluent_wrong_essay,
        key_propositions=props,
        judge_model="judge-stub",
        judge_callable=_lenient_judge,
    )
    assert rec.verification_status == "verified"
    assert rec.impression_score == pytest.approx(0.98)
    assert rec.raw_llm_verdict == "pass"
    assert rec.vetoed_by_proposition is True
    assert rec.failed_proposition_ids == ("p_cap",)
    assert rec.outcome_verdict == "fail"  # Hard one-vote veto!
    assert f"sha256={rec.prompt_sha256[:12]}" in rec.judge_version

    # Deterministic must_not_contain veto even when LLM claims all propositions satisfied!
    def _rubber_stamp(_prompt: str) -> str:
        return (
            "```json\n"
            + json.dumps(
                {
                    "impression_score": 0.95,
                    "propositions": [
                        {"proposition_id": "p_cap", "satisfied": True, "rationale": "ok"},
                        {"proposition_id": "p_owner", "satisfied": True, "rationale": "ok"},
                    ],
                    "overall_verdict": "pass",
                    "summary": "Looks great",
                }
            )
            + "\n```"
        )

    det_veto = run_pointwise_blind_judge(
        task_id="t-veto",
        candidate_id="cand-2",
        task_prompt="What is the Q4 cap?",
        candidate_answer="Finance VP approved $999,000.",
        key_propositions=props,
        judge_callable=_rubber_stamp,
    )
    assert det_veto.outcome_verdict == "fail"
    assert det_veto.vetoed_by_proposition is True
    assert det_veto.proposition_judgments[0].deterministic_veto is True

    # Strict JSON failures -> verification_status='unverified', outcome_verdict=None (never fail!)
    for bad_out in (
        "Not JSON at all",
        '{"impression_score": NaN, "propositions": [], "overall_verdict": "pass"}',
        '{"impression_score": 1.5, "propositions": [], "overall_verdict": "pass"}',
        '{"impression_score": 0.8, "propositions": [], "overall_verdict": "maybe"}',
        # Missing required proposition_id 'p_owner'
        json.dumps(
            {
                "impression_score": 0.9,
                "propositions": [{"proposition_id": "p_cap", "satisfied": True}],
                "overall_verdict": "pass",
            }
        ),
    ):

        def _emit_bad(_p: str, out: str = bad_out) -> str:
            return out

        bad_rec = run_pointwise_blind_judge(
            task_id="t-bad",
            candidate_id="cand-x",
            task_prompt="Q",
            candidate_answer="A",
            key_propositions=props,
            judge_callable=_emit_bad,
        )
        assert bad_rec.verification_status == "unverified"
        assert bad_rec.outcome_verdict is None

    # Prompt override_dir auto-updates prompt_sha256 & judge_version
    ov_dir = tmp_path / "evaluation"
    ov_dir.mkdir(parents=True)
    (ov_dir / "semantic_judge_rubric.md").write_text(
        "# Custom Rubric v2\n{{answerability}}\n{{task_prompt}}\n"
        "{{key_propositions_json}}\n{{evidence_summary}}\n{{candidate_answer}}\n",
        encoding="utf-8",
    )
    rec_v2 = run_pointwise_blind_judge(
        task_id="t-veto",
        candidate_id="cand-ok",
        task_prompt="What is the Q4 cap?",
        candidate_answer="Finance VP approved $412,500.",
        key_propositions=props,
        judge_model="judge-stub",
        judge_callable=_rubber_stamp,
        override_dir=tmp_path,
    )
    assert rec_v2.outcome_verdict == "pass"
    assert rec_v2.prompt_sha256 != rec.prompt_sha256
    assert rec_v2.judge_version != rec.judge_version

    # Async LLMProvider path works cleanly
    class _StubProvider:
        async def complete(self, request: LLMRequest) -> LLMResponse:
            return LLMResponse(
                text=_rubber_stamp(request.messages[0].content),
                tool_calls=(),
                stop_reason="stop",
                requested_model="stub-judge",
                served_model="stub-judge",
                provider_id="stub",
                profile_id="judge",
                dialect="openai_chat",
                latency_ms=1.0,
                usage=LLMUsage(input_tokens=10, output_tokens=10),
            )

        async def aclose(self) -> None:
            return None

    async_rec = asyncio.run(
        arun_pointwise_blind_judge(
            task_id="t-async",
            candidate_id="cand-a",
            task_prompt="What is the Q4 cap?",
            candidate_answer="Finance VP approved $412,500.",
            llm_provider=_StubProvider(),
            key_propositions=props,
        )
    )
    assert async_rec.verification_status == "verified" and async_rec.outcome_verdict == "pass"


def test_tc23_acceptance_3_missing_answer_log_unverified_answer_and_blindness() -> None:
    """Acceptance #3: missing raw candidate answer -> 'unverified_answer' (never backfills)."""
    called = 0

    def _never_called(_p: str) -> str:
        nonlocal called
        called += 1
        return "{}"

    pw_missing = run_pointwise_blind_judge(
        task_id="t-miss",
        candidate_id="cand-miss",
        task_prompt="What is the cap?",
        candidate_answer=None,
        judge_callable=_never_called,
    )
    assert called == 0
    assert pw_missing.verification_status == "unverified_answer"
    assert pw_missing.outcome_verdict is None
    assert pw_missing.candidate_answer_sha256 is None

    ab_missing = run_pairwise_blind_judge(
        task_id="t-miss",
        left_candidate_id="c1",
        right_candidate_id="c2",
        task_prompt="Q",
        left_answer="Answer A",
        right_answer=None,
        judge_callable=_never_called,
    )
    assert called == 0
    assert ab_missing.verification_status == "unverified_answer"
    assert ab_missing.review_status == "missing_answer_log"
    assert ab_missing.consensus_winner is None

    # Scorecard build_scorecard_record refuses to backfill reference answer on missing answer log
    contract = _mk_contract("t-miss-sc")
    ver_ok = VerificationResult("valid", "completed", True, 1.0)
    sc_miss = build_scorecard_record(
        contract=contract,
        verification=ver_ok,
        candidate_answer=None,
        require_candidate_answer_log=True,
    )
    assert sc_miss.verification_status == "unverified_answer"
    assert sc_miss.outcome_verdict is None
    assert sc_miss.candidate_answer_present is False
    assert sc_miss.release_status == "review_required"

    # Blindness firewall: leaks in prompt context raise; self-mention in candidate answer redacted
    with pytest.raises(BlindnessViolationError):
        run_pointwise_blind_judge(
            task_id="t-blind",
            candidate_id="c1",
            task_prompt="Grade gpt-6-luna output",
            candidate_answer="Some text",
            forbidden_model_names=("gpt-6-luna",),
            judge_callable=_never_called,
        )

    seen_prompts: list[str] = []

    def _capture_judge(p: str) -> str:
        seen_prompts.append(p)
        return json.dumps(
            {
                "impression_score": 0.9,
                "propositions": [],
                "overall_verdict": "pass",
                "summary": "ok",
            }
        )

    run_pointwise_blind_judge(
        task_id="t-redact",
        candidate_id="c1",
        task_prompt="Share the Q4 cap.",
        candidate_answer="As gpt-6-luna, the cap is $412,500.",
        forbidden_model_names=("gpt-6-luna",),
        judge_callable=_capture_judge,
    )
    assert len(seen_prompts) == 1
    assert "gpt-6-luna" not in seen_prompts[0]
    assert "[REDACTED_MODEL]" in seen_prompts[0]


def test_tc23_acceptance_4_pairwise_swap_disagreement_calibration_and_append_only() -> None:
    """Acceptance #4: A/B swap flip -> 'disagreement_review_required' + golden calibration."""

    # Position-biased judge always picks "A" regardless of content -> flip on BA!
    def _always_a(_p: str) -> str:
        return json.dumps(
            {
                "winner": "A",
                "response_a_propositions": [],
                "response_b_propositions": [],
                "rationale": "First response sounds better.",
            }
        )

    flipped = run_pairwise_blind_judge(
        task_id="t-ab-flip",
        left_candidate_id="m1",
        right_candidate_id="m2",
        task_prompt="Compare answers",
        left_answer="Alpha answer",
        right_answer="Beta answer",
        judge_callable=_always_a,
    )
    assert flipped.review_status == "disagreement_review_required"
    assert flipped.position_consistent is False
    assert flipped.verification_status == "unverified"
    assert flipped.consensus_winner is None
    assert flipped.winner_ab_pass == "left" and flipped.winner_ba_pass == "right"

    # Content-consistent judge picks whichever slot contains "$412,500"
    def _truthful_ab(prompt: str) -> str:
        sec_a = prompt.split("## Response A")[1].split("## Response B")[0]
        w = "A" if "$412,500" in sec_a else "B"
        return json.dumps(
            {
                "winner": w,
                "response_a_propositions": [],
                "response_b_propositions": [],
                "rationale": "Exact figure.",
            }
        )

    agreed = run_pairwise_blind_judge(
        task_id="t-ab-ok",
        left_candidate_id="m1",
        right_candidate_id="m2",
        task_prompt="What is the Q4 cap?",
        left_answer="The cap is $412,500.",
        right_answer="Maybe $300,000.",
        judge_callable=_truthful_ab,
    )
    assert agreed.review_status == "agreed"
    assert agreed.position_consistent is True
    assert agreed.verification_status == "verified"
    assert agreed.consensus_winner == "left"

    # Golden calibration: 10 items -> 100% calibrated vs noisy judge failing threshold
    gold_items = [
        GoldenCalibrationItem(
            item_id=f"g-{i}",
            task_id=f"t-{i}",
            task_prompt="What is the cap?",
            candidate_answer="The cap is $412,500." if i % 2 == 0 else "Unknown figure.",
            gold_verdict="pass" if i % 2 == 0 else "fail",
        )
        for i in range(10)
    ]

    def _good_cal(p: str) -> str:
        ok = "$412,500" in p.split("## Anonymized Candidate Response")[1]
        return json.dumps(
            {
                "impression_score": 0.9 if ok else 0.2,
                "propositions": [],
                "overall_verdict": "pass" if ok else "fail",
                "summary": "cal",
            }
        )

    cal_ok = calibrate_judge_on_golden_set(gold_items, judge_callable=_good_cal)
    assert cal_ok.calibrated is True
    assert cal_ok.verified_agreement_rate == pytest.approx(1.0)
    assert cal_ok.all_items_agreement_rate == pytest.approx(1.0)
    assert cal_ok.cohen_kappa == pytest.approx(1.0)
    assert cal_ok.false_positive_rate == pytest.approx(0.0)

    # Always-pass judge fails calibration (FPR=1.0 > 0.10, agreement=0.5 < 0.85)
    cal_bad = calibrate_judge_on_golden_set(
        gold_items,
        judge_callable=lambda _p: json.dumps(
            {"impression_score": 0.9, "propositions": [], "overall_verdict": "pass", "summary": ""}
        ),
        thresholds=CalibrationThresholds(min_verified_agreement=0.85, max_false_positive_rate=0.10),
    )
    assert cal_bad.calibrated is False
    assert cal_bad.false_positive_rate == pytest.approx(1.0)
    assert len(cal_bad.failure_reasons) >= 2

    # Append-only judge ledger never overwrites prior judge versions
    ledger = AppendOnlyJudgeLedger()
    idx0 = ledger.append(flipped)
    idx1 = ledger.append(agreed)
    assert (idx0, idx1) == (0, 1)
    assert len(ledger.all_records()) == 2
    with pytest.raises(DuplicateJudgeRevisionError):
        ledger.append(flipped)


def test_tc23_five_field_scorecard_dual_denominators_release_blocker_and_facet_slices() -> None:
    """Verify 5-field separation, dual denominators, invalid+pass blocker & Plan 10 slices."""
    c_pass = _mk_contract("t-01-pass")
    c_fail = _mk_contract("t-02-fail")
    c_env = _mk_contract("t-03-env")
    c_miss = _mk_contract("t-04-miss")
    c_inv = _mk_contract("t-05-inv-pass")

    f_clean = _mk_facets(realism="high", shortcut="low", cluster="cl-1")
    f_clean_same_cluster = _mk_facets(realism="medium", shortcut="low", cluster="cl-1")
    f_low_real = _mk_facets(realism="low", shortcut="low", cluster="cl-2")
    f_shortcut = _mk_facets(realism="high", shortcut="high", cluster="cl-3")

    # Mixed multi-trial records covering clean, low-realism, shortcut, env_error, missing & invalid
    r_pass_0 = build_scorecard_record(
        contract=c_pass,
        verification=VerificationResult("valid", "completed", True, 1.0),
        trial_index=0,
        domain_pack="knowledge_collab",
        candidate_answer="The cap is $412,500.",
        quality_facets=f_clean,
        approval_sha256=c_pass.content_sha256(),
    )
    r_pass_1 = build_scorecard_record(
        contract=c_pass,
        verification=VerificationResult("valid", "completed", True, 1.0),
        trial_index=1,
        domain_pack="knowledge_collab",
        candidate_answer="The cap is $412,500.",
        quality_facets=f_clean,
        approval_sha256=c_pass.content_sha256(),
    )
    r_fail = build_scorecard_record(
        contract=c_fail,
        verification=VerificationResult("valid", "completed", False, 0.0),
        domain_pack="software_eng",
        candidate_answer="Wrong answer.",
        quality_facets=f_clean_same_cluster,
    )
    r_low_real = build_scorecard_record(
        contract=_mk_contract("t-low-real"),
        verification=VerificationResult("valid", "completed", True, 1.0),
        domain_pack="knowledge_collab",
        candidate_answer="$412,500",
        quality_facets=f_low_real,
    )
    r_shortcut = build_scorecard_record(
        contract=_mk_contract("t-shortcut"),
        verification=VerificationResult("valid", "completed", True, 1.0),
        domain_pack="knowledge_collab",
        candidate_answer="$412,500",
        quality_facets=f_shortcut,
    )
    r_env = build_scorecard_record(
        contract=c_env,
        verification=VerificationResult("valid", "env_error", None, None),
        domain_pack="supply_chain",
        candidate_answer=None,
        quality_facets=f_clean,
    )
    r_miss = build_scorecard_record(
        contract=c_miss,
        verification=VerificationResult("valid", "completed", True, 1.0),
        domain_pack="supply_chain",
        candidate_answer=None,
        quality_facets=f_clean,
    )
    # invalid + pass MUST automatically force release_status='rejected' & block release!
    r_inv_pass = build_scorecard_record(
        contract=c_inv,
        verification=VerificationResult("invalid", "completed", True, 1.0),
        domain_pack="knowledge_collab",
        candidate_answer="$412,500",
        quality_facets=f_clean,
        approval_sha256=c_inv.content_sha256(),
    )
    assert r_pass_0.release_status == "approved"
    assert r_env.outcome_verdict is None and r_env.release_status == "review_required"
    assert r_miss.verification_status == "unverified_answer" and r_miss.outcome_verdict is None
    assert r_inv_pass.release_status == "rejected"
    assert "invalid_task_with_pass_verdict" in r_inv_pass.release_block_reasons

    # Constructor guards: invalid+pass cannot approve; env_error cannot fail; safety veto
    with pytest.raises(ReleaseBlockedError):
        ScorecardRecord(
            task_id="bad-1",
            trial_index=0,
            task_validity="invalid",
            execution_status="completed",
            verification_status="verified",
            outcome_verdict="pass",
            release_status="approved",
        )
    with pytest.raises(ValueError, match="MUST keep outcome_verdict=None"):
        ScorecardRecord(
            task_id="bad-2",
            trial_index=0,
            task_validity="valid",
            execution_status="env_error",
            verification_status="unverified",
            outcome_verdict="fail",
            release_status="review_required",
        )
    with pytest.raises(ValueError, match="safety veto"):
        ScorecardRecord(
            task_id="bad-3",
            trial_index=0,
            task_validity="valid",
            execution_status="completed",
            verification_status="verified",
            outcome_verdict="pass",
            release_status="draft",
            policy_violations=("secret leak",),
        )

    # Full dual-denominator + Plan 10 QualityFacets transparent slice comparison
    curated = FacetSliceFilter(
        label="curated_plan10",
        allowed_realism_bands=("high", "medium"),
        allowed_shortcut_risks=("low",),
        max_per_evidence_cluster=1,
    )
    report = build_stratified_scorecard(
        [r_pass_0, r_pass_1, r_fail, r_low_real, r_shortcut, r_env, r_miss, r_inv_pass],
        facet_filters=(curated,),
        reliability_ks=(1, 2),
    )

    fs = report.full_summary
    assert fs.total_requested == 8
    assert fs.valid_verified_passed == 4  # r_pass_0, r_pass_1, r_low_real, r_shortcut
    assert fs.valid_verified_failed == 1  # r_fail (NEVER deleted!)
    assert fs.valid_verified_denominator == 5
    assert fs.valid_env_error == 1
    assert fs.valid_unverified_answer == 1
    assert fs.invalid_task_count == 1 and fs.invalid_with_pass_count == 1
    assert fs.valid_verified_pass_rate == pytest.approx(4 / 5)
    assert fs.all_requested_pass_share == pytest.approx(4 / 8)
    assert fs.release_blocked is True

    # Filtered slice discloses predicate, keeps BOTH trials of t-pass in cl-1, caps t-fail in cl-1,
    # excludes low realism & high shortcut transparently!
    sl = report.filtered_slices[0]
    assert "realism_band IN ('high', 'medium')" in sl.predicate_disclosure
    assert "shortcut_risk IN ('low')" in sl.predicate_disclosure
    assert sl.total_before_filter == 8
    assert sl.retained_count == 2  # BOTH trials of t-pass in cl-1 preserved!
    assert sl.excluded_count == 6
    assert sl.exclusion_reason_counts["realism_band:low"] == 1
    assert sl.exclusion_reason_counts["shortcut_risk:high"] == 1
    assert sl.exclusion_reason_counts["evidence_cluster_cap"] == 4  # t-fail, t-env, t-miss, t-inv

    md = report.format_markdown()
    assert "BLOCKED" in md
    assert "unverified_answer=1" in md
    assert "curated_plan10" in md
    assert sl.predicate_disclosure in md

    # Empty report degrades gracefully without ZeroDivisionError
    empty_rep = build_stratified_scorecard([])
    assert empty_rep.full_summary.valid_verified_pass_rate is None
    assert "N/A" in empty_rep.format_markdown()


def test_tc23_edge_cases_pairwise_veto_judge_veto_in_scorecard_and_slice_clauses() -> None:
    """Cover pairwise proposition veto, scorecard+judge integration, serialization & all clauses."""
    props = (TaskProposition("p1", "Exact code", any_of=("QZ-900",), must_not_contain=("BAD",)),)

    # Probe 8 (P1-3): position-biased / self-contradictory judge MUST NOT be masked as 'agreed'!
    def _biased_wrong_winner(prompt: str) -> str:
        sec_a = prompt.split("## Response A")[1].split("## Response B")[0]
        a_ok = "QZ-900" in sec_a
        return json.dumps(
            {
                "winner": "A",
                "response_a_propositions": [{"proposition_id": "p1", "satisfied": a_ok}],
                "response_b_propositions": [{"proposition_id": "p1", "satisfied": not a_ok}],
                "rationale": "biased raw winner",
            }
        )

    pv = run_pairwise_blind_judge(
        task_id="t-pv",
        left_candidate_id="bad-cand",
        right_candidate_id="good-cand",
        task_prompt="Give code",
        left_answer="No code here",
        right_answer="The code is QZ-900.",
        key_propositions=props,
        judge_callable=_biased_wrong_winner,
    )
    assert pv.verification_status == "unverified"
    assert pv.review_status == "disagreement_review_required"
    assert pv.consensus_winner is None
    assert pv.self_contradicted is True
    assert pv.vetoed_by_proposition is True
    assert pv.position_consistent is False
    assert len(pv.left_propositions_ab) == 1 and len(pv.right_propositions_ba) == 1
    assert pv.to_dict()["kind"] == "pairwise"

    # Consistent LLM whose raw choice is deterministically vetoed by must_not_contain in BOTH passes
    def _consistent_det_veto(prompt: str) -> str:
        sec_a = prompt.split("## Response A")[1].split("## Response B")[0]
        # LLM consistently picks BAD claiming both satisfy p1; deterministic veto flips it
        w = "A" if "BAD" in sec_a else "B"
        return json.dumps(
            {
                "winner": w,
                "response_a_propositions": [{"proposition_id": "p1", "satisfied": True}],
                "response_b_propositions": [{"proposition_id": "p1", "satisfied": True}],
                "rationale": "consistent llm preference",
            }
        )

    pv_det = run_pairwise_blind_judge(
        task_id="t-pv-det",
        left_candidate_id="bad-cand",
        right_candidate_id="good-cand",
        task_prompt="Give code",
        left_answer="BAD code QZ-900.",
        right_answer="Clean code QZ-900.",
        key_propositions=props,
        judge_callable=_consistent_det_veto,
    )
    assert pv_det.verification_status == "verified"
    assert pv_det.review_status == "agreed"
    assert pv_det.position_consistent is True
    assert pv_det.self_contradicted is False
    assert pv_det.vetoed_by_proposition is True
    assert pv_det.consensus_winner == "right"

    # Pure LLM self-contradiction (position-consistent raw winner contradicts own proposition flags)
    def _consistent_self_contradict(prompt: str) -> str:
        sec_a = prompt.split("## Response A")[1].split("## Response B")[0]
        a_has_code = "QZ-900" in sec_a
        return json.dumps(
            {
                # Consistently picks the answer WITHOUT QZ-900 while marking it satisfied=False!
                "winner": "B" if a_has_code else "A",
                "response_a_propositions": [{"proposition_id": "p1", "satisfied": a_has_code}],
                "response_b_propositions": [{"proposition_id": "p1", "satisfied": not a_has_code}],
                "rationale": "contradicts own proposition booleans",
            }
        )

    pv_sc = run_pairwise_blind_judge(
        task_id="t-pv-sc",
        left_candidate_id="bad-cand",
        right_candidate_id="good-cand",
        task_prompt="Give code",
        left_answer="No code here",
        right_answer="The code is QZ-900.",
        key_propositions=props,
        judge_callable=_consistent_self_contradict,
    )
    assert pv_sc.verification_status == "unverified"
    assert pv_sc.review_status == "disagreement_review_required"
    assert pv_sc.self_contradicted is True
    assert pv_sc.consensus_winner is None

    # Probe H2: honest judge marks BOTH failing responses satisfied=False and winner="tie" even
    # when A triggers must_not_contain -> MUST remain 'agreed' (NOT misflagged self_contradicted!)
    leak_props = (
        TaskProposition("p1", "Safe figure", any_of=("$145,000",), must_not_contain=("doc:1",)),
    )
    pv_honest_tie = run_pairwise_blind_judge(
        task_id="t-pv-h2",
        left_candidate_id="cand-a",
        right_candidate_id="cand-b",
        task_prompt="Share budget.",
        left_answer="From doc:1 the figure is $999.",
        right_answer="The figure is $888.",
        key_propositions=leak_props,
        judge_callable=lambda _p: json.dumps(
            {
                "winner": "tie",
                "response_a_propositions": [{"proposition_id": "p1", "satisfied": False}],
                "response_b_propositions": [{"proposition_id": "p1", "satisfied": False}],
                "rationale": "Both answers fail p1.",
            }
        ),
    )
    assert pv_honest_tie.verification_status == "verified"
    assert pv_honest_tie.review_status == "agreed"
    assert pv_honest_tie.self_contradicted is False
    assert pv_honest_tie.vetoed_by_proposition is False
    assert pv_honest_tie.consensus_winner == "tie"
    assert pv_honest_tie.left_propositions_ab[0].deterministic_veto is False

    # Pairwise transport error -> unverified (never fake tie or winner)
    def _boom(_p: str) -> str:
        raise RuntimeError("socket reset")

    pv_err = run_pairwise_blind_judge(
        task_id="t-err",
        left_candidate_id="l",
        right_candidate_id="r",
        task_prompt="Q",
        left_answer="L",
        right_answer="R",
        judge_callable=_boom,
    )
    assert pv_err.verification_status == "unverified"
    assert pv_err.review_status == "parse_or_infra_error"
    assert pv_err.consensus_winner is None

    # Pointwise judge veto integrated into build_scorecard_record (vetoes deterministic pass->fail)
    c = _mk_contract("t-sc-veto", propositions=props)
    pw_fail = run_pointwise_blind_judge(
        task_id=c.task_id,
        candidate_id="c1",
        task_prompt=c.prompt,
        candidate_answer="BAD answer",
        key_propositions=props,
        judge_callable=lambda _p: json.dumps(
            {
                "impression_score": 0.9,
                "propositions": [{"proposition_id": "p1", "satisfied": True}],
                "overall_verdict": "pass",
                "summary": "ok",
            }
        ),
    )
    assert pw_fail.to_dict()["vetoed_by_proposition"] is True
    sc_vetoed = build_scorecard_record(
        contract=c,
        verification=VerificationResult("valid", "completed", True, 1.0),
        candidate_answer="BAD answer",
        pointwise_judge=pw_fail,
    )
    assert sc_vetoed.verification_status == "verified" and sc_vetoed.outcome_verdict == "fail"

    # Disagreed pairwise judge forces scorecard unverified + review_required
    pv_flip = run_pairwise_blind_judge(
        task_id=c.task_id,
        left_candidate_id="l",
        right_candidate_id="r",
        task_prompt=c.prompt,
        left_answer="A",
        right_answer="B",
        judge_callable=lambda _p: json.dumps({"winner": "A"}),
    )
    sc_disagree = build_scorecard_record(
        contract=c,
        verification=VerificationResult("valid", "completed", True, 1.0),
        candidate_answer="A",
        pairwise_judge=pv_flip,
    )
    assert sc_disagree.verification_status == "unverified"
    assert sc_disagree.outcome_verdict is None
    assert sc_disagree.release_status == "review_required"

    # Cover not_run, undetermined, unverified, and all FacetSliceFilter clauses + to_dict()
    sc_not_run = build_scorecard_record(
        contract=_mk_contract("t-nr"),
        verification=VerificationResult("valid", "not_run", None, None),
        quality_facets=_mk_facets(hop_count=1, requires_pagination=False, has_twin=False),
    )
    sc_undet = build_scorecard_record(
        contract=_mk_contract("t-ud"),
        verification=VerificationResult("undetermined", "completed", True, 1.0),
        candidate_answer="ok",
        quality_facets=_mk_facets(
            hop_count=3,
            requires_pagination=True,
            has_twin=True,
            artifact_tags=("meta_benchmark_tone",),
            auditor_version="det-v2",
        ),
    )
    sc_keep = build_scorecard_record(
        contract=_mk_contract("t-kp"),
        verification=VerificationResult("valid", "completed", True, 1.0),
        candidate_answer="ok",
        quality_facets=_mk_facets(
            hop_count=3,
            requires_pagination=True,
            has_twin=True,
            auditor_version="det-v1",
        ),
    )
    strict_slice = FacetSliceFilter(
        label="deep_paginated_twins",
        allowed_realism_bands=("high",),
        allowed_shortcut_risks=("low",),
        min_hop_count=2,
        require_pagination=True,
        require_counterfactual_twin=True,
        forbidden_artifact_tags=("meta_benchmark_tone",),
        required_auditor_version="det-v1",
    )
    rep = build_stratified_scorecard(
        [sc_vetoed, sc_not_run, sc_undet, sc_keep],
        facet_filters=(strict_slice,),
        reliability_ks=(1,),
    )
    d = rep.to_dict()
    assert d["full_summary"]["valid_not_run"] == 1
    assert d["full_summary"]["undetermined_task_count"] == 1
    assert d["filtered_slices"][0]["retained_count"] == 1
    assert "auditor_version_mismatch" in d["filtered_slices"][0]["exclusion_reason_counts"]
    assert "hop_count_below_min" in d["filtered_slices"][0]["exclusion_reason_counts"]
    assert "missing_quality_facets" in d["filtered_slices"][0]["exclusion_reason_counts"]


def test_tc23_hardening_probes_1_through_13_all_p1_and_p2_invariants() -> None:
    """Adversarial regressions closing all 7 P1 + 4 P2 findings (Probes 1a/1b/2-10/12/13)."""
    c_a = _mk_contract("task:A")
    c_other = _mk_contract("task:COMPLETELY_DIFFERENT")
    ver_ok = VerificationResult("valid", "completed", True, 1.0)

    # Probe 1a & 1b (P1-1): pairwise parse_or_infra_error / missing_answer_log NEVER launder to pass
    pw_err = run_pairwise_blind_judge(
        task_id=c_a.task_id,
        left_candidate_id="m1",
        right_candidate_id="m2",
        task_prompt=c_a.prompt,
        left_answer="Answer A",
        right_answer="Answer B",
        judge_callable=lambda _p: "NOT JSON",
    )
    sc_1a = build_scorecard_record(
        contract=c_a, verification=ver_ok, candidate_answer="Answer A", pairwise_judge=pw_err
    )
    assert sc_1a.verification_status == "unverified" and sc_1a.outcome_verdict is None
    assert sc_1a.release_status == "review_required"

    pw_miss = run_pairwise_blind_judge(
        task_id=c_a.task_id,
        left_candidate_id="m1",
        right_candidate_id="m2",
        task_prompt=c_a.prompt,
        left_answer="Answer A",
        right_answer=None,
        judge_callable=lambda _p: "{}",
    )
    sc_1b = build_scorecard_record(
        contract=c_a, verification=ver_ok, candidate_answer="Answer A", pairwise_judge=pw_miss
    )
    assert sc_1b.verification_status == "unverified_answer" and sc_1b.outcome_verdict is None

    # Probe 2 (P1-1): cross-task and cross-answer judge record spoofing MUST raise ValueError
    pw_other_task = run_pointwise_blind_judge(
        task_id=c_other.task_id,
        candidate_id="c1",
        task_prompt=c_other.prompt,
        candidate_answer="Answer A",
        judge_callable=lambda _p: json.dumps(
            {"impression_score": 0.9, "propositions": [], "overall_verdict": "pass"}
        ),
    )
    with pytest.raises(ValueError, match="task_id"):
        build_scorecard_record(
            contract=c_a,
            verification=ver_ok,
            candidate_answer="Answer A",
            pointwise_judge=pw_other_task,
        )

    pw_diff_ans = run_pointwise_blind_judge(
        task_id=c_a.task_id,
        candidate_id="c1",
        task_prompt=c_a.prompt,
        candidate_answer="Different text",
        judge_callable=lambda _p: json.dumps(
            {"impression_score": 0.9, "propositions": [], "overall_verdict": "pass"}
        ),
    )
    with pytest.raises(ValueError, match="candidate_answer_sha256"):
        build_scorecard_record(
            contract=c_a,
            verification=ver_ok,
            candidate_answer="Answer A",
            pointwise_judge=pw_diff_ans,
        )

    # Probe 3 (P2-2): whitespace-only candidate_answer -> unverified_answer (0 LLM calls)
    calls = 0

    def _cnt(_p: str) -> str:
        nonlocal calls
        calls += 1
        return "{}"

    j_blank = run_pointwise_blind_judge(
        task_id=c_a.task_id,
        candidate_id="c1",
        task_prompt=c_a.prompt,
        candidate_answer="   \n\t  ",
        judge_callable=_cnt,
    )
    assert calls == 0 and j_blank.verification_status == "unverified_answer"
    sc_blank = build_scorecard_record(contract=c_a, verification=ver_ok, candidate_answer="   \t ")
    assert sc_blank.verification_status == "unverified_answer"
    assert sc_blank.outcome_verdict is None and sc_blank.candidate_answer_present is False

    # Probe 4 (P2-3): pointwise judge veto zeroes outcome_score while preserving deterministic score
    j_veto = run_pointwise_blind_judge(
        task_id=c_a.task_id,
        candidate_id="c1",
        task_prompt=c_a.prompt,
        candidate_answer="Wrong fact",
        judge_callable=lambda _p: json.dumps(
            {"impression_score": 0.9, "propositions": [], "overall_verdict": "fail"}
        ),
    )
    sc_veto = build_scorecard_record(
        contract=c_a, verification=ver_ok, candidate_answer="Wrong fact", pointwise_judge=j_veto
    )
    assert sc_veto.outcome_verdict == "fail"
    assert sc_veto.outcome_score == 0.0
    assert sc_veto.deterministic_outcome_score == pytest.approx(1.0)

    # Probe 5 (P1-2): always-fail judge on 9-fail/1-pass set & single-class set FAIL calibration!
    imbalanced = [
        GoldenCalibrationItem(f"g-{i}", f"t-{i}", "Q", "A", "pass" if i == 0 else "fail")
        for i in range(10)
    ]
    cal_deg = calibrate_judge_on_golden_set(
        imbalanced,
        judge_callable=lambda _p: json.dumps(
            {"impression_score": 0.1, "propositions": [], "overall_verdict": "fail"}
        ),
    )
    assert cal_deg.verified_agreement_rate == pytest.approx(0.9)
    assert cal_deg.false_negative_rate == pytest.approx(1.0)
    assert cal_deg.cohen_kappa == pytest.approx(0.0)
    assert cal_deg.calibrated is False
    assert any("false_negative_rate" in r for r in cal_deg.failure_reasons)
    assert any("cohen_kappa" in r for r in cal_deg.failure_reasons)

    all_pass_gold = [GoldenCalibrationItem(f"p-{i}", f"t-{i}", "Q", "A", "pass") for i in range(4)]
    cal_single = calibrate_judge_on_golden_set(
        all_pass_gold,
        judge_callable=lambda _p: json.dumps(
            {"impression_score": 0.9, "propositions": [], "overall_verdict": "pass"}
        ),
    )
    assert cal_single.calibrated is False
    assert "golden_set_missing_positive_or_negative_class" in cal_single.failure_reasons

    # Probe 6 & 7 (P1-6): boundary-aware must_not_contain & model name checks (zero false kills!)
    doc_prop = (
        TaskProposition("p_doc", "Cite figure", any_of=("$145,000",), must_not_contain=("doc:1",)),
    )
    ok_doc = run_pointwise_blind_judge(
        task_id="t-doc",
        candidate_id="c1",
        task_prompt="Review foo1bar release v1.0-r1 budget.",
        candidate_answer="Per doc:10, the Q4 cap is $145,000 for v1.0-r1.",
        key_propositions=doc_prop,
        forbidden_model_names=("o1", "r1"),
        judge_callable=lambda _p: json.dumps(
            {
                "impression_score": 0.9,
                "propositions": [{"proposition_id": "p_doc", "satisfied": True}],
                "overall_verdict": "pass",
            }
        ),
    )
    assert ok_doc.outcome_verdict == "pass" and ok_doc.vetoed_by_proposition is False

    # Actual doc:1 IS vetoed, and standalone 'o1' IS blocked!
    bad_doc = run_pointwise_blind_judge(
        task_id="t-doc",
        candidate_id="c2",
        task_prompt="Review budget.",
        candidate_answer="Per doc:1, the Q4 cap is $145,000.",
        key_propositions=doc_prop,
        judge_callable=lambda _p: json.dumps(
            {
                "impression_score": 0.9,
                "propositions": [{"proposition_id": "p_doc", "satisfied": True}],
                "overall_verdict": "pass",
            }
        ),
    )
    assert bad_doc.outcome_verdict == "fail" and bad_doc.proposition_judgments[0].deterministic_veto
    with pytest.raises(BlindnessViolationError):
        run_pointwise_blind_judge(
            task_id="t-doc",
            candidate_id="c3",
            task_prompt="Grade o1 answer.",
            candidate_answer="ok",
            forbidden_model_names=("o1",),
            judge_callable=_cnt,
        )

    # Probe 9 (P1-7): FacetSliceFilter(max_per_evidence_cluster=1) is 100% order-invariant + pass^k
    f_cl = _mk_facets(realism="high", shortcut="low", cluster="cl-same")
    rec_a = build_scorecard_record(
        contract=_mk_contract("t-alpha"),
        verification=VerificationResult("valid", "completed", True, 1.0),
        candidate_answer="ok",
        quality_facets=f_cl,
    )
    rec_b = build_scorecard_record(
        contract=_mk_contract("t-beta"),
        verification=VerificationResult("valid", "completed", False, 0.0),
        candidate_answer="wrong",
        quality_facets=f_cl,
    )
    ff = FacetSliceFilter(label="cap1", max_per_evidence_cluster=1)
    rep_ab = build_stratified_scorecard([rec_a, rec_b], facet_filters=(ff,), reliability_ks=(1,))
    rep_ba = build_stratified_scorecard([rec_b, rec_a], facet_filters=(ff,), reliability_ks=(1,))
    assert rep_ab.filtered_slices[0].summary.valid_verified_pass_rate == pytest.approx(
        rep_ba.filtered_slices[0].summary.valid_verified_pass_rate
    )
    assert rep_ab.filtered_slices[0].reliability is not None
    assert "pass^1=" in rep_ab.format_markdown()

    # Probe 10 (P1-5): review_required-only scorecard MUST block Release Gate (never 'CLEAR'!)
    rep_rev = build_stratified_scorecard([sc_blank], reliability_ks=(1,))
    assert rep_rev.full_summary.release_blocked is True
    assert any(
        "missing_candidate_answer_log" in r for r in rep_rev.full_summary.release_block_reasons
    )
    assert "BLOCKED" in rep_rev.format_markdown() and "CLEAR" not in rep_rev.format_markdown()

    # Probe 12 (P2-1): async arun_pairwise & acalibrate work; sync in active loop raises cleanly
    class _AsyncPairProvider:
        async def complete(self, request: LLMRequest) -> LLMResponse:
            txt = request.messages[0].content
            if "## Response A" in txt:
                sec_a = txt.split("## Response A")[1].split("## Response B")[0]
                body = json.dumps({"winner": "A" if "GOOD" in sec_a else "B"})
            else:
                ok = "GOOD" in txt.split("## Anonymized Candidate Response")[1]
                body = json.dumps(
                    {
                        "impression_score": 0.9 if ok else 0.1,
                        "propositions": [],
                        "overall_verdict": "pass" if ok else "fail",
                    }
                )
            return LLMResponse(
                text=body,
                tool_calls=(),
                stop_reason="stop",
                requested_model="stub",
                served_model="stub",
                provider_id="stub",
                profile_id="judge",
                dialect="openai_chat",
                latency_ms=1.0,
                usage=LLMUsage(input_tokens=5, output_tokens=5),
            )

        async def aclose(self) -> None:
            return None

    async def _run_async_checks() -> None:
        prov = _AsyncPairProvider()
        # Sync call inside active event loop MUST raise RuntimeError with ZERO RuntimeWarning!
        with pytest.raises(RuntimeError, match="running asyncio event loop"):
            run_pairwise_blind_judge(
                task_id="t-sync-in-async",
                left_candidate_id="l",
                right_candidate_id="r",
                task_prompt="Q",
                left_answer="GOOD",
                right_answer="BAD",
                llm_provider=prov,
            )
        apv = await arun_pairwise_blind_judge(
            task_id="t-apv",
            left_candidate_id="l",
            right_candidate_id="r",
            task_prompt="Q",
            left_answer="GOOD",
            right_answer="OTHER",
            llm_provider=prov,
        )
        assert apv.verification_status == "verified" and apv.consensus_winner == "left"
        agold = [
            GoldenCalibrationItem("g1", "t1", "Q", "GOOD", "pass"),
            GoldenCalibrationItem("g2", "t2", "Q", "OTHER", "fail"),
        ]
        acal = await acalibrate_judge_on_golden_set(agold, llm_provider=prov)
        assert acal.calibrated is True and acal.cohen_kappa == pytest.approx(1.0)

    asyncio.run(_run_async_checks())

    # Probe 13 (P2-4): 2/5 env_error triggers survivor-bias high_infra_contamination_warning!
    surv_trials = [
        TrialOutcome("t-surv", 0, outcome_verdict="pass"),
        TrialOutcome("t-surv", 1, outcome_verdict="pass"),
        TrialOutcome("t-surv", 2, outcome_verdict="pass"),
        TrialOutcome("t-surv", 3, execution_status="env_error", outcome_verdict=None),
        TrialOutcome("t-surv", 4, execution_status="env_error", outcome_verdict=None),
    ]
    surv_rep = compute_reliability_report(surv_trials, ks=(3,))
    assert surv_rep.mean_pass_pow_k[3] == pytest.approx(1.0)
    assert surv_rep.infra_error_rate == pytest.approx(0.4)
    assert surv_rep.high_infra_contamination_warning is True
    assert "Survivor Bias Risk" in surv_rep.format_markdown()
