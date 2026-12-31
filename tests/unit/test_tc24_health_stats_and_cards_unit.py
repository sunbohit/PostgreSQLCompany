"""Offline unit tests for TC-24 statistics, B4 classifier, pathologies, & zero-kernel isolation."""

from __future__ import annotations

import asyncio
import json
import math
import random
import subprocess
import sys
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from pgcompany.contracts.llm import (
    LLMBudgetExceededError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMUsage,
)
from pgcompany.evaluation._health_behavior import (
    BEHAVIOR_CLASSIFIER_PROMPT,
    DEFAULT_BEHAVIOR_CATEGORIES,
    arun_behavior_taxonomy_audit,
    build_health_instrument_version,
    run_behavior_taxonomy_audit,
)
from pgcompany.evaluation._health_cards import (
    COMMUNICATION_ENTITY_TYPES,
    COMMUNICATION_TOOL_NAMES,
)
from pgcompany.evaluation._health_pathologies import (
    assert_no_composite_score_keys,
    detect_pathological_flags,
)
from pgcompany.evaluation._health_stats import (
    StratumCategoryInput,
    allocate_stratified_sample_sizes,
    compute_stratified_proportion_estimate,
    exact_hypergeom_zero_upper_95,
    exact_stratified_hypergeom_zero_upper_95,
    fpc_sample_size,
    mean_pairwise_jsd,
    normalized_gini,
    normalized_shannon_entropy,
    select_deterministic_stratified_sample,
    wilson_fpc_ci,
)
from pgcompany.evaluation.health_report import (
    HealthMetricReading,
    InstrumentVersionMismatchError,
    MetricDefinitionCard,
    build_metric_trend_series,
)
from pgcompany.store.health_queries import BehaviorPopulationRow


class _StubAsyncLLMProvider:
    """Offline async LLMProvider stub for testing B4 classification & sync loop guard."""

    def __init__(self, outputs: list[str]) -> None:
        self._outputs = list(outputs)
        self.calls: int = 0

    async def complete(self, request: LLMRequest) -> LLMResponse:
        idx = self.calls
        self.calls += 1
        out = self._outputs[idx % len(self._outputs)]
        return LLMResponse(
            text=out,
            tool_calls=(),
            stop_reason="stop",
            requested_model="stub-b4-model",
            served_model="stub-b4-model",
            provider_id="stub",
            profile_id="stub-b4",
            dialect="stub",
            latency_ms=1.0,
            usage=LLMUsage(input_tokens=20, output_tokens=10),
        )

    async def aclose(self) -> None:
        return None


def _make_pop_rows(
    n: int, *, role_a: str = "Engineer", role_b: str = "Analyst"
) -> list[BehaviorPopulationRow]:
    now = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    rows: list[BehaviorPopulationRow] = []
    for i in range(1, n + 1):
        role = role_a if i <= (n // 2 or 1) else role_b
        rows.append(
            BehaviorPopulationRow(
                action_id=i,
                actor_id=f"actor:{role.lower()}_{i}",
                role_title=role,
                tool_name="post_message" if i % 2 == 0 else "create_doc",
                entity_type="message" if i % 2 == 0 else "doc",
                action_summary=f"Action #{i} on deliverable",
                at_sim_time=now,
            )
        )
    return rows


def test_fpc_sample_size_and_small_n_boundaries() -> None:
    assert fpc_sample_size(0) == (0, "empty")
    assert fpc_sample_size(1) == (1, "census_small_n")
    assert fpc_sample_size(12) == (12, "census_small_n")
    assert fpc_sample_size(25) == (25, "census_small_n")
    assert fpc_sample_size(29) == (29, "census_small_n")
    # N=200, n0=385 -> ceil(385*200 / (385+199)) = ceil(131.849) = 132
    assert fpc_sample_size(200, n0=385) == (132, "stratified_fpc")
    assert fpc_sample_size(10_000, n0=385) == (371, "stratified_fpc")
    # Budget cap respected
    assert fpc_sample_size(200, n0=385, max_budget=50) == (50, "stratified_fpc")

    with pytest.raises(ValueError, match="pop_n"):
        fpc_sample_size(-1)
    with pytest.raises(ValueError, match="n0"):
        fpc_sample_size(100, n0=0)


def test_small_n_census_and_parse_failure_never_folded_into_zero() -> None:
    """N=25 census with 20% parse failure (5/25) keeps denominator=20 and Manski width=0.20."""
    cid = uuid4()
    rows = _make_pop_rows(25)
    # Every 5th call returns malformed output -> exactly 5/25 = 20% parse failures;
    # among 20 valid calls, first 10 are 'artifact_delivery' and next 10 'proactive_coordination'.
    call_idx = 0

    def _clf(_prompt: str) -> str:
        nonlocal call_idx
        call_idx += 1
        if call_idx % 5 == 0:
            return "NOT VALID JSON AT ALL"
        valid_so_far = call_idx - (call_idx // 5)
        cat = "artifact_delivery" if valid_so_far <= 10 else "proactive_coordination"
        return json.dumps({"category": cat, "rationale": "unit test"})

    audit = run_behavior_taxonomy_audit(
        rows,
        company_id=cid,
        behavior_classifier=_clf,
        sample_seed="small-n-seed",
    )
    assert audit.sampling_mode == "census_small_n"
    assert audit.total_population_n == 25
    assert audit.sampled_count == 25
    assert audit.valid_classified_count == 20
    assert audit.parse_failure_count == 5
    assert audit.parse_failure_rate == pytest.approx(0.20)
    assert audit.missingness_exceeds_5pct is True
    assert audit.uncovered_strata == ()

    deliv = audit.category_estimates["artifact_delivery"]
    # Point estimate is computed over valid classified items (NOT folded into 0 as 10/25=0.40)
    assert deliv.conditional_point_estimate is not None
    assert deliv.conditional_point_estimate > 0.401
    # Manski bounds strictly contain point estimate and have width == 0.20 (5/25 missingness)
    assert deliv.manski_bounds is not None
    m_lo, m_hi = deliv.manski_bounds
    assert m_lo <= deliv.conditional_point_estimate <= m_hi
    assert (m_hi - m_lo) == pytest.approx(0.20, abs=1e-6)


def test_empty_population_returns_none_estimates() -> None:
    audit = run_behavior_taxonomy_audit([], company_id=uuid4())
    assert audit.sampling_mode == "empty"
    assert audit.total_population_n == 0
    assert audit.sampled_count == 0
    assert audit.parse_failure_rate is None
    assert audit.category_estimates == {}


def test_stratified_fpc_zero_events_exact_hypergeom_and_branch4_korn_graubard() -> None:
    """Verify exact hypergeometric upper 95% (0.12 for N=100,n=20) & KG Branch 4 no div-by-zero."""
    # Exact hypergeometric upper 95% bound for N=100, n=20, k=0 -> 12/100 = 0.12
    # Check: C(88, 20)/C(100, 20) = 0.0566 > 0.05; C(87, 20)/C(100, 20) = 0.0439 <= 0.05
    assert exact_hypergeom_zero_upper_95(100, 20) == pytest.approx(0.12)
    assert exact_hypergeom_zero_upper_95(10, 10) == 0.0

    # Wilson FPC at k=0 produces a positive non-zero upper bound when n < N
    ci = wilson_fpc_ci(pop_n=100, n_eff=20, k=0)
    assert ci is not None
    lo, hi = ci
    assert lo == 0.0
    assert hi > 0.05

    # Korn-Graubard Branch 4: Stratum A census 10/10 hits (var_A = 0),
    # Stratum B sampled 0/20 out of N=100 (var_B = 0, but f_B < 1 -> unsampled units exist!)
    # Overall p_st = 10 / 110 in (0, 1), total var_fpc == 0.0! Must NOT divide by zero!
    est = compute_stratified_proportion_estimate(
        (
            StratumCategoryInput("A", 10, 10, 10, 0, 10),
            StratumCategoryInput("B", 100, 20, 20, 0, 0),
        ),
    )
    assert est.conditional_point_estimate is not None
    assert est.conditional_point_estimate == pytest.approx(10.0 / 110.0)
    assert est.sampling_ci_95 is not None
    ci_lo, ci_hi = est.sampling_ci_95
    assert 0.0 <= ci_lo < est.conditional_point_estimate < ci_hi <= 1.0


def test_100pct_failed_non_empty_stratum_preserved_in_uncovered_and_manski() -> None:
    """A non-empty stratum with 100% parse failure is NEVER silently dropped from total N."""
    est = compute_stratified_proportion_estimate(
        (
            # Stratum A: 40% of pop, 50% hit rate among 20 valid
            StratumCategoryInput("A", 40, 20, 20, 0, 10),
            # Stratum B: 60% of pop, 100% parse failure (valid_classified_n == 0)!
            StratumCategoryInput("B", 60, 20, 0, 20, 0),
        ),
    )
    assert est.total_population_n == 100
    assert est.uncovered_strata == ("B",)
    assert est.uncovered_population_share == pytest.approx(0.60)
    # Conditional point estimate over covered strata (Stratum A only): 10/20 = 0.50
    assert est.conditional_point_estimate == pytest.approx(0.50)
    # Manski bounds include FULL 60% weight of uncovered Stratum B:
    # Low = (40 * 0.5 + 60 * 0.0) / 100 = 0.20; High = (40 * 0.5 + 60 * 1.0) / 100 = 0.80
    assert est.manski_bounds is not None
    assert est.manski_bounds[0] == pytest.approx(0.20)
    assert est.manski_bounds[1] == pytest.approx(0.80)


def test_deterministic_stratified_sampling_invariant_to_input_order() -> None:
    cid = UUID("11111111-2222-3333-4444-555555555555")
    alloc, mode = allocate_stratified_sample_sizes({"Eng": 120, "Ops": 80}, n0=385)
    assert mode == "stratified_fpc"
    assert sum(alloc.values()) == 132

    items_fwd = {
        "Eng": [(f"id-{i}", i) for i in range(120)],
        "Ops": [(f"op-{i}", i) for i in range(80)],
    }
    items_rev = {"Eng": list(reversed(items_fwd["Eng"])), "Ops": list(reversed(items_fwd["Ops"]))}
    s1 = select_deterministic_stratified_sample(
        items_fwd, alloc, company_id=cid, sample_seed="seed-x"
    )
    s2 = select_deterministic_stratified_sample(
        items_rev, alloc, company_id=cid, sample_seed="seed-x"
    )
    assert s1 == s2

    # Tight budget between len(strata) and 2*len(strata) uses full budget (never drops remainder!)
    alloc_tight, _ = allocate_stratified_sample_sizes({"A": 50, "B": 50, "C": 50}, max_budget=5)
    assert sum(alloc_tight.values()) == 5
    assert sorted(alloc_tight.values()) == [1, 2, 2]
    # Ultra-tight budget < len(strata) allocates cleanly without exceeding budget
    alloc_ultra, _ = allocate_stratified_sample_sizes({"A": 50, "B": 40, "C": 30}, max_budget=2)
    assert alloc_ultra == {"A": 1, "B": 1, "C": 0}


def test_gini_jsd_and_normalized_entropy_math() -> None:
    assert normalized_gini([]) is None
    assert normalized_gini([5, 5, 5, 5]) == pytest.approx(0.0)
    assert normalized_gini([0, 10]) == pytest.approx(1.0)
    assert normalized_gini([0, 0, 0, 10]) == pytest.approx(1.0)
    assert normalized_gini([0] * 49 + [10]) == pytest.approx(1.0)

    assert mean_pairwise_jsd([{"a": 5, "b": 5}, {"a": 10, "b": 10}]) == pytest.approx(0.0)
    assert mean_pairwise_jsd([{"a": 5}, {"b": 5}]) == pytest.approx(1.0)
    assert mean_pairwise_jsd([{"a": 5}]) is None

    assert normalized_shannon_entropy({}) is None
    assert normalized_shannon_entropy({"doc": 10}) == 0.0
    assert normalized_shannon_entropy({"doc": 5, "msg": 5, "task": 5}) == pytest.approx(1.0)


def test_trend_series_blocks_instrument_version_mismatch_including_prompt_hash(
    tmp_path: Path,
) -> None:
    """Changing externalized B4 prompt mutates prompt_sha256 -> InstrumentVersionMismatchError."""
    cid = uuid4()
    rows = _make_pop_rows(10)

    def _ok(_p: str) -> str:
        return '{"category": "artifact_delivery"}'

    audit_v1 = run_behavior_taxonomy_audit(rows, company_id=cid, behavior_classifier=_ok)

    # Create a modified prompt override file (.md suffix!)
    override_file = tmp_path / f"{BEHAVIOR_CLASSIFIER_PROMPT}.md"
    override_file.parent.mkdir(parents=True, exist_ok=True)
    override_file.write_text(
        "Modified rubric v2: {{allowed_categories_json}} {{actor_role_title}} "
        "{{tool_name}} {{entity_type}} {{action_summary}}",
        encoding="utf-8",
    )
    audit_v2 = run_behavior_taxonomy_audit(
        rows,
        company_id=cid,
        behavior_classifier=_ok,
        prompt_override_dir=tmp_path,
    )
    assert audit_v1.prompt_sha256 != audit_v2.prompt_sha256
    assert audit_v1.instrument_version != audit_v2.instrument_version

    def _mk_reading(
        iv: str, val: float, mid: str = "B4_stratified_behavior_taxonomy_audit"
    ) -> HealthMetricReading:
        return HealthMetricReading(
            definition=MetricDefinitionCard(
                metric_id=mid,
                dimension="behavioral_realism",
                metric_name="B4",
                population_and_window="w",
                numerator_and_denominator="n/d",
                exclusions_and_instrument=f"e; {iv}",
                provenance_tier="derived_hypothesis",
                instrument_version=iv,
            ),
            numerator=10,
            denominator=10,
            value=val,
            unit="ratio",
        )

    r1 = _mk_reading(audit_v1.instrument_version, 0.5)
    r1b = _mk_reading(audit_v1.instrument_version, 0.6)
    r2 = _mk_reading(audit_v2.instrument_version, 0.7)

    series = build_metric_trend_series([r1, r1b])
    assert series.values == (0.5, 0.6)

    with pytest.raises(InstrumentVersionMismatchError, match="incompatible instrument_version"):
        build_metric_trend_series([r1, r2])

    with pytest.raises(ValueError, match="different metric_ids"):
        build_metric_trend_series([r1, _mk_reading(audit_v1.instrument_version, 0.5, mid="M1")])


def test_zero_composite_score_guard_and_all_seven_pathologies() -> None:
    assert_no_composite_score_keys({"structural_health": [{"value": 0.0}]})
    with pytest.raises(ValueError, match="Forbidden composite-score key"):
        assert_no_composite_score_keys({"nested": [{"realism_score": 88.5}]})
    with pytest.raises(ValueError, match="Forbidden composite-score key"):
        assert_no_composite_score_keys({"overall_health_score": 0.9})

    # Trigger all 7 pathological fingerprints
    flags = detect_pathological_flags(
        lifecycle_state="finished",
        s1_cycles=1,
        s2_acl_violations=0,
        s3_version_violations=0,
        s4_ref_violations=0,
        s5_bm25_lag=3,
        p1_true_blockage_rate=0.5,
        p1_reasonable_wait_count=0,
        p3_zero_delay_ratio=0.90,
        b1b_people_acts_total=2,
        b2_mean_pairwise_jsd=0.01,
        active_internal_actors=6,
        b3_spin_rate=0.25,
        m1_substantive_rate=0.40,
        m2_multiversion_ratio=0.0,
        m3_shown_receipt_rate=0.05,
        t1_verified_tasks=20,
        t1_unique_clusters=1,
        r1_long_doc_count=0,
        r3_revocation_count=0,
        r5_live_entity_count=10,
        system_seed_live_cnt=9,
        all_live_entity_cnt=10,
    )
    codes = {f.flag_id for f in flags}
    assert codes == {
        "PATHO-01",
        "PATHO-02",
        "PATHO-03",
        "PATHO-04",
        "PATHO-05",
        "PATHO-06",
        "PATHO-07",
    }

    # Healthy company triggers ZERO pathological flags
    healthy = detect_pathological_flags(
        lifecycle_state="finished",
        s1_cycles=0,
        s2_acl_violations=0,
        s3_version_violations=0,
        s4_ref_violations=0,
        s5_bm25_lag=0,
        p1_true_blockage_rate=0.0,
        p1_reasonable_wait_count=3,
        p3_zero_delay_ratio=0.05,
        b1b_people_acts_total=40,
        b2_mean_pairwise_jsd=0.35,
        active_internal_actors=8,
        b3_spin_rate=0.02,
        m1_substantive_rate=0.92,
        m2_multiversion_ratio=0.30,
        m3_shown_receipt_rate=0.55,
        t1_verified_tasks=18,
        t1_unique_clusters=12,
        r1_long_doc_count=4,
        r3_revocation_count=2,
        r5_live_entity_count=60,
        system_seed_live_cnt=10,
        all_live_entity_cnt=60,
    )
    assert healthy == ()


def test_async_behavior_audit_and_sync_loop_guard_zero_runtime_warning() -> None:
    """Async B4 audit parses fenced JSON & sync LLM path rejects active loop with 0 warnings."""
    cid = uuid4()
    rows = _make_pop_rows(5)
    provider = _StubAsyncLLMProvider(
        [
            '```json\n{"category": "artifact_delivery"}\n```',
            '{"category": "proactive_coordination"}',
            '{"category": "unknown_invented_label"}',  # parse failure!
            '{"category": "governance_or_review"}',
            "broken",  # parse failure!
        ]
    )

    async def _run() -> None:
        # Calling sync path inside running loop must raise cleanly with ZERO RuntimeWarning
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(RuntimeError, match="asyncio event loop"):
                run_behavior_taxonomy_audit(
                    rows,
                    company_id=cid,
                    behavior_llm_provider=provider,
                )
        rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert not rt_warns, f"Unexpected RuntimeWarning: {rt_warns}"
        assert provider.calls == 0

        # Async path works cleanly
        audit = await arun_behavior_taxonomy_audit(
            rows,
            company_id=cid,
            behavior_llm_provider=provider,
            behavior_classifier_id="stub-b4",
        )
        assert audit.classifier_enabled is True
        assert audit.valid_classified_count == 3
        assert audit.parse_failure_count == 2
        assert audit.parse_failure_rate == pytest.approx(0.40)
        assert "stub-b4" in audit.instrument_version
        assert audit.prompt_sha256 is not None
        assert audit.prompt_sha256[:12] in audit.instrument_version
        assert len(audit.category_estimates) == len(DEFAULT_BEHAVIOR_CATEGORIES)

    asyncio.run(_run())


def test_build_health_instrument_version_validation() -> None:
    iv = build_health_instrument_version("pgcompany-health-v1")
    assert iv == "pgcompany-health-v1"
    with pytest.raises(ValueError, match="non-empty"):
        build_health_instrument_version("   ")
    with pytest.raises(ValueError, match="finite"):
        HealthMetricReading(
            definition=MetricDefinitionCard(
                metric_id="M1",
                dimension="material_usability",
                metric_name="M1",
                population_and_window="w",
                numerator_and_denominator="n/d",
                exclusions_and_instrument="e",
                provenance_tier="derived_hypothesis",
                instrument_version=iv,
            ),
            numerator=1,
            denominator=1,
            value=math.nan,
            unit="ratio",
        )


def test_health_report_runtime_imports_zero_kernel_operations_or_agents() -> None:
    """Subprocess hard proof: importing health_report loads 0 kernel/operations/agents modules."""
    code = (
        "import sys; "
        "import pgcompany.evaluation.health_report; "
        "bad = sorted(m for m in sys.modules "
        "if m.startswith(('pgcompany.kernel', 'pgcompany.operations', 'pgcompany.agents'))); "
        "assert not bad, f'Forbidden runtime imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Isolation check failed: {proc.stderr}"


def test_p0_stratified_korn_graubard_no_variance_collapse_and_monte_carlo_coverage() -> None:
    """P0: Boundary unsampled strata inject Jeffreys floor + cap -> >= 93% 95% MC coverage."""
    # Exact counterexample: large stratum hits k=0 while small stratum has interior variance
    est = compute_stratified_proportion_estimate(
        (
            StratumCategoryInput("exec", 10, 4, 4, 0, 2),
            StratumCategoryInput("staff", 1000, 20, 20, 0, 0),
        )
    )
    assert est.sampling_ci_95 is not None
    lo, hi = est.sampling_ci_95
    assert lo <= 0.0545 <= hi, f"Variance collapsed! CI={(lo, hi)} missed true p=0.0545"

    # Fixed-seed 1,000-trial exact finite-population Monte Carlo coverage check
    rng = random.Random(20261231)  # noqa: S311
    scenarios = (
        ("sparse_5pct", ((10, 4, 5), (1000, 20, 50))),
        ("ultra_sparse_1pct", ((10, 4, 5), (1000, 20, 10))),
        ("balanced_mid", ((200, 30, 60), (200, 30, 140))),
        ("huge_census_tiny_unsampled", ((1000, 1000, 0), (10, 2, 5))),
    )
    for label, spec in scenarios:
        true_p = sum(big_k for _n, _s, big_k in spec) / sum(n for n, _s, _k in spec)
        covered_cnt = 0
        trials = 1_000
        for _ in range(trials):
            inputs: list[StratumCategoryInput] = []
            for idx, (pop_n, samp_n, big_k) in enumerate(spec):
                rem_k, rem_n, hits = big_k, pop_n, 0
                for _j in range(samp_n):
                    if rng.randrange(rem_n) < rem_k:
                        hits += 1
                        rem_k -= 1
                    rem_n -= 1
                inputs.append(StratumCategoryInput(f"s{idx}", pop_n, samp_n, samp_n, 0, hits))
            ci = compute_stratified_proportion_estimate(inputs).sampling_ci_95
            assert ci is not None
            if ci[0] <= true_p <= ci[1]:
                covered_cnt += 1
        cov = covered_cnt / trials
        assert cov >= 0.93, f"Scenario {label} undercovered: {cov:.4f} < 0.93"


def test_p1_stratified_hypergeom_zero_upper_exact_and_fast() -> None:
    """P1: Unequal-weight stratified zero-event upper bound is exact (0.70) & fast (< 5 ms)."""
    est = compute_stratified_proportion_estimate(
        (
            StratumCategoryInput("census_small", 10, 10, 10, 0, 0),
            StratumCategoryInput("under_sampled_big", 100, 2, 2, 0, 0),
        )
    )
    assert est.zero_event_hypergeom_upper_95 == pytest.approx(77 / 110)
    assert exact_stratified_hypergeom_zero_upper_95([(10, 10), (100, 2)]) == pytest.approx(0.70)

    t0 = time.perf_counter()
    u_big = exact_hypergeom_zero_upper_95(50_000, 5)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert 0.44 < u_big < 0.46
    assert elapsed_ms < 5.0, f"N=50_000, n=5 took {elapsed_ms:.2f} ms (>= 5 ms)"


def test_p1_joint_95_bounds_encloses_sampling_ci_and_manski() -> None:
    """P1: joint_95_bounds strictly encloses both sampling_ci_95 and sample manski_bounds."""
    est = compute_stratified_proportion_estimate((StratumCategoryInput("all", 100, 20, 16, 4, 8),))
    assert est.sampling_ci_95 is not None
    assert est.manski_bounds is not None
    assert est.manski_bounds == pytest.approx((0.40, 0.60))
    assert est.joint_95_bounds is not None
    j_lo, j_hi = est.joint_95_bounds
    assert j_lo < est.sampling_ci_95[0] < est.manski_bounds[0]
    assert j_hi > est.sampling_ci_95[1] > est.manski_bounds[1]

    # Zero missingness -> joint_95_bounds equals sampling_ci_95
    clean = compute_stratified_proportion_estimate(
        (StratumCategoryInput("all", 100, 20, 20, 0, 8),)
    )
    assert clean.joint_95_bounds == clean.sampling_ci_95

    # Full census with missingness -> joint_95_bounds equals manski_bounds
    census = compute_stratified_proportion_estimate(
        (StratumCategoryInput("all", 20, 20, 16, 4, 8),)
    )
    assert census.joint_95_bounds == census.manski_bounds


def test_p1_b4_budget_error_propagates_and_p2_concurrency_and_categories_version() -> None:
    """P1/P2: LLMBudgetExceededError propagates; provider vs schema errors split; cats hashed."""
    cid = uuid4()
    rows = _make_pop_rows(8)

    # 1. Sync callable raising LLMBudgetExceededError MUST propagate (never swallowed!)
    def _boom_budget(_p: str) -> str:
        raise LLMBudgetExceededError("hard cap hit", company_id=cid, spent_usd=5.0)

    with pytest.raises(LLMBudgetExceededError, match="hard cap hit"):
        run_behavior_taxonomy_audit(rows, company_id=cid, behavior_classifier=_boom_budget)

    # 2. Programming error (TypeError) MUST propagate loudly
    def _boom_bug(_p: str) -> str:
        raise TypeError("unexpected programmer bug")

    with pytest.raises(TypeError, match="unexpected programmer bug"):
        run_behavior_taxonomy_audit(rows, company_id=cid, behavior_classifier=_boom_bug)

    # 3. Non-budget LLMTimeoutError is recorded cleanly under provider_error_count
    calls = 0

    def _mixed(_p: str) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise LLMTimeoutError("timeout")
        if calls == 2:
            return "not-json"
        return '{"category": "artifact_delivery"}'

    mixed_audit = run_behavior_taxonomy_audit(rows, company_id=cid, behavior_classifier=_mixed)
    assert mixed_audit.provider_error_count == 1
    assert mixed_audit.schema_parse_error_count == 1
    assert mixed_audit.parse_failure_count == 2
    assert mixed_audit.valid_classified_count == 6

    # 4. Changing behavior_categories mutates instrument_version -> blocks trend concatenation
    alt_audit = run_behavior_taxonomy_audit(
        rows,
        company_id=cid,
        behavior_classifier=lambda _p: '{"category": "cat_alpha"}',
        behavior_categories=("cat_alpha", "cat_beta"),
    )
    assert alt_audit.instrument_version != mixed_audit.instrument_version
    assert ":cats=" in alt_audit.instrument_version

    # 5. Async Semaphore concurrency & LLMBudgetExceededError propagation
    class _ConcurrentLLM:
        def __init__(self, *, fail_budget_at: int | None = None) -> None:
            self.in_flight = 0
            self.peak_in_flight = 0
            self.calls = 0
            self._fail_budget_at = fail_budget_at

        async def complete(self, request: LLMRequest) -> LLMResponse:
            self.calls += 1
            if self._fail_budget_at is not None and self.calls == self._fail_budget_at:
                raise LLMBudgetExceededError("async budget cap", company_id=cid)
            self.in_flight += 1
            self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
            await asyncio.sleep(0.02)
            self.in_flight -= 1
            return LLMResponse(
                text='{"category": "artifact_delivery"}',
                tool_calls=(),
                stop_reason="stop",
                requested_model="m",
                served_model="m",
                provider_id="stub",
                profile_id="p",
                dialect="stub",
                latency_ms=1.0,
                usage=LLMUsage(input_tokens=10, output_tokens=5),
            )

        async def aclose(self) -> None:
            return None

    async def _run_async() -> None:
        llm_ok = _ConcurrentLLM()
        res = await arun_behavior_taxonomy_audit(
            rows, company_id=cid, behavior_llm_provider=llm_ok, max_concurrency=4
        )
        assert res.valid_classified_count == 8
        assert 2 <= llm_ok.peak_in_flight <= 4

        llm_fail = _ConcurrentLLM(fail_budget_at=3)
        with pytest.raises(LLMBudgetExceededError, match="async budget cap"):
            await arun_behavior_taxonomy_audit(
                rows, company_id=cid, behavior_llm_provider=llm_fail, max_concurrency=4
            )

    asyncio.run(_run_async())


def test_p2_cross_domain_comm_sets_and_silent_roster_patho06() -> None:
    """P2: delete_document_comment excluded; cross-domain comms included; silent org -> PATHO-06."""
    assert "delete_document_comment" not in COMMUNICATION_TOOL_NAMES
    assert {"send_message", "comment_on_document", "submit_code_review", "issue_rfq"} <= (
        COMMUNICATION_TOOL_NAMES
    )
    assert {"message", "doc_comment", "code_review", "rfq", "vendor_quote"} <= (
        COMMUNICATION_ENTITY_TYPES
    )

    flags = detect_pathological_flags(
        lifecycle_state="finished",
        s1_cycles=0,
        s2_acl_violations=0,
        s3_version_violations=0,
        s4_ref_violations=0,
        s5_bm25_lag=0,
        p1_true_blockage_rate=0.0,
        p1_reasonable_wait_count=2,
        p3_zero_delay_ratio=0.1,
        b1b_people_acts_total=30,
        b2_mean_pairwise_jsd=1.0,  # 2 active actors using disjoint tools -> JSD=1.0!
        b2_active_participation_ratio=2 / 20,  # 18/20 employees silent!
        active_internal_actors=20,
        b3_spin_rate=0.0,
        m1_substantive_rate=0.95,
        m2_multiversion_ratio=0.30,
        m3_shown_receipt_rate=0.60,
        t1_verified_tasks=10,
        t1_unique_clusters=8,
        r1_long_doc_count=2,
        r3_revocation_count=1,
        r5_live_entity_count=40,
        system_seed_live_cnt=5,
        all_live_entity_cnt=40,
    )
    assert "PATHO-06" in {f.flag_id for f in flags}
