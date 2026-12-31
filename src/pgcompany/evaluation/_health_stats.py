"""Finite-population sampling, 4-branch Korn–Graubard FPC-Wilson, Manski bounds & diversity math.

Pure zero-DB, zero-LLM statistical engine backing five-dimensional organization health reports:
1. Small-population census boundary: ``N == 0`` -> empty (``None``), ``1 <= N < 30`` -> 100%
   census (exact zero sampling error when parse failures == 0), ``N >= 30`` -> stratified FPC
   allocation ``n(N) = ceil(n0 / (1 + (n0 - 1) / N))``.
2. Deterministic SHA-256 intra-stratum ordering (zero global RNG, 100% reproducible).
3. Four-branch Korn–Graubard FPC-Wilson 95% sampling CI (zero division-by-zero when stratified
   variance vanishes despite unsampled strata; strict ``0 <= low <= p_hat <= high <= 1``).
4. Explicit parse-failure separation & Manski worst-case non-response bounds — including
   100%-failed strata (``n_h_eff == 0``) preserved in ``uncovered_strata`` and contributing full
   weight ``N_h / N`` to global Manski bound width.
5. Exact finite-population hypergeometric 95% one-sided zero-event upper bound via ``Fraction``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal
from uuid import UUID

Z95: float = 1.959963984540054
DEFAULT_SAMPLE_N0: int = 385
DEFAULT_SMALL_N_THRESHOLD: int = 30

SamplingMode = Literal["empty", "census_small_n", "stratified_fpc"]


def _validate_positive_int(value: int, name: str, *, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


def fpc_sample_size(
    pop_n: int,
    *,
    n0: int = DEFAULT_SAMPLE_N0,
    small_n_threshold: int = DEFAULT_SMALL_N_THRESHOLD,
    max_budget: int | None = None,
) -> tuple[int, SamplingMode]:
    """Compute finite-population sample size and exact ``SamplingMode``."""
    _validate_positive_int(pop_n, "pop_n", minimum=0)
    _validate_positive_int(n0, "n0", minimum=1)
    _validate_positive_int(small_n_threshold, "small_n_threshold", minimum=1)
    if max_budget is not None:
        _validate_positive_int(max_budget, "max_budget", minimum=1)

    if pop_n == 0:
        return 0, "empty"
    if pop_n < small_n_threshold and (max_budget is None or max_budget >= pop_n):
        return pop_n, "census_small_n"
    n_fpc = math.ceil(n0 / (1.0 + (n0 - 1.0) / pop_n))
    target = min(pop_n, max(2, n_fpc))
    if max_budget is not None:
        target = min(target, max_budget)
    return target, "stratified_fpc"


def allocate_stratified_sample_sizes(
    stratum_pops: Mapping[str, int],
    *,
    n0: int = DEFAULT_SAMPLE_N0,
    small_n_threshold: int = DEFAULT_SMALL_N_THRESHOLD,
    max_budget: int | None = None,
    min_stratum_census: int = 5,
) -> tuple[dict[str, int], SamplingMode]:
    """Deterministically allocate sample sizes ``n_h`` across non-empty strata."""
    clean: dict[str, int] = {}
    for key in sorted(stratum_pops):
        nh = stratum_pops[key]
        _validate_positive_int(nh, f"stratum_pops[{key!r}]", minimum=0)
        if nh > 0:
            clean[key] = nh

    big_n = sum(clean.values())
    target_total, mode = fpc_sample_size(
        big_n, n0=n0, small_n_threshold=small_n_threshold, max_budget=max_budget
    )
    if mode == "empty":
        return {}, "empty"
    if target_total >= big_n:
        return dict(clean), mode

    alloc: dict[str, int] = {k: 0 for k in clean}
    remaining = target_total

    # Guarantee at least min(N_h, 2) per stratum whenever budget permits (defined variance denom)
    min_floor_total = sum(min(nh, 2) for nh in clean.values())
    if remaining >= min_floor_total:
        for k, nh in clean.items():
            base = min(nh, 2)
            alloc[k] = base
            remaining -= base
    else:
        for k in sorted(clean, key=lambda s: (-clean[s], s)):
            if remaining <= 0:
                break
            alloc[k] = 1
            remaining -= 1
        if remaining <= 0:
            return alloc, mode

    # Prioritize full census of small strata when remaining budget comfortably covers them
    for cutoff in (min_stratum_census, small_n_threshold - 1):
        small_keys = [k for k, nh in clean.items() if nh <= cutoff and alloc[k] < nh]
        needed = sum(clean[k] - alloc[k] for k in small_keys)
        if needed > 0 and needed <= remaining:
            for k in small_keys:
                remaining -= clean[k] - alloc[k]
                alloc[k] = clean[k]

    # Distribute remaining budget proportionally via Hamilton largest-remainder method
    while remaining > 0:
        open_keys = [k for k, nh in clean.items() if alloc[k] < nh]
        if not open_keys:
            break
        open_pop = sum(clean[k] for k in open_keys)
        quotas = {k: remaining * (clean[k] / open_pop) for k in open_keys}
        added = 0
        for k in open_keys:
            inc = min(clean[k] - alloc[k], int(math.floor(quotas[k])))
            alloc[k] += inc
            added += inc
        remaining -= added
        if remaining <= 0:
            break
        rem_open = [k for k in open_keys if alloc[k] < clean[k]]
        rem_open.sort(key=lambda s: (-(quotas[s] - math.floor(quotas[s])), s))
        for k in rem_open:
            if remaining <= 0:
                break
            alloc[k] += 1
            remaining -= 1

    return alloc, mode


def deterministic_sample_rank_key(
    *,
    company_id: UUID,
    sample_seed: str,
    stratum_key: str,
    item_key: str,
) -> str:
    """Deterministic SHA-256 rank key for reproducible intra-stratum sampling."""
    payload = f"{company_id}:{sample_seed}:{stratum_key}:{item_key}".encode()
    return hashlib.sha256(payload).hexdigest()


def select_deterministic_stratified_sample[T](
    items_by_stratum: Mapping[str, Sequence[tuple[str, T]]],
    sample_sizes: Mapping[str, int],
    *,
    company_id: UUID,
    sample_seed: str,
) -> dict[str, tuple[T, ...]]:
    """Select first ``n_h`` items per stratum ordered by deterministic SHA-256 digest."""
    out: dict[str, tuple[T, ...]] = {}
    for stratum in sorted(sample_sizes):
        n_take = sample_sizes[stratum]
        candidates = list(items_by_stratum.get(stratum, ()))
        if n_take <= 0 or not candidates:
            out[stratum] = ()
            continue
        ranked = sorted(
            candidates,
            key=lambda pair: (
                deterministic_sample_rank_key(
                    company_id=company_id,
                    sample_seed=sample_seed,
                    stratum_key=stratum,
                    item_key=pair[0],
                ),
                pair[0],
            ),
        )
        out[stratum] = tuple(item for _key, item in ranked[:n_take])
    return out


def _wilson_from_n_eq(p: float, n_eq: float) -> tuple[float, float]:
    z2 = Z95 * Z95
    denom = 1.0 + z2 / n_eq
    center = (p + z2 / (2.0 * n_eq)) / denom
    radicand = max(0.0, (p * (1.0 - p)) / n_eq + z2 / (4.0 * n_eq * n_eq))
    half = (Z95 * math.sqrt(radicand)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def wilson_fpc_ci(pop_n: int, n_eff: int, k: int) -> tuple[float, float] | None:
    """Single-stratum FPC-Wilson 95% sampling interval (strictly inside ``[0, 1]``)."""
    if pop_n <= 0 or n_eff <= 0:
        return None
    if k < 0 or k > n_eff:
        raise ValueError(f"k={k} must be in [0, n_eff={n_eff}]")
    p = k / n_eff
    if n_eff >= pop_n:
        return (p, p)
    f = (n_eff - 1.0) / (pop_n - 1.0) if pop_n > 1 else 1.0
    n_eq = n_eff / max(1e-12, 1.0 - f)
    lo, hi = _wilson_from_n_eq(p, n_eq)
    return (min(lo, p), max(hi, p))


def manski_bounds(sampled_n: int, k: int, m_fail: int) -> tuple[float, float] | None:
    """Single-stratum Manski worst-case non-response bounds ``[k/n, (k+m_fail)/n]``."""
    if sampled_n <= 0:
        return None
    if k < 0 or m_fail < 0 or k + m_fail > sampled_n:
        raise ValueError(f"Invalid counts k={k}, m_fail={m_fail}, sampled_n={sampled_n}")
    return (k / sampled_n, (k + m_fail) / sampled_n)


def exact_hypergeom_zero_upper_95(pop_n: int, n_eff: int) -> float:
    """Exact finite-population hypergeometric 95% one-sided upper bound when ``k == 0``."""
    if pop_n <= 0 or n_eff <= 0:
        return 1.0
    if n_eff >= pop_n:
        return 0.0
    denom = math.comb(pop_n, n_eff)
    threshold = Fraction(1, 20)
    k_max = 0
    for big_k in range(1, pop_n - n_eff + 1):
        prob_zero = Fraction(math.comb(pop_n - big_k, n_eff), denom)
        if prob_zero >= threshold:
            k_max = big_k
        else:
            break
    return k_max / pop_n


@dataclass(frozen=True)
class StratumCategoryInput:
    """Per-stratum sample and classification counts for one target behavior category."""

    stratum_key: str
    population_n: int
    sampled_n: int
    valid_classified_n: int
    parse_failure_n: int
    category_hits_k: int

    def __post_init__(self) -> None:
        if self.population_n < 0 or self.sampled_n < 0:
            raise ValueError("population_n and sampled_n must be non-negative")
        if self.sampled_n > self.population_n:
            raise ValueError("sampled_n cannot exceed population_n")
        if self.valid_classified_n < 0 or self.parse_failure_n < 0:
            raise ValueError("valid_classified_n and parse_failure_n must be non-negative")
        if self.valid_classified_n + self.parse_failure_n != self.sampled_n:
            raise ValueError("valid_classified_n + parse_failure_n must equal sampled_n")
        if self.category_hits_k < 0 or self.category_hits_k > self.valid_classified_n:
            raise ValueError("category_hits_k must be in [0, valid_classified_n]")


@dataclass(frozen=True)
class StratifiedProportionEstimate:
    """Horvitz–Thompson estimate with 4-branch Korn–Graubard 95% CI & global Manski bounds."""

    total_population_n: int
    covered_population_n: int
    covered_population_share: float | None
    uncovered_strata: tuple[str, ...]
    uncovered_population_share: float | None
    total_sampled_n: int
    total_valid_classified_n: int
    total_parse_failure_n: int
    parse_failure_rate: float | None
    missingness_exceeds_5pct: bool
    conditional_point_estimate: float | None
    sampling_ci_95: tuple[float, float] | None
    manski_bounds: tuple[float, float] | None
    zero_event_hypergeom_upper_95: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_population_n": self.total_population_n,
            "covered_population_n": self.covered_population_n,
            "covered_population_share": self.covered_population_share,
            "uncovered_strata": list(self.uncovered_strata),
            "uncovered_population_share": self.uncovered_population_share,
            "total_sampled_n": self.total_sampled_n,
            "total_valid_classified_n": self.total_valid_classified_n,
            "total_parse_failure_n": self.total_parse_failure_n,
            "parse_failure_rate": self.parse_failure_rate,
            "missingness_exceeds_5pct": self.missingness_exceeds_5pct,
            "conditional_point_estimate": self.conditional_point_estimate,
            "sampling_ci_95": list(self.sampling_ci_95)
            if self.sampling_ci_95 is not None
            else None,
            "manski_bounds": list(self.manski_bounds) if self.manski_bounds is not None else None,
            "zero_event_hypergeom_upper_95": self.zero_event_hypergeom_upper_95,
        }


def compute_stratified_proportion_estimate(
    strata: Sequence[StratumCategoryInput],
) -> StratifiedProportionEstimate:
    """Compute stratified proportion, 4-branch Korn–Graubard 95% CI, and full-population Manski.

    Crucial extreme-missingness guard: if a non-empty stratum has 100% parse failures
    (``valid_classified_n == 0``), it is NEVER silently dropped from ``total_population_n``;
    it is listed in ``uncovered_strata`` and contributes its full weight ``N_h / N`` to the
    global Manski worst-case bound width.
    """
    non_empty = [s for s in strata if s.population_n > 0]
    total_n = sum(s.population_n for s in non_empty)
    total_samp = sum(s.sampled_n for s in non_empty)
    total_eff = sum(s.valid_classified_n for s in non_empty)
    total_fail = sum(s.parse_failure_n for s in non_empty)
    fail_rate = (total_fail / total_samp) if total_samp > 0 else None

    if total_n == 0:
        return StratifiedProportionEstimate(
            total_population_n=0,
            covered_population_n=0,
            covered_population_share=None,
            uncovered_strata=(),
            uncovered_population_share=None,
            total_sampled_n=0,
            total_valid_classified_n=0,
            total_parse_failure_n=0,
            parse_failure_rate=None,
            missingness_exceeds_5pct=False,
            conditional_point_estimate=None,
            sampling_ci_95=None,
            manski_bounds=None,
            zero_event_hypergeom_upper_95=None,
        )

    covered = [s for s in non_empty if s.valid_classified_n > 0]
    uncovered = tuple(sorted(s.stratum_key for s in non_empty if s.valid_classified_n == 0))
    covered_n = sum(s.population_n for s in covered)
    uncovered_n = total_n - covered_n

    # Global stratified Manski worst-case bounds across ALL N_h (including uncovered strata!)
    m_lo = 0.0
    m_hi = 0.0
    for s in non_empty:
        w = s.population_n / total_n
        if s.valid_classified_n == 0 or s.sampled_n == 0:
            # 100% failed / unsampled stratum contributes [0, 1] -> full N_h / N to upper bound!
            m_hi += w
        else:
            m_lo += w * (s.category_hits_k / s.sampled_n)
            m_hi += w * ((s.category_hits_k + s.parse_failure_n) / s.sampled_n)
    global_manski = (max(0.0, min(1.0, m_lo)), max(0.0, min(1.0, m_hi)))

    if not covered:
        return StratifiedProportionEstimate(
            total_population_n=total_n,
            covered_population_n=0,
            covered_population_share=0.0,
            uncovered_strata=uncovered,
            uncovered_population_share=1.0,
            total_sampled_n=total_samp,
            total_valid_classified_n=0,
            total_parse_failure_n=total_fail,
            parse_failure_rate=fail_rate,
            missingness_exceeds_5pct=bool(fail_rate is not None and fail_rate > 0.05),
            conditional_point_estimate=None,
            sampling_ci_95=None,
            manski_bounds=global_manski,
            zero_event_hypergeom_upper_95=None,
        )

    # Horvitz-Thompson point estimate & 4-branch Korn-Graubard CI on covered population
    p_st = sum(
        (s.population_n / covered_n) * (s.category_hits_k / s.valid_classified_n) for s in covered
    )
    cov_eff = sum(s.valid_classified_n for s in covered)
    total_hits = sum(s.category_hits_k for s in covered)

    if len(covered) == 1:
        s0 = covered[0]
        ci = wilson_fpc_ci(s0.population_n, s0.valid_classified_n, s0.category_hits_k)
    elif all(s.valid_classified_n >= s.population_n for s in covered):
        # Branch 1: full census across all covered strata
        ci = (p_st, p_st)
    else:
        var_fpc = 0.0
        for s in covered:
            w = s.population_n / covered_n
            ph = s.category_hits_k / s.valid_classified_n
            if s.valid_classified_n >= s.population_n:
                continue
            fpc = (s.population_n - s.valid_classified_n) / s.population_n
            inner = (
                (ph * (1.0 - ph)) / (s.valid_classified_n - 1.0)
                if s.valid_classified_n >= 2
                else 0.25
            )
            var_fpc += (w * w) * fpc * inner

        if 0.0 < p_st < 1.0 and var_fpc > 0.0:
            # Branch 2: interior p_st with positive stratified variance
            n_eq = (p_st * (1.0 - p_st)) / var_fpc
            lo, hi = _wilson_from_n_eq(p_st, n_eq)
            ci = (min(lo, p_st), max(hi, p_st))
        else:
            # Branch 3 (endpoint p_st in {0, 1}) & Branch 4 (0 < p_st < 1 with var_fpc == 0
            # despite unsampled units): conservative pooled FPC Wilson (never ZeroDivisionError!)
            f_tot = (cov_eff - 1.0) / (covered_n - 1.0) if covered_n > 1 else 1.0
            n_eq_0 = cov_eff / max(1e-12, 1.0 - f_tot)
            lo, hi = _wilson_from_n_eq(p_st, n_eq_0)
            ci = (min(lo, p_st), max(hi, p_st))

    zero_upper = exact_hypergeom_zero_upper_95(covered_n, cov_eff) if total_hits == 0 else None

    return StratifiedProportionEstimate(
        total_population_n=total_n,
        covered_population_n=covered_n,
        covered_population_share=covered_n / total_n,
        uncovered_strata=uncovered,
        uncovered_population_share=uncovered_n / total_n,
        total_sampled_n=total_samp,
        total_valid_classified_n=total_eff,
        total_parse_failure_n=total_fail,
        parse_failure_rate=fail_rate,
        missingness_exceeds_5pct=bool(fail_rate is not None and fail_rate > 0.05),
        conditional_point_estimate=p_st,
        sampling_ci_95=ci,
        manski_bounds=global_manski,
        zero_event_hypergeom_upper_95=zero_upper,
    )


def normalized_gini(counts: Sequence[int]) -> float | None:
    """Exact Gini inequality coefficient in ``[0.0, 1.0]`` over non-negative actor counts."""
    n = len(counts)
    if n == 0:
        return None
    if any(c < 0 for c in counts):
        raise ValueError("Gini counts must be non-negative")
    total = sum(counts)
    if total == 0:
        return None
    if n == 1:
        return 0.0
    ordered = sorted(counts)
    weighted = sum((2 * (i + 1) - n - 1) * val for i, val in enumerate(ordered))
    return max(0.0, min(1.0, weighted / (n * total)))


def _jsd_base2(p_map: Mapping[str, float], q_map: Mapping[str, float]) -> float:
    keys = set(p_map) | set(q_map)
    div = 0.0
    for k in keys:
        p = p_map.get(k, 0.0)
        q = q_map.get(k, 0.0)
        m = 0.5 * (p + q)
        if p > 0.0 and m > 0.0:
            div += 0.5 * p * math.log2(p / m)
        if q > 0.0 and m > 0.0:
            div += 0.5 * q * math.log2(q / m)
    return max(0.0, min(1.0, div))


def mean_pairwise_jsd(distributions: Sequence[Mapping[str, int]]) -> float | None:
    """Mean pairwise base-2 Jensen–Shannon divergence in ``[0.0, 1.0]`` across acting actors."""
    normed: list[dict[str, float]] = []
    for dist in distributions:
        tot = sum(v for v in dist.values() if v > 0)
        if tot > 0:
            normed.append({k: v / tot for k, v in dist.items() if v > 0})
    m = len(normed)
    if m < 2:
        return None
    pair_sum = 0.0
    pair_cnt = 0
    for i in range(m):
        for j in range(i + 1, m):
            pair_sum += _jsd_base2(normed[i], normed[j])
            pair_cnt += 1
    return pair_sum / pair_cnt


def normalized_shannon_entropy(counts: Mapping[str, int]) -> float | None:
    """Normalized Shannon entropy ``H / ln(K)`` in ``[0.0, 1.0]`` across positive counts."""
    pos = [v for v in counts.values() if v > 0]
    total = sum(pos)
    if total == 0:
        return None
    k = len(pos)
    if k == 1:
        return 0.0
    h = -sum((v / total) * math.log(v / total) for v in pos)
    return max(0.0, min(1.0, h / math.log(k)))


__all__ = [
    "DEFAULT_SAMPLE_N0",
    "DEFAULT_SMALL_N_THRESHOLD",
    "Z95",
    "SamplingMode",
    "StratifiedProportionEstimate",
    "StratumCategoryInput",
    "allocate_stratified_sample_sizes",
    "compute_stratified_proportion_estimate",
    "deterministic_sample_rank_key",
    "exact_hypergeom_zero_upper_95",
    "fpc_sample_size",
    "manski_bounds",
    "mean_pairwise_jsd",
    "normalized_gini",
    "normalized_shannon_entropy",
    "select_deterministic_stratified_sample",
    "wilson_fpc_ci",
]
