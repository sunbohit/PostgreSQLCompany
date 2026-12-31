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


def _log_p_zero_hypergeom(pop_n: int, n_eff: int, big_k: int) -> float:
    if big_k <= 0:
        return 0.0
    if big_k > pop_n - n_eff:
        return -math.inf
    return (math.lgamma(pop_n - big_k + 1) - math.lgamma(pop_n - big_k - n_eff + 1)) - (
        math.lgamma(pop_n + 1) - math.lgamma(pop_n - n_eff + 1)
    )


def _stratified_zero_feasible_95(pairs: Sequence[tuple[int, int]], ks: Sequence[int]) -> bool:
    """Exact ``20 * prod C(N_h - K_h, n_h) >= prod C(N_h, n_h)`` feasibility check."""
    for (pop_n, n_eff), big_k in zip(pairs, ks, strict=True):
        if big_k < 0 or big_k > pop_n - n_eff:
            return False
    if max((min(n_eff, pop_n - n_eff) for pop_n, n_eff in pairs), default=0) <= 5_000:
        num = 20
        den = 1
        for (pop_n, n_eff), big_k in zip(pairs, ks, strict=True):
            if big_k > 0:
                num *= math.comb(pop_n - big_k, n_eff)
                den *= math.comb(pop_n, n_eff)
        return num >= den
    total_log = sum(
        _log_p_zero_hypergeom(pop_n, n_eff, big_k)
        for (pop_n, n_eff), big_k in zip(pairs, ks, strict=True)
    )
    return total_log >= math.log(0.05) - 1e-12


def _count_steps_below_lambda(pop_n: int, n_eff: int, lam: float) -> int:
    """Closed-form count of ``j in [0, N-n-1]`` with ``ln((N-j)/(N-j-n)) <= lam``."""
    max_k = pop_n - n_eff
    if lam <= 0.0 or max_k <= 0:
        return 0
    if lam > 700.0:
        return max_k
    expm1 = math.expm1(lam)
    if expm1 <= 0.0:
        return 0
    max_j = max_k - (n_eff / expm1)
    if max_j < 0.0:
        return 0
    return max(0, min(max_k, int(math.floor(max_j)) + 1))


def exact_stratified_hypergeom_zero_upper_95(
    strata_nn: Sequence[tuple[int, int]],
) -> float:
    """Exact ``O(H log N)`` stratified 95% one-sided upper bound when total hits ``k == 0``.

    Exploits strict log-concavity of ``C(N_h - K_h, n_h) / C(N_h, n_h)`` (strictly increasing
    marginal log-cost ``ln((N_h - j) / (N_h - j - n_h))``) via closed-form ``lambda`` bisection
    and exact bigint ``math.comb`` boundary verification. Census strata (``n_h >= N_h``) lock
    ``K_h = 0``.
    """
    valid = [(pop_n, n_eff) for pop_n, n_eff in strata_nn if pop_n > 0]
    total_n = sum(pop_n for pop_n, _ in valid)
    if total_n <= 0:
        return 1.0
    if any(n_eff <= 0 for _, n_eff in valid):
        return 1.0
    unsampled = [(pop_n, n_eff) for pop_n, n_eff in valid if n_eff < pop_n]
    if not unsampled:
        return 0.0

    budget = -math.log(0.05)
    if len(unsampled) == 1:
        pop_n, n_eff = unsampled[0]
        lo, hi = 0, pop_n - n_eff
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if -_log_p_zero_hypergeom(pop_n, n_eff, mid) <= budget + 1e-12:
                lo = mid
            else:
                hi = mid - 1
        while lo < pop_n - n_eff and _stratified_zero_feasible_95([(pop_n, n_eff)], [lo + 1]):
            lo += 1
        while lo > 0 and not _stratified_zero_feasible_95([(pop_n, n_eff)], [lo]):
            lo -= 1
        return lo / total_n

    lo_l, hi_l = 0.0, budget + 1e-9
    for _ in range(70):
        mid_l = 0.5 * (lo_l + hi_l)
        cost = sum(
            -_log_p_zero_hypergeom(pop_n, n_eff, _count_steps_below_lambda(pop_n, n_eff, mid_l))
            for pop_n, n_eff in unsampled
        )
        if cost <= budget:
            lo_l = mid_l
        else:
            hi_l = mid_l

    ks = [max(0, _count_steps_below_lambda(pop_n, n_eff, lo_l) - 1) for pop_n, n_eff in unsampled]
    while not _stratified_zero_feasible_95(unsampled, ks):
        drop_i = max(
            (i for i, k in enumerate(ks) if k > 0),
            key=lambda i: math.log(
                (unsampled[i][0] - (ks[i] - 1)) / (unsampled[i][0] - (ks[i] - 1) - unsampled[i][1])
            ),
        )
        ks[drop_i] -= 1

    while True:
        cands = [
            (math.log((pop_n - big_k) / (pop_n - big_k - n_eff)), idx)
            for idx, ((pop_n, n_eff), big_k) in enumerate(zip(unsampled, ks, strict=True))
            if big_k < pop_n - n_eff
        ]
        if not cands:
            break
        cands.sort()
        added = False
        for _delta, idx in cands:
            ks[idx] += 1
            if _stratified_zero_feasible_95(unsampled, ks):
                added = True
                break
            ks[idx] -= 1
        if not added:
            break
    return sum(ks) / total_n


def exact_hypergeom_zero_upper_95(pop_n: int, n_eff: int) -> float:
    """Exact ``O(log N)`` finite-population hypergeometric 95% one-sided upper bound (``k==0``)."""
    if pop_n <= 0 or n_eff <= 0:
        return 1.0
    return exact_stratified_hypergeom_zero_upper_95([(pop_n, n_eff)])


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
    """Horvitz–Thompson estimate, boundary-safe Korn–Graubard 95% CI, Manski & joint 95% bounds.

    Field semantics:
    - ``sampling_ci_95``: 95% finite-population stratified sampling interval over covered valid
      observations (random sampling error only, conditional on non-missing items).
    - ``manski_bounds``: sample non-response point-estimate sensitivity bounds
      ``[p_low, p_high]`` (imputing parse failures / uncovered strata as 0 vs 1; excludes sampling
      variance).
    - ``joint_95_bounds``: Imbens–Manski joint 95% worst-case confidence bounds combining BOTH
      finite-population sampling error and non-random parse-failure / uncovered-stratum missingness
      (always encloses both ``manski_bounds`` and, when all strata are covered, ``sampling_ci_95``).
    """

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
    joint_95_bounds: tuple[float, float] | None = None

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
            "joint_95_bounds": list(self.joint_95_bounds)
            if self.joint_95_bounds is not None
            else None,
            "zero_event_hypergeom_upper_95": self.zero_event_hypergeom_upper_95,
        }


def _compute_stratified_ci_95(
    strata_nnk: Sequence[tuple[int, int, int]],
) -> tuple[float, float] | None:
    """Boundary-safe stratified Korn–Graubard 95% CI with Jeffreys pseudo-variance floor.

    Guards against large-stratum zero-hit variance collapse:
    1. Any unsampled stratum (``n_h < N_h``) at a degenerate boundary (``k_h in {0, n_h}`` or
       ``n_h == 1``) injects a Jeffreys conservative pseudo-variance floor
       ``p_tilde = (k_h + 0.5) / (n_h + 1)``, ``v_h = p_tilde * (1 - p_tilde) / n_h``.
    2. Whenever a boundary unsampled stratum exists (or ``p_st in {0, 1}``), ``n_eq`` is capped
       by ``min(covered_n, 1 / max_boundary(W_h * fpc_h / n_h))`` so small weights never inflate
       ``n_eq`` beyond the worst-case stratum's effective information.
    """
    valid = [(pop_n, n_h, k_h) for pop_n, n_h, k_h in strata_nnk if pop_n > 0 and n_h > 0]
    if not valid:
        return None
    covered_n = sum(pop_n for pop_n, _, _ in valid)
    p_st = sum((pop_n / covered_n) * (k_h / n_h) for pop_n, n_h, k_h in valid)

    if len(valid) == 1:
        pop_n, n_h, k_h = valid[0]
        return wilson_fpc_ci(pop_n, n_h, k_h)
    if all(n_h >= pop_n for pop_n, n_h, _ in valid):
        return (p_st, p_st)

    var_fpc = 0.0
    max_wf_over_n = 0.0
    max_boundary_wf_over_n = 0.0
    for pop_n, n_h, k_h in valid:
        w = pop_n / covered_n
        if n_h >= pop_n:
            continue
        fpc = (pop_n - n_h) / pop_n
        wf_n = (w * fpc) / n_h
        max_wf_over_n = max(max_wf_over_n, wf_n)
        if k_h == 0 or k_h == n_h or n_h == 1:
            max_boundary_wf_over_n = max(max_boundary_wf_over_n, wf_n)
            p_tilde = (k_h + 0.5) / (n_h + 1.0)
            inner = (p_tilde * (1.0 - p_tilde)) / n_h
        else:
            ph = k_h / n_h
            inner = (ph * (1.0 - ph)) / (n_h - 1.0)
        var_fpc += (w * w) * fpc * inner

    cap = float(covered_n)
    if max_boundary_wf_over_n > 0.0:
        cap = min(cap, 1.0 / max_boundary_wf_over_n)

    if 0.0 < p_st < 1.0 and var_fpc > 0.0:
        n_eq = min(cap, (p_st * (1.0 - p_st)) / var_fpc)
    else:
        n_eq = min(float(covered_n), 1.0 / max(1e-12, max_wf_over_n))
    lo, hi = _wilson_from_n_eq(p_st, n_eq)
    return (min(lo, p_st), max(hi, p_st))


def _compute_joint_95_bounds(
    non_empty: Sequence[StratumCategoryInput],
    *,
    total_n: int,
    global_manski: tuple[float, float],
    sampling_ci_95: tuple[float, float] | None,
    has_uncovered_strata: bool,
) -> tuple[float, float]:
    """Imbens–Manski joint 95% bounds combining sampling variance & non-response missingness."""
    if all(s.sampled_n >= s.population_n for s in non_empty):
        # Full census: zero random sampling variance -> exact deterministic Manski bounds
        return global_manski
    sampled_strata = [s for s in non_empty if s.sampled_n > 0]
    if not sampled_strata:
        return (0.0, 1.0)
    sampled_pop = sum(s.population_n for s in sampled_strata)
    unsampled_pop = total_n - sampled_pop
    ci_lo = _compute_stratified_ci_95(
        [(s.population_n, s.sampled_n, s.category_hits_k) for s in sampled_strata]
    )
    ci_hi = _compute_stratified_ci_95(
        [
            (s.population_n, s.sampled_n, s.category_hits_k + s.parse_failure_n)
            for s in sampled_strata
        ]
    )
    lo_raw = (sampled_pop / total_n) * (ci_lo[0] if ci_lo is not None else 0.0)
    hi_raw = (sampled_pop / total_n) * (ci_hi[1] if ci_hi is not None else 1.0) + (
        unsampled_pop / total_n
    )
    j_lo = min(lo_raw, global_manski[0])
    j_hi = max(hi_raw, global_manski[1])
    if not has_uncovered_strata and sampling_ci_95 is not None:
        j_lo = min(j_lo, sampling_ci_95[0])
        j_hi = max(j_hi, sampling_ci_95[1])
    # Never extend beyond hard deterministic counts already observed in the finite population
    det_lo = sum(s.category_hits_k for s in non_empty) / total_n
    det_hi = 1.0 - (sum(s.valid_classified_n - s.category_hits_k for s in non_empty) / total_n)
    return (max(det_lo, min(1.0, j_lo)), min(det_hi, max(0.0, j_hi)))


def compute_stratified_proportion_estimate(
    strata: Sequence[StratumCategoryInput],
) -> StratifiedProportionEstimate:
    """Compute stratified proportion, boundary-safe Korn–Graubard 95% CI, Manski & joint bounds.

    Crucial extreme-missingness guard: if a non-empty stratum has 100% parse failures
    (``valid_classified_n == 0``), it is NEVER silently dropped from ``total_population_n``;
    it is listed in ``uncovered_strata`` and contributes its full weight ``N_h / N`` to the
    global Manski and joint 95% worst-case bound widths.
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
            joint_95_bounds=None,
        )

    covered = [s for s in non_empty if s.valid_classified_n > 0]
    uncovered = tuple(sorted(s.stratum_key for s in non_empty if s.valid_classified_n == 0))
    covered_n = sum(s.population_n for s in covered)
    uncovered_n = total_n - covered_n

    # Global stratified Manski non-response point-estimate bounds across ALL N_h
    m_lo = 0.0
    m_hi = 0.0
    for s in non_empty:
        w = s.population_n / total_n
        if s.valid_classified_n == 0 or s.sampled_n == 0:
            m_hi += w
        else:
            m_lo += w * (s.category_hits_k / s.sampled_n)
            m_hi += w * ((s.category_hits_k + s.parse_failure_n) / s.sampled_n)
    global_manski = (max(0.0, min(1.0, m_lo)), max(0.0, min(1.0, m_hi)))

    if not covered:
        joint_uncov = _compute_joint_95_bounds(
            non_empty,
            total_n=total_n,
            global_manski=global_manski,
            sampling_ci_95=None,
            has_uncovered_strata=True,
        )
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
            joint_95_bounds=joint_uncov,
        )

    p_st = sum(
        (s.population_n / covered_n) * (s.category_hits_k / s.valid_classified_n) for s in covered
    )
    total_hits = sum(s.category_hits_k for s in covered)
    ci = _compute_stratified_ci_95(
        [(s.population_n, s.valid_classified_n, s.category_hits_k) for s in covered]
    )
    joint_bounds = _compute_joint_95_bounds(
        non_empty,
        total_n=total_n,
        global_manski=global_manski,
        sampling_ci_95=ci,
        has_uncovered_strata=bool(uncovered),
    )
    zero_upper = (
        exact_stratified_hypergeom_zero_upper_95(
            [(s.population_n, s.valid_classified_n) for s in covered]
        )
        if total_hits == 0
        else None
    )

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
        joint_95_bounds=joint_bounds,
    )


def normalized_gini(counts: Sequence[int]) -> float | None:
    """Small-sample normalized Gini coefficient ``(n / (n - 1)) * G`` in ``[0.0, 1.0]``.

    Comparable across company sizes: ``[0, ..., 0, X]`` yields ``1.0`` for every ``n >= 2``.
    """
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
    return max(0.0, min(1.0, weighted / ((n - 1) * total)))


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
    "exact_stratified_hypergeom_zero_upper_95",
    "fpc_sample_size",
    "manski_bounds",
    "mean_pairwise_jsd",
    "normalized_gini",
    "normalized_shannon_entropy",
    "select_deterministic_stratified_sample",
    "wilson_fpc_ci",
]
