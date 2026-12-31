"""Path 2 support: Marginal + Pairwise Joint Distribution Total Variation (TV) Controller (TC-22).

Hard invariants (Contract #3 & Acceptance #2):
1. Simultaneously constrains BOTH marginal distributions AND pairwise joint interaction
   distributions via exact Total Variation distance ``TV(P, Q) = 0.5 * sum(|P(x) - Q(x)|)``.
2. Always evaluates TV on the FINAL surviving usable delivered set using an **independent**
   re-classifier (never trusting pre-elimination generator labels).
3. ``DistributionTargetSpec`` is strictly immutable: when corpus supply cannot meet the
   target count or cell probabilities, delivers honestly short (``honest_short_delivery=True``)
   and discloses unmet cells — NEVER mutates the target distribution to fake ``TV=0``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_PROB_TOL = 1e-5


def _validate_prob_dist(label: str, dist: Mapping[Any, float]) -> None:
    if not dist:
        raise ValueError(f"{label} probability distribution must be non-empty")
    total = 0.0
    for k, v in dist.items():
        if not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0:
            raise ValueError(f"{label}[{k!r}] must be a finite float >= 0.0, got {v!r}")
        total += float(v)
    if abs(total - 1.0) > _PROB_TOL:
        raise ValueError(f"{label} probabilities must sum to 1.0, got {total:.6f}")


def compute_total_variation_distance[K: Hashable](
    p: Mapping[K, float],
    q: Mapping[K, float],
) -> float:
    """Exact Total Variation distance ``0.5 * sum_x |P(x) - Q(x)|`` in ``[0.0, 1.0]``."""
    _validate_prob_dist("P", p)
    _validate_prob_dist("Q", q)
    keys = set(p.keys()) | set(q.keys())
    tv = 0.5 * sum(abs(float(p.get(k, 0.0)) - float(q.get(k, 0.0))) for k in keys)
    return round(min(1.0, max(0.0, tv)), 12)


@dataclass(frozen=True)
class DistributionTargetSpec:
    """Immutable target marginal and pairwise joint distribution specification."""

    dimensions: tuple[str, ...]
    target_marginals: Mapping[str, Mapping[str, float]]
    target_joint_pairs: Mapping[tuple[str, str], Mapping[tuple[str, str], float]]
    target_total_count: int
    max_marginal_tv: float = 0.15
    max_joint_tv: float = 0.15

    def __post_init__(self) -> None:
        if not self.dimensions or len(set(self.dimensions)) != len(self.dimensions):
            raise ValueError("DistributionTargetSpec.dimensions must be unique and non-empty")
        if type(self.target_total_count) is not int or self.target_total_count < 1:
            raise ValueError("target_total_count must be an integer >= 1")
        if not (0.0 <= self.max_marginal_tv <= 1.0) or not (0.0 <= self.max_joint_tv <= 1.0):
            raise ValueError("TV thresholds must be within [0.0, 1.0]")
        dim_set = set(self.dimensions)
        for dim, mdist in self.target_marginals.items():
            if dim not in dim_set:
                raise ValueError(f"target_marginals references undeclared dimension {dim!r}")
            _validate_prob_dist(f"marginal[{dim}]", mdist)
        for pair, jdist in self.target_joint_pairs.items():
            d1, d2 = pair
            if d1 not in dim_set or d2 not in dim_set or d1 == d2:
                raise ValueError(f"target_joint_pairs has invalid dimension pair {pair!r}")
            _validate_prob_dist(f"joint[{d1},{d2}]", jdist)


@dataclass(frozen=True)
class DeliveredDistributionReport:
    """Honest post-elimination independent distribution audit report."""

    delivered_count: int
    target_total_count: int
    shortfall_count: int
    honest_short_delivery: bool
    observed_marginals: dict[str, dict[str, float]]
    observed_joint_pairs: dict[tuple[str, str], dict[tuple[str, str], float]]
    marginal_tv_by_dim: dict[str, float]
    joint_tv_by_pair: dict[tuple[str, str], float]
    max_marginal_tv: float
    max_joint_tv: float
    within_budget: bool
    unmet_cells: tuple[str, ...]
    violation_reasons: tuple[str, ...]
    reclassified_independently: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "delivered_count": self.delivered_count,
            "target_total_count": self.target_total_count,
            "shortfall_count": self.shortfall_count,
            "honest_short_delivery": self.honest_short_delivery,
            "observed_marginals": self.observed_marginals,
            "observed_joint_pairs": {
                f"{d1}__x__{d2}": {f"{v1}|{v2}": p for (v1, v2), p in cells.items()}
                for (d1, d2), cells in self.observed_joint_pairs.items()
            },
            "marginal_tv_by_dim": self.marginal_tv_by_dim,
            "joint_tv_by_pair": {
                f"{d1}__x__{d2}": tv for (d1, d2), tv in self.joint_tv_by_pair.items()
            },
            "max_marginal_tv": self.max_marginal_tv,
            "max_joint_tv": self.max_joint_tv,
            "within_budget": self.within_budget,
            "unmet_cells": list(self.unmet_cells),
            "violation_reasons": list(self.violation_reasons),
            "reclassified_independently": self.reclassified_independently,
        }


def _empirical_distributions(
    labels_list: Sequence[Mapping[str, str]],
    target: DistributionTargetSpec,
) -> tuple[
    dict[str, dict[str, float]],
    dict[tuple[str, str], dict[tuple[str, str], float]],
]:
    n = len(labels_list)
    obs_marg: dict[str, dict[str, float]] = {}
    obs_joint: dict[tuple[str, str], dict[tuple[str, str], float]] = {}
    if n == 0:
        for dim in target.target_marginals:
            obs_marg[dim] = {}
        for pair in target.target_joint_pairs:
            obs_joint[pair] = {}
        return obs_marg, obs_joint

    for dim in target.target_marginals:
        counts: dict[str, int] = {}
        for lbl in labels_list:
            v = str(lbl[dim])
            counts[v] = counts.get(v, 0) + 1
        obs_marg[dim] = {k: c / n for k, c in sorted(counts.items())}

    for d1, d2 in target.target_joint_pairs:
        jcounts: dict[tuple[str, str], int] = {}
        for lbl in labels_list:
            key = (str(lbl[d1]), str(lbl[d2]))
            jcounts[key] = jcounts.get(key, 0) + 1
        obs_joint[(d1, d2)] = {k: c / n for k, c in sorted(jcounts.items())}

    return obs_marg, obs_joint


def evaluate_delivered_distribution[T](
    delivered_items: Sequence[T],
    *,
    target: DistributionTargetSpec,
    independent_classifier: Callable[[T], Mapping[str, str]],
) -> DeliveredDistributionReport:
    """Independently reclassify ``delivered_items`` and audit marginal + joint TV distances."""
    labels_list: list[dict[str, str]] = []
    for item in delivered_items:
        raw_lbl = independent_classifier(item)
        missing = [d for d in target.dimensions if d not in raw_lbl]
        if missing:
            raise ValueError(f"independent_classifier omitted dimensions {missing}")
        labels_list.append({d: str(raw_lbl[d]) for d in target.dimensions})

    n = len(labels_list)
    shortfall = max(0, target.target_total_count - n)
    obs_marg, obs_joint = _empirical_distributions(labels_list, target)

    if n == 0:
        return DeliveredDistributionReport(
            delivered_count=0,
            target_total_count=target.target_total_count,
            shortfall_count=target.target_total_count,
            honest_short_delivery=True,
            observed_marginals=obs_marg,
            observed_joint_pairs=obs_joint,
            marginal_tv_by_dim={d: 1.0 for d in target.target_marginals},
            joint_tv_by_pair={p: 1.0 for p in target.target_joint_pairs},
            max_marginal_tv=1.0 if target.target_marginals else 0.0,
            max_joint_tv=1.0 if target.target_joint_pairs else 0.0,
            within_budget=False,
            unmet_cells=("ALL_CELLS_EMPTY",),
            violation_reasons=("Zero usable delivered items available",),
        )

    marg_tv: dict[str, float] = {
        dim: compute_total_variation_distance(obs_marg[dim], mdist)
        for dim, mdist in target.target_marginals.items()
    }
    joint_tv: dict[tuple[str, str], float] = {
        pair: compute_total_variation_distance(obs_joint[pair], jdist)
        for pair, jdist in target.target_joint_pairs.items()
    }

    max_m = max(marg_tv.values(), default=0.0)
    max_j = max(joint_tv.values(), default=0.0)

    unmet: list[str] = []
    for (d1, d2), jdist in target.target_joint_pairs.items():
        for cell, prob in jdist.items():
            if prob > 0.0 and obs_joint[(d1, d2)].get(cell, 0.0) == 0.0:
                unmet.append(f"{d1}={cell[0]}&{d2}={cell[1]}")
    for dim, mdist in target.target_marginals.items():
        for val, prob in mdist.items():
            if prob > 0.0 and obs_marg[dim].get(val, 0.0) == 0.0:
                unmet.append(f"{dim}={val}")

    violations: list[str] = []
    for dim, tv in sorted(marg_tv.items()):
        if tv > target.max_marginal_tv + 1e-12:
            violations.append(
                f"marginal_tv[{dim}]={tv:.4f} exceeds max_marginal_tv={target.max_marginal_tv:.4f}"
            )
    for (d1, d2), tv in sorted(joint_tv.items()):
        if tv > target.max_joint_tv + 1e-12:
            violations.append(
                f"joint_tv[{d1},{d2}]={tv:.4f} exceeds max_joint_tv={target.max_joint_tv:.4f}"
            )

    return DeliveredDistributionReport(
        delivered_count=n,
        target_total_count=target.target_total_count,
        shortfall_count=shortfall,
        honest_short_delivery=shortfall > 0,
        observed_marginals=obs_marg,
        observed_joint_pairs=obs_joint,
        marginal_tv_by_dim=marg_tv,
        joint_tv_by_pair=joint_tv,
        max_marginal_tv=max_m,
        max_joint_tv=max_j,
        within_budget=not violations,
        unmet_cells=tuple(sorted(set(unmet))),
        violation_reasons=tuple(violations),
    )


def select_for_target_distribution[T](
    candidates: Sequence[T],
    *,
    target: DistributionTargetSpec,
    independent_classifier: Callable[[T], Mapping[str, str]],
    cluster_key_fn: Callable[[T], str] | None = None,
    max_per_evidence_cluster: int | None = None,
) -> tuple[tuple[T, ...], DeliveredDistributionReport]:
    """Deterministically select up to ``target.target_total_count`` candidates minimizing
    pairwise joint TV + marginal TV, delivering honestly short if corpus supply is insufficient.
    """
    if max_per_evidence_cluster is not None and max_per_evidence_cluster < 1:
        raise ValueError("max_per_evidence_cluster must be >= 1 when specified")

    classified: list[tuple[int, T, dict[str, str], str | None]] = []
    for idx, item in enumerate(candidates):
        raw_lbl = independent_classifier(item)
        lbl = {d: str(raw_lbl[d]) for d in target.dimensions}
        ck = cluster_key_fn(item) if cluster_key_fn is not None else None
        classified.append((idx, item, lbl, ck))

    selected_items: list[T] = []
    selected_labels: list[dict[str, str]] = []
    used_indices: set[int] = set()
    cluster_counts: dict[str, int] = {}

    while len(selected_items) < target.target_total_count:
        best_choice: tuple[float, float, int, int] | None = None
        for idx, _item, lbl, ck in classified:
            if idx in used_indices:
                continue
            if (
                ck is not None
                and max_per_evidence_cluster is not None
                and cluster_counts.get(ck, 0) >= max_per_evidence_cluster
            ):
                continue

            trial = [*selected_labels, lbl]
            obs_m, obs_j = _empirical_distributions(trial, target)
            m_sum = sum(
                (
                    compute_total_variation_distance(obs_m[d], mdist)
                    for d, mdist in target.target_marginals.items()
                ),
                0.0,
            )
            j_sum = sum(
                (
                    compute_total_variation_distance(obs_j[p], jdist)
                    for p, jdist in target.target_joint_pairs.items()
                ),
                0.0,
            )
            # Prioritize joint TV strictly over marginal TV; break ties deterministically by index
            score = (round(j_sum, 12), round(m_sum, 12), idx)
            if best_choice is None or score < (best_choice[0], best_choice[1], best_choice[2]):
                best_choice = (score[0], score[1], score[2], idx)

        if best_choice is None:
            break
        chosen_idx = best_choice[3]
        _, chosen_item, chosen_lbl, chosen_ck = classified[chosen_idx]
        used_indices.add(chosen_idx)
        selected_items.append(chosen_item)
        selected_labels.append(chosen_lbl)
        if chosen_ck is not None:
            cluster_counts[chosen_ck] = cluster_counts.get(chosen_ck, 0) + 1

    # Always run independent post-selection audit on the final surviving delivered set!
    report = evaluate_delivered_distribution(
        selected_items,
        target=target,
        independent_classifier=independent_classifier,
    )
    return tuple(selected_items), report


__all__ = [
    "DeliveredDistributionReport",
    "DistributionTargetSpec",
    "compute_total_variation_distance",
    "evaluate_delivered_distribution",
    "select_for_target_distribution",
]
