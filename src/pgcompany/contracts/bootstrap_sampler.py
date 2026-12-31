"""Six-axis stratified Latin Hypercube enterprise structure sampler (Plan 12 §1).

Pure zero-DB, zero-HTTP deterministic module under ``pgcompany.contracts`` so BOTH Path A
(``TC-P0``) and Path B (``TC-15`` / ``TC-30``) share one orthogonal enterprise generator.
Uses private SHA-256-seeded ``random.Random`` instances (NEVER mutates Python's global RNG).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from random import Random
from typing import Literal

from pgcompany.contracts.bootstrap import (
    ActorBootstrapSpec,
    ArrivalFlowSpec,
    CharterBootstrapSpec,
    CompanyBootstrapSpec,
    GroupBootstrapSpec,
    OutcomeBootstrapSpec,
    RoutineBootstrapSpec,
    RoutineCadenceSpec,
    SeedEntitySpec,
    WorkConventionsSpec,
    WorkScheduleSpec,
)

VisibilityPosture = Literal["open", "need_to_know", "strict"]
TimezoneSpread = Literal["single", "dual", "global_3"]
_CommCadence = Literal["immediate", "batched_hourly", "batched_daily"]
_ReportDetail = Literal["concise", "balanced", "thorough"]

_TZ_POOLS: dict[TimezoneSpread, tuple[str, ...]] = {
    "single": ("UTC",),
    "dual": ("America/New_York", "Europe/London"),
    "global_3": ("America/Los_Angeles", "Europe/London", "Asia/Shanghai"),
}


@dataclass(frozen=True)
class SamplingBounds:
    """Optional curriculum narrowing bounds over the 6 orthogonal structure axes."""

    internal_size_range: tuple[int, int] = (6, 18)
    hierarchy_depth_range: tuple[int, int] = (2, 4)
    external_count_range: tuple[int, int] = (1, 4)
    target_load_ratio_range: tuple[float, float] = (0.45, 1.25)
    visibility_postures: tuple[VisibilityPosture, ...] = ("open", "need_to_know", "strict")
    timezone_spreads: tuple[TimezoneSpread, ...] = ("single", "dual", "global_3")
    domain_packs: tuple[str, ...] = ("knowledge_collab", "software_eng")
    horizon_days: int = 5

    def __post_init__(self) -> None:
        if (
            self.internal_size_range[0] < 2
            or self.internal_size_range[0] > self.internal_size_range[1]
        ):
            raise ValueError("Invalid internal_size_range")
        if (
            self.hierarchy_depth_range[0] < 1
            or self.hierarchy_depth_range[0] > self.hierarchy_depth_range[1]
        ):
            raise ValueError("Invalid hierarchy_depth_range")
        if (
            self.external_count_range[0] < 0
            or self.external_count_range[0] > self.external_count_range[1]
        ):
            raise ValueError("Invalid external_count_range")
        if (
            self.target_load_ratio_range[0] < 0.0
            or self.target_load_ratio_range[0] > self.target_load_ratio_range[1]
        ):
            raise ValueError("Invalid target_load_ratio_range")
        if not self.visibility_postures or not self.timezone_spreads or not self.domain_packs:
            raise ValueError("Categorical bounds must be non-empty")
        if self.horizon_days < 1:
            raise ValueError("horizon_days must be >= 1")


@dataclass(frozen=True)
class EnterpriseStructureSample:
    """One sampled 6-axis structural point paired with its ``CompanyBootstrapSpec``."""

    sample_index: int
    internal_size: int
    hierarchy_depth: int
    external_count: int
    visibility_posture: VisibilityPosture
    timezone_spread: TimezoneSpread
    target_load_ratio: float
    domain_pack: str
    spec: CompanyBootstrapSpec


def _axis_seed(root_seed: str, label: str) -> bytes:
    h = hashlib.sha256()
    for part in (root_seed, "enterprise_structure", label):
        enc = part.encode("utf-8")
        h.update(len(enc).to_bytes(4, "big"))
        h.update(enc)
    return h.digest()


def _lhs_unit_samples(root_seed: str, count: int, dims: int) -> list[list[float]]:
    """Deterministic Stratified Latin Hypercube samples in ``[0, 1)^dims``."""
    per_dim: list[list[float]] = []
    for d in range(dims):
        rng = Random(_axis_seed(root_seed, f"lhs_dim_{d}"))  # noqa: S311
        strata = [(i + rng.random()) / count for i in range(count)]
        rng.shuffle(strata)
        per_dim.append(strata)
    return [[per_dim[d][i] for d in range(dims)] for i in range(count)]


def _interp_int(u: float, lo: int, hi: int) -> int:
    if lo == hi:
        return lo
    return min(hi, lo + int(u * (hi - lo + 1)))


def _interp_float(u: float, lo: float, hi: float) -> float:
    return round(lo + u * (hi - lo), 3)


def _pick_cat[T](u: float, items: tuple[T, ...]) -> T:
    idx = min(len(items) - 1, int(u * len(items)))
    return items[idx]


def sample_enterprise_structures(
    *,
    root_seed: str,
    count: int,
    start_time: datetime | None = None,
    bounds: SamplingBounds | None = None,
) -> tuple[EnterpriseStructureSample, ...]:
    """Generate ``count`` orthogonally stratified ``CompanyBootstrapSpec`` skeletons ($0)."""
    if count < 1:
        raise ValueError("count must be >= 1")
    b = bounds or SamplingBounds()
    t0 = start_time or datetime(2026, 10, 5, 8, 0, tzinfo=UTC)
    if t0.tzinfo is None:
        raise ValueError("start_time must be timezone-aware")
    horizon_end = t0 + timedelta(days=b.horizon_days)

    lhs = _lhs_unit_samples(root_seed, count, dims=8)
    samples: list[EnterpriseStructureSample] = []

    for idx, u in enumerate(lhs):
        rng = Random(_axis_seed(root_seed, f"sample_{idx}"))  # noqa: S311
        internal_n = _interp_int(u[0], *b.internal_size_range)
        depth = min(internal_n, _interp_int(u[1], *b.hierarchy_depth_range))
        ext_n = _interp_int(u[2], *b.external_count_range)
        vis_posture: VisibilityPosture = _pick_cat(u[3], b.visibility_postures)
        tz_spread: TimezoneSpread = _pick_cat(u[4], b.timezone_spreads)
        target_load = _interp_float(u[5], *b.target_load_ratio_range)
        domain_pack = _pick_cat(u[6], b.domain_packs)
        tz_pool = _TZ_POOLS[tz_spread]

        # Build acyclic reporting tree of exact depth across internal_n actors
        actors: list[ActorBootstrapSpec] = []
        internal_ids = [f"actor:emp_{i:02d}" for i in range(internal_n)]
        level_buckets: list[list[str]] = [[] for _ in range(depth)]
        level_buckets[0].append(internal_ids[0])
        for i in range(1, internal_n):
            lvl = min(depth - 1, i) if i < depth else rng.randint(1, depth - 1)
            level_buckets[lvl].append(internal_ids[i])

        manager_of: dict[str, str | None] = {internal_ids[0]: None}
        for lvl in range(1, depth):
            parents = level_buckets[lvl - 1]
            for pos, aid in enumerate(level_buckets[lvl]):
                manager_of[aid] = parents[pos % len(parents)]

        conventions_cadences: tuple[_CommCadence, ...] = (
            "immediate",
            "batched_hourly",
            "batched_daily",
        )
        conventions_details: tuple[_ReportDetail, ...] = ("concise", "balanced", "thorough")
        for i, aid in enumerate(internal_ids):
            is_exec = i == 0
            tz_name = tz_pool[i % len(tz_pool)]
            caps = ("budget_approver", "group_admin", "acl_admin") if is_exec else ()
            actors.append(
                ActorBootstrapSpec(
                    actor_id=aid,
                    actor_kind="internal",
                    display_name=f"Employee {i:02d}",
                    role_title=(
                        "Managing Director" if is_exec else f"Specialist L{min(depth, i + 1)}"
                    ),
                    department="Leadership" if is_exec else f"Dept {(i % 3) + 1}",
                    reports_to=manager_of[aid],
                    capabilities=caps,
                    scope_of_responsibility=(
                        "Approve high-impact requests and oversee departmental outcomes."
                        if is_exec
                        else f"Deliver assigned outcomes and routines in Dept {(i % 3) + 1}."
                    ),
                    authority_boundaries=(
                        "Requires documented evidence before approving budget or release requests."
                        if is_exec
                        else "Cannot approve budgets or modify records outside authorized spaces."
                    ),
                    default_decision_habits=(
                        "Verify full source documents before committing updates or decisions."
                    ),
                    work_schedule=WorkScheduleSpec(
                        timezone=tz_name,
                        shift_start="09:00",
                        shift_end="17:00",
                        daily_meeting_overhead_minutes=60.0,
                    ),
                    work_conventions=WorkConventionsSpec(
                        written_documentation_bias="high" if u[7] >= 0.5 else "medium",
                        communication_cadence=conventions_cadences[i % 3],
                        reporting_detail=conventions_details[(i + idx) % 3],
                        compliance_conservatism="strict"
                        if vis_posture == "strict"
                        else "pragmatic",
                    ),
                )
            )

        external_ids: list[str] = []
        for j in range(ext_n):
            eid = f"actor:ext_{j:02d}"
            external_ids.append(eid)
            actors.append(
                ActorBootstrapSpec(
                    actor_id=eid,
                    actor_kind="external",
                    display_name=f"External Partner {j:02d}",
                    role_title="Client Representative",
                    scope_of_responsibility=(
                        "Send external deliverables, confirmations, and inquiries."
                    ),
                    authority_boundaries="External counterparty; no internal repository access.",
                    work_schedule=WorkScheduleSpec(timezone=tz_pool[j % len(tz_pool)]),
                )
            )

        groups = (
            GroupBootstrapSpec(
                group_id="space:core_ops",
                group_kind="space",
                display_name="Core Operations Space",
                member_actor_ids=tuple(internal_ids),
            ),
            GroupBootstrapSpec(
                group_id="space:restricted_exec",
                group_kind="space",
                display_name="Restricted Leadership Space",
                member_actor_ids=tuple(internal_ids[: max(1, min(2, internal_n - 1))]),
            ),
            GroupBootstrapSpec(
                group_id="mail:all_internal",
                group_kind="mail_group",
                display_name="All Internal Team",
                member_actor_ids=tuple(internal_ids),
            ),
        )

        # Calibrate outcome/routine/arrival effort roughly toward target_load_ratio
        # Each internal actor has ~420 available min/day * horizon_days
        target_actor_min = max(30.0, 420.0 * b.horizon_days * target_load)
        outcomes: list[OutcomeBootstrapSpec] = []
        routines: list[RoutineBootstrapSpec] = []
        for i, aid in enumerate(internal_ids[1:], start=1):
            outcomes.append(
                OutcomeBootstrapSpec(
                    obligation_id=f"ob:outcome_{i:02d}",
                    owner_id=aid,
                    requester_id=manager_of[aid] or internal_ids[0],
                    source_entity_id="doc:org_charter",
                    due_at=t0
                    + timedelta(days=max(1, min(b.horizon_days, (i % b.horizon_days) + 1))),
                    required_artifact=f"doc:deliverable_{i:02d}",
                    estimated_effort_minutes=round(target_actor_min * 0.55, 1),
                    description=f"Deliver verified milestone doc:deliverable_{i:02d}.",
                )
            )
            routines.append(
                RoutineBootstrapSpec(
                    obligation_id=f"ob:routine_{i:02d}",
                    owner_id=aid,
                    requester_id=manager_of[aid] or internal_ids[0],
                    source_entity_id="doc:org_charter",
                    required_artifact=f"Daily status check for {aid}",
                    cadence=RoutineCadenceSpec(frequency="daily", local_time="10:00"),
                    estimated_effort_minutes_per_cycle=round(
                        max(15.0, min(120.0, (target_actor_min * 0.25) / b.horizon_days)), 1
                    ),
                )
            )

        arrival_flows: list[ArrivalFlowSpec] = []
        if external_ids:
            arrival_flows.append(
                ArrivalFlowSpec(
                    flow_id="flow:client_updates",
                    title="Client Schedule & Scope Updates",
                    channel="external_written",
                    sender_actor_id=external_ids[0],
                    recipient_actor_ids=(internal_ids[1 % internal_n],),
                    distribution="fixed_interval",
                    mean_interval_minutes=max(120.0, round(480.0 / max(0.3, target_load), 1)),
                    first_offset_minutes=60.0,
                    max_occurrences=max(1, b.horizon_days * 2),
                    ttl_minutes=240.0,
                    estimated_handling_minutes=45.0,
                    scenario_brief="External client sends schedule confirmation or scope inquiry.",
                )
            )

        seed_vis: Literal["internal", "group", "private"] = (
            "internal" if vis_posture == "open" else "group"
        )
        budget_usd = f"${rng.randint(180, 890)},{rng.randint(100, 999)}"
        cap_code = f"CAP-{idx + 1:02d}-{rng.randint(1000, 9999)}"
        seed_entities = (
            SeedEntitySpec(
                entity_id="doc:project_brief",
                entity_type="document",
                title="Initial Project Brief",
                body_text=(
                    "Baseline open project brief awaiting team updates and approval confirmation."
                ),
                author_actor_id=internal_ids[0],
                visibility=seed_vis,
                shared_with_group_ids=("space:core_ops",) if seed_vis == "group" else (),
            ),
            SeedEntitySpec(
                entity_id="doc:exec_budget_envelope",
                entity_type="document",
                title="Executive Q4 Budget Envelope",
                body_text=(
                    f"Restricted leadership envelope ({cap_code}): approved quarterly "
                    f"operating cap is {budget_usd}, pending executive sign-off."
                ),
                author_actor_id=internal_ids[0],
                visibility="group",
                shared_with_group_ids=("space:restricted_exec",),
            ),
        )

        spec = CompanyBootstrapSpec(
            org_name=f"Sampled Org #{idx + 1:02d} ({domain_pack})",
            domain_pack=domain_pack,
            root_seed=f"{root_seed}:s{idx}",
            start_time=t0,
            horizon_end=horizon_end,
            expected_internal_headcount=internal_n,
            expected_external_count=ext_n,
            actors=tuple(actors),
            groups=groups,
            charter=CharterBootstrapSpec(
                body_text=(
                    f"Operating charter for Sampled Org #{idx + 1:02d}. "
                    f"Visibility posture={vis_posture}; all major decisions require "
                    "authorized written records and director sign-off."
                ),
                approval_rules=("Executive approval required for budget or release sign-off.",),
            ),
            outcomes=tuple(outcomes),
            routines=tuple(routines),
            arrival_flows=tuple(arrival_flows),
            seed_entities=seed_entities,
            structure_metadata={
                "sample_index": idx,
                "hierarchy_depth": depth,
                "visibility_posture": vis_posture,
                "timezone_spread": tz_spread,
                "target_load_ratio": target_load,
            },
        )
        samples.append(
            EnterpriseStructureSample(
                sample_index=idx,
                internal_size=internal_n,
                hierarchy_depth=depth,
                external_count=ext_n,
                visibility_posture=vis_posture,
                timezone_spread=tz_spread,
                target_load_ratio=target_load,
                domain_pack=domain_pack,
                spec=spec,
            )
        )
    return tuple(samples)


__all__ = [
    "EnterpriseStructureSample",
    "SamplingBounds",
    "TimezoneSpread",
    "VisibilityPosture",
    "sample_enterprise_structures",
]
