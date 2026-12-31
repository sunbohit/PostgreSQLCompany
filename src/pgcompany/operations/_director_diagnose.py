"""Design launch gate & re-export of pure ``READ ONLY`` 5-step blockage diagnostic engine."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pgcompany.contracts.bootstrap import CompanyBootstrapSpec
from pgcompany.contracts.operations import LaunchGatePolicy, LaunchGateReport
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.simulation._blockage_diag import (
    diagnose_company_blockages,
    diagnose_company_blockages_on_cursor,
)
from pgcompany.simulation.bootstrap import validate_bootstrap_spec
from pgcompany.simulation.work_supply import compute_company_capacity_report


def evaluate_design_launch_gate(
    raw_or_spec: CompanyBootstrapSpec | Mapping[str, Any],
    *,
    human_confirmed: bool,
    policy: LaunchGatePolicy,
    registry: DomainPackRegistry | None = None,
) -> LaunchGateReport:
    """Deterministically check spec validity, capacity load, and explicit human approval."""
    val = validate_bootstrap_spec(raw_or_spec, registry=registry)
    blocking: list[str] = []
    warnings: list[str] = []

    if policy.require_human_confirmation and not human_confirmed:
        blocking.append("Explicit human confirmation is required before launching a company.")

    if not val.is_valid or val.spec is None:
        blocking.append(f"Bootstrap spec failed validation with {len(val.errors)} error(s).")
        return LaunchGateReport(
            approved=False,
            human_confirmed=human_confirmed,
            spec_validation=val,
            capacity_report=None,
            blocking_reasons=tuple(blocking),
            warnings=tuple(warnings),
        )

    cap = compute_company_capacity_report(val.spec)
    if cap.company_load_ratio > policy.max_company_load_ratio:
        msg = (
            f"Company load_ratio={cap.company_load_ratio:.2f} exceeds "
            f"max_company_load_ratio={policy.max_company_load_ratio:.2f}."
        )
        if policy.allow_overloaded_override:
            warnings.append(msg)
        else:
            blocking.append(msg)

    n_internal = max(1, len(cap.actor_entries))
    overloaded_frac = len(cap.overloaded_actor_ids) / n_internal
    if overloaded_frac > policy.max_overloaded_actor_fraction:
        msg = (
            f"Overloaded actor fraction {overloaded_frac:.2f} "
            f"({len(cap.overloaded_actor_ids)}/{n_internal}) exceeds limit "
            f"{policy.max_overloaded_actor_fraction:.2f}."
        )
        if policy.allow_overloaded_override:
            warnings.append(msg)
        else:
            blocking.append(msg)

    return LaunchGateReport(
        approved=not blocking,
        human_confirmed=human_confirmed,
        spec_validation=val,
        capacity_report=cap,
        blocking_reasons=tuple(blocking),
        warnings=tuple(warnings),
    )


__all__ = [
    "diagnose_company_blockages",
    "diagnose_company_blockages_on_cursor",
    "evaluate_design_launch_gate",
]
