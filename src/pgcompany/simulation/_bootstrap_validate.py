"""Deterministic validation & structured role-brief rendering for ``CompanyBootstrapSpec`` (TC-15).

Produces machine-readable ``BootstrapValidationErrorItem(field_path, error_code, message)``
lists so upper-layer NL architects (TC-30) can self-repair invalid specs without ever touching
PostgreSQL.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from pgcompany.contracts.bootstrap import (
    ActorBootstrapSpec,
    BootstrapValidationErrorItem,
    CompanyBootstrapSpec,
    SpecValidationResult,
)
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.prompts import render_prompt
from pgcompany.simulation.local_clock import validate_timezone_name


def render_actor_role_brief(
    actor: ActorBootstrapSpec,
    *,
    override_dir: str | Path | None = None,
) -> tuple[str, str]:
    """Render timestamp-free Section-1 Role Responsibilities from ``role_work_profile.md``."""
    scope = (
        actor.scope_of_responsibility.strip()
        or f"Fulfill duties as {actor.role_title} ({actor.actor_id})."
    )
    bounds = (
        actor.authority_boundaries.strip()
        or "Act strictly within authorized tools, groups, and explicit approvals."
    )
    habits = (
        actor.default_decision_habits.strip()
        or "Inspect full authorized source records before taking consequential actions."
    )
    conv = actor.work_conventions
    conventions_text = (
        f"- Written documentation bias: `{conv.written_documentation_bias}`\n"
        f"- Communication cadence: `{conv.communication_cadence}`\n"
        f"- Reporting detail: `{conv.reporting_detail}`\n"
        f"- Compliance posture: `{conv.compliance_conservatism}`"
    )
    rendered = render_prompt(
        "agents/role_work_profile",
        {
            "scope_of_responsibility": scope,
            "authority_boundaries": bounds,
            "default_decision_habits": habits,
            "work_conventions": conventions_text,
        },
        override_dir=override_dir,
    )
    return rendered.text, rendered.prompt_sha256


def find_reporting_cycle_in_map(reports_to_map: Mapping[str, str | None]) -> tuple[str, ...] | None:
    """Detect any reporting cycle (self-loop, 2-node A->B->A, or N-node ring) deterministically."""
    # 0 = unvisited, 1 = visiting, 2 = done
    state: dict[str, int] = {}
    for start in sorted(reports_to_map):
        if state.get(start, 0) != 0:
            continue
        path: list[str] = []
        index_in_path: dict[str, int] = {}
        cur: str | None = start
        while cur is not None and cur in reports_to_map:
            st = state.get(cur, 0)
            if st == 2:
                break
            if st == 1:
                cycle_start = index_in_path[cur]
                return tuple([*path[cycle_start:], cur])
            state[cur] = 1
            index_in_path[cur] = len(path)
            path.append(cur)
            cur = reports_to_map.get(cur)
        for node in path:
            state[node] = 2
    return None


def _pydantic_errors_to_items(exc: ValidationError) -> list[BootstrapValidationErrorItem]:
    items: list[BootstrapValidationErrorItem] = []
    for err in exc.errors():
        loc = ".".join(str(seg) for seg in err.get("loc", ())) or "<root>"
        err_type = str(err.get("type") or "validation_error")
        code = "EXTRA_FIELD" if err_type == "extra_forbidden" else f"SCHEMA_{err_type.upper()}"
        items.append(
            BootstrapValidationErrorItem(
                field_path=loc,
                error_code=code,
                message=str(err.get("msg") or "Invalid value"),
            )
        )
    return items


def validate_bootstrap_spec(
    raw_or_spec: CompanyBootstrapSpec | Mapping[str, Any],
    *,
    registry: DomainPackRegistry | None = None,
) -> SpecValidationResult:
    """Strictly validate a ``CompanyBootstrapSpec`` (or raw JSON/dict) with zero DB writes."""
    if isinstance(raw_or_spec, CompanyBootstrapSpec):
        spec = raw_or_spec
    elif isinstance(raw_or_spec, Mapping):
        try:
            spec = CompanyBootstrapSpec.model_validate(raw_or_spec)
        except ValidationError as exc:
            return SpecValidationResult(
                is_valid=False, spec=None, errors=tuple(_pydantic_errors_to_items(exc))
            )
    else:
        return SpecValidationResult(
            is_valid=False,
            spec=None,
            errors=(
                BootstrapValidationErrorItem(
                    field_path="<root>",
                    error_code="INVALID_TYPE",
                    message=(
                        "Expected CompanyBootstrapSpec or mapping, got "
                        f"{type(raw_or_spec).__name__}"
                    ),
                ),
            ),
        )

    errors: list[BootstrapValidationErrorItem] = []

    if spec.horizon_end <= spec.start_time:
        errors.append(
            BootstrapValidationErrorItem(
                field_path="horizon_end",
                error_code="INVALID_HORIZON",
                message="horizon_end must be strictly after start_time",
            )
        )

    if registry is not None and spec.domain_pack not in set(registry.list_packs()):
        errors.append(
            BootstrapValidationErrorItem(
                field_path="domain_pack",
                error_code="UNKNOWN_DOMAIN_PACK",
                message=f"DomainPack {spec.domain_pack!r} is not registered",
            )
        )

    # Actor uniqueness, headcount separation & timezone checks
    actor_map: dict[str, ActorBootstrapSpec] = {}
    internal_count = 0
    external_count = 0
    for idx, actor in enumerate(spec.actors):
        if actor.actor_id in actor_map:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"actors[{idx}].actor_id",
                    error_code="DUPLICATE_ID",
                    message=f"Duplicate actor_id {actor.actor_id!r}",
                )
            )
        else:
            actor_map[actor.actor_id] = actor
            if actor.actor_kind == "internal":
                internal_count += 1
            elif actor.actor_kind == "external":
                external_count += 1

        try:
            validate_timezone_name(actor.work_schedule.timezone)
        except ValueError as exc:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"actors[{idx}].work_schedule.timezone",
                    error_code="INVALID_TIMEZONE",
                    message=str(exc),
                )
            )

    if internal_count != spec.expected_internal_headcount:
        errors.append(
            BootstrapValidationErrorItem(
                field_path="expected_internal_headcount",
                error_code="HEADCOUNT_MISMATCH",
                message=(
                    f"Expected exactly {spec.expected_internal_headcount} internal actors "
                    f"(strictly excluding external contacts), got {internal_count}"
                ),
            )
        )
    if external_count != spec.expected_external_count:
        errors.append(
            BootstrapValidationErrorItem(
                field_path="expected_external_count",
                error_code="EXTERNAL_COUNT_MISMATCH",
                message=(
                    f"Expected {spec.expected_external_count} external actors, got {external_count}"
                ),
            )
        )

    # Reporting tree reference & acyclicity checks (catches self-loops, 2-node, N-node cycles)
    reports_to_map: dict[str, str | None] = {}
    for idx, actor in enumerate(spec.actors):
        mgr = actor.reports_to
        if mgr is not None:
            if mgr not in actor_map:
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"actors[{idx}].reports_to",
                        error_code="DANGLING_REFERENCE",
                        message=f"Actor {actor.actor_id!r} reports_to unknown actor {mgr!r}",
                    )
                )
            elif actor.actor_kind == "internal" and actor_map[mgr].actor_kind != "internal":
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"actors[{idx}].reports_to",
                        error_code="INVALID_REPORTING_TARGET",
                        message=(
                            f"Internal actor {actor.actor_id!r} cannot report to "
                            f"non-internal {mgr!r}"
                        ),
                    )
                )
        reports_to_map[actor.actor_id] = mgr

    cycle = find_reporting_cycle_in_map(reports_to_map)
    if cycle is not None:
        errors.append(
            BootstrapValidationErrorItem(
                field_path="actors.reports_to",
                error_code="REPORTING_CYCLE",
                message=f"Cyclic reporting tree detected: {' -> '.join(cycle)}",
            )
        )

    # Groups: unique IDs + non-dangling member_actor_ids / member_group_ids
    group_ids: set[str] = set()
    for idx, grp in enumerate(spec.groups):
        if grp.group_id in group_ids:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"groups[{idx}].group_id",
                    error_code="DUPLICATE_ID",
                    message=f"Duplicate group_id {grp.group_id!r}",
                )
            )
        group_ids.add(grp.group_id)

    for idx, grp in enumerate(spec.groups):
        for m_idx, aid in enumerate(grp.member_actor_ids):
            if aid not in actor_map:
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"groups[{idx}].member_actor_ids[{m_idx}]",
                        error_code="DANGLING_REFERENCE",
                        message=f"Group {grp.group_id!r} references unknown actor {aid!r}",
                    )
                )
        for g_idx, sub_gid in enumerate(grp.member_group_ids):
            if sub_gid not in group_ids or sub_gid == grp.group_id:
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"groups[{idx}].member_group_ids[{g_idx}]",
                        error_code="DANGLING_REFERENCE",
                        message=f"Group {grp.group_id!r} references invalid subgroup {sub_gid!r}",
                    )
                )

    # Known entity IDs (charter + seed_entities) for dangling-reference checks
    known_entity_ids: set[str] = {spec.charter.entity_id}
    for idx, se in enumerate(spec.seed_entities):
        if se.entity_id in known_entity_ids:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"seed_entities[{idx}].entity_id",
                    error_code="DUPLICATE_ID",
                    message=f"Duplicate entity_id {se.entity_id!r}",
                )
            )
        known_entity_ids.add(se.entity_id)

    for idx, se in enumerate(spec.seed_entities):
        if se.author_actor_id not in actor_map:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"seed_entities[{idx}].author_actor_id",
                    error_code="DANGLING_REFERENCE",
                    message=(
                        f"Seed entity {se.entity_id!r} references unknown author "
                        f"{se.author_actor_id!r}"
                    ),
                )
            )
        if (
            se.parent_entity_id is not None
            and se.parent_entity_id not in known_entity_ids
            and se.parent_entity_id not in group_ids
        ):
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"seed_entities[{idx}].parent_entity_id",
                    error_code="DANGLING_REFERENCE",
                    message=(
                        f"Seed entity {se.entity_id!r} references unknown parent "
                        f"{se.parent_entity_id!r}"
                    ),
                )
            )
        for a_idx, aid in enumerate(se.shared_with_actor_ids):
            if aid not in actor_map:
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"seed_entities[{idx}].shared_with_actor_ids[{a_idx}]",
                        error_code="DANGLING_REFERENCE",
                        message=f"Unknown shared actor {aid!r}",
                    )
                )
        for g_idx, gid in enumerate(se.shared_with_group_ids):
            if gid not in group_ids:
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"seed_entities[{idx}].shared_with_group_ids[{g_idx}]",
                        error_code="DANGLING_REFERENCE",
                        message=f"Unknown shared group {gid!r}",
                    )
                )

    # Outcomes & Routines: unique obligation IDs + non-dangling owner/requester/source
    ob_ids: set[str] = set()
    for idx, oc in enumerate(spec.outcomes):
        if oc.obligation_id in ob_ids:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"outcomes[{idx}].obligation_id",
                    error_code="DUPLICATE_ID",
                    message=f"Duplicate obligation_id {oc.obligation_id!r}",
                )
            )
        ob_ids.add(oc.obligation_id)
        for field_n, ref_id in (("owner_id", oc.owner_id), ("requester_id", oc.requester_id)):
            if ref_id not in actor_map:
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"outcomes[{idx}].{field_n}",
                        error_code="DANGLING_REFERENCE",
                        message=(
                            f"Outcome {oc.obligation_id!r} references unknown {field_n}={ref_id!r}"
                        ),
                    )
                )
        if oc.source_entity_id not in known_entity_ids:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"outcomes[{idx}].source_entity_id",
                    error_code="DANGLING_REFERENCE",
                    message=(
                        f"Outcome {oc.obligation_id!r} references unknown source "
                        f"{oc.source_entity_id!r}"
                    ),
                )
            )

    for idx, rt in enumerate(spec.routines):
        if rt.obligation_id in ob_ids:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"routines[{idx}].obligation_id",
                    error_code="DUPLICATE_ID",
                    message=f"Duplicate obligation_id {rt.obligation_id!r}",
                )
            )
        ob_ids.add(rt.obligation_id)
        for field_n, ref_id in (("owner_id", rt.owner_id), ("requester_id", rt.requester_id)):
            if ref_id not in actor_map:
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"routines[{idx}].{field_n}",
                        error_code="DANGLING_REFERENCE",
                        message=(
                            f"Routine {rt.obligation_id!r} references unknown {field_n}={ref_id!r}"
                        ),
                    )
                )
        if rt.source_entity_id not in known_entity_ids:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"routines[{idx}].source_entity_id",
                    error_code="DANGLING_REFERENCE",
                    message=(
                        f"Routine {rt.obligation_id!r} references unknown source "
                        f"{rt.source_entity_id!r}"
                    ),
                )
            )

    # Arrival flows: unique flow_id + valid sender/recipients
    flow_ids: set[str] = set()
    for idx, flow in enumerate(spec.arrival_flows):
        if flow.flow_id in flow_ids:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"arrival_flows[{idx}].flow_id",
                    error_code="DUPLICATE_ID",
                    message=f"Duplicate flow_id {flow.flow_id!r}",
                )
            )
        flow_ids.add(flow.flow_id)
        if flow.channel != "system_notice" and flow.sender_actor_id not in actor_map:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"arrival_flows[{idx}].sender_actor_id",
                    error_code="DANGLING_REFERENCE",
                    message=(
                        f"Arrival flow {flow.flow_id!r} references unknown sender "
                        f"{flow.sender_actor_id!r}"
                    ),
                )
            )
        for r_idx, rid in enumerate(flow.recipient_actor_ids):
            if rid not in actor_map:
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"arrival_flows[{idx}].recipient_actor_ids[{r_idx}]",
                        error_code="DANGLING_REFERENCE",
                        message=(
                            f"Arrival flow {flow.flow_id!r} references unknown recipient {rid!r}"
                        ),
                    )
                )

    if errors:
        return SpecValidationResult(is_valid=False, spec=None, errors=tuple(errors))
    return SpecValidationResult(is_valid=True, spec=spec, errors=())


__all__ = [
    "find_reporting_cycle_in_map",
    "render_actor_role_brief",
    "validate_bootstrap_spec",
]
