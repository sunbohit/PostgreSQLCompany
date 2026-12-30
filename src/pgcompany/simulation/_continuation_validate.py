"""Fail-closed validation for ``ContinuationDelta`` and merged arrival flows (TC-15 / Plan 12)."""

from __future__ import annotations

from collections.abc import Mapping

from pgcompany.contracts.bootstrap import (
    ArrivalFlowSpec,
    BootstrapValidationErrorItem,
    ContinuationDelta,
)
from pgcompany.simulation.local_clock import validate_timezone_name


def validate_continuation_delta(
    delta: ContinuationDelta,
    *,
    existing_actors: Mapping[str, tuple[str, bool]],
    existing_group_ids: set[str],
    existing_entity_ids: set[str],
    existing_obligation_ids: set[str],
    active_reporting_map: Mapping[str, str],
    effective_arrival_flows: tuple[ArrivalFlowSpec, ...],
) -> tuple[BootstrapValidationErrorItem, ...]:
    """Fail-closed validation of all ``ContinuationDelta`` references & reporting integrity."""
    errors: list[BootstrapValidationErrorItem] = []

    existing_actor_ids = set(existing_actors.keys())
    existing_active_ids = {aid for aid, (_kind, active) in existing_actors.items() if active}
    actor_kinds: dict[str, str] = {aid: kind for aid, (kind, _active) in existing_actors.items()}

    # 1. Validate new_actors uniqueness & timezones
    new_actor_ids: set[str] = set()
    for idx, na in enumerate(delta.new_actors):
        if na.actor_id in existing_actor_ids or na.actor_id in new_actor_ids:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.new_actors[{idx}].actor_id",
                    error_code="DUPLICATE_ID",
                    message=f"Duplicate or existing actor_id {na.actor_id!r}",
                )
            )
        else:
            new_actor_ids.add(na.actor_id)
            actor_kinds[na.actor_id] = na.actor_kind
        try:
            validate_timezone_name(na.work_schedule.timezone)
        except ValueError as exc:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.new_actors[{idx}].work_schedule.timezone",
                    error_code="INVALID_TIMEZONE",
                    message=str(exc),
                )
            )

    all_actor_ids = existing_actor_ids | new_actor_ids

    # 2. Validate departures uniqueness & existence before computing active_post_delta
    departed_ids: set[str] = set()
    for d_idx, dep in enumerate(delta.departures):
        if dep.actor_id not in existing_actor_ids:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.departures[{d_idx}].actor_id",
                    error_code="DANGLING_REFERENCE",
                    message=f"Departure targets unknown actor {dep.actor_id!r}",
                )
            )
        elif dep.actor_id in departed_ids:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.departures[{d_idx}].actor_id",
                    error_code="DUPLICATE_ID",
                    message=f"Duplicate departure for actor {dep.actor_id!r}",
                )
            )
        else:
            departed_ids.add(dep.actor_id)

    active_post_delta = (existing_active_ids | new_actor_ids) - departed_ids

    # Re-validate new_actors.reports_to against active_post_delta
    for idx, na in enumerate(delta.new_actors):
        if na.reports_to is not None:
            if na.reports_to not in active_post_delta or na.reports_to == na.actor_id:
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"delta.new_actors[{idx}].reports_to",
                        error_code="DANGLING_REFERENCE",
                        message=(
                            f"New actor {na.actor_id!r} reports_to invalid/departed "
                            f"{na.reports_to!r}"
                        ),
                    )
                )
            elif na.actor_kind == "internal" and actor_kinds.get(na.reports_to) != "internal":
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"delta.new_actors[{idx}].reports_to",
                        error_code="INVALID_REPORTING_TARGET",
                        message=(
                            f"Internal actor {na.actor_id!r} cannot report to "
                            f"non-internal {na.reports_to!r}"
                        ),
                    )
                )

    # 3. Validate new_groups & memberships (both member_actor_ids AND member_group_ids)
    new_group_ids: set[str] = set()
    for g_idx, grp in enumerate(delta.new_groups):
        if grp.group_id in existing_group_ids or grp.group_id in new_group_ids:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.new_groups[{g_idx}].group_id",
                    error_code="DUPLICATE_ID",
                    message=f"Duplicate or existing group_id {grp.group_id!r}",
                )
            )
        new_group_ids.add(grp.group_id)

    all_group_ids = existing_group_ids | new_group_ids
    for g_idx, grp in enumerate(delta.new_groups):
        for m_idx, aid in enumerate(grp.member_actor_ids):
            if aid not in active_post_delta:
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"delta.new_groups[{g_idx}].member_actor_ids[{m_idx}]",
                        error_code="DANGLING_REFERENCE",
                        message=f"New group {grp.group_id!r} references invalid actor {aid!r}",
                    )
                )
        for s_idx, sub_gid in enumerate(grp.member_group_ids):
            if sub_gid not in all_group_ids or sub_gid == grp.group_id:
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"delta.new_groups[{g_idx}].member_group_ids[{s_idx}]",
                        error_code="DANGLING_REFERENCE",
                        message=(
                            f"New group {grp.group_id!r} references invalid subgroup {sub_gid!r}"
                        ),
                    )
                )

    # 4. Validate transfers (actor_id, new_reports_to, add_group_ids, remove_group_ids)
    reassigned_report_actors: set[str] = set()
    for t_idx, tr in enumerate(delta.transfers):
        if tr.actor_id not in active_post_delta:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.transfers[{t_idx}].actor_id",
                    error_code="DANGLING_REFERENCE",
                    message=f"Transfer targets unknown/departed actor {tr.actor_id!r}",
                )
            )
        if tr.new_reports_to is not None:
            reassigned_report_actors.add(tr.actor_id)
            if tr.new_reports_to not in active_post_delta or tr.new_reports_to == tr.actor_id:
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"delta.transfers[{t_idx}].new_reports_to",
                        error_code="DANGLING_REFERENCE",
                        message=(
                            f"Transfer reports_to unknown/departed actor {tr.new_reports_to!r}"
                        ),
                    )
                )
            elif (
                actor_kinds.get(tr.actor_id) == "internal"
                and actor_kinds.get(tr.new_reports_to) != "internal"
            ):
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"delta.transfers[{t_idx}].new_reports_to",
                        error_code="INVALID_REPORTING_TARGET",
                        message=(
                            f"Internal actor {tr.actor_id!r} cannot report to "
                            f"non-internal {tr.new_reports_to!r}"
                        ),
                    )
                )
        for a_idx, gid in enumerate(tr.add_group_ids):
            if gid not in all_group_ids:
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"delta.transfers[{t_idx}].add_group_ids[{a_idx}]",
                        error_code="DANGLING_REFERENCE",
                        message=f"Transfer references unknown group {gid!r}",
                    )
                )
        for r_idx, gid in enumerate(tr.remove_group_ids):
            if gid not in all_group_ids:
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"delta.transfers[{t_idx}].remove_group_ids[{r_idx}]",
                        error_code="DANGLING_REFERENCE",
                        message=f"Transfer references unknown group {gid!r}",
                    )
                )

    # 5. Validate departure obligation reassignment & active subordinates!
    for d_idx, dep in enumerate(delta.departures):
        if (
            dep.reassign_open_obligations_to is not None
            and dep.reassign_open_obligations_to not in active_post_delta
        ):
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.departures[{d_idx}].reassign_open_obligations_to",
                    error_code="DANGLING_REFERENCE",
                    message=(
                        f"Reassignment target {dep.reassign_open_obligations_to!r} "
                        "is unknown or also departing"
                    ),
                )
            )
        for sub_id, mgr_id in sorted(active_reporting_map.items()):
            if (
                mgr_id == dep.actor_id
                and sub_id in active_post_delta
                and sub_id not in reassigned_report_actors
            ):
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"delta.departures[{d_idx}]",
                        error_code="UNREASSIGNED_SUBORDINATE",
                        message=(
                            f"Active subordinate {sub_id!r} still reports to departing actor "
                            f"{dep.actor_id!r}; reassign via delta.transfers"
                        ),
                    )
                )

    # 6. Validate new_seed_entities & compute post-delta known entity universe
    all_entity_ids = set(existing_entity_ids)
    if delta.new_charter is not None:
        all_entity_ids.add(delta.new_charter.entity_id)
    new_seed_ids: set[str] = set()
    for s_idx, se in enumerate(delta.new_seed_entities):
        if se.entity_id in new_seed_ids:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.new_seed_entities[{s_idx}].entity_id",
                    error_code="DUPLICATE_ID",
                    message=f"Duplicate seed entity_id {se.entity_id!r} in delta",
                )
            )
        new_seed_ids.add(se.entity_id)
        all_entity_ids.add(se.entity_id)

    for s_idx, se in enumerate(delta.new_seed_entities):
        if se.author_actor_id not in all_actor_ids:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.new_seed_entities[{s_idx}].author_actor_id",
                    error_code="DANGLING_REFERENCE",
                    message=(
                        f"Seed entity {se.entity_id!r} references unknown author "
                        f"{se.author_actor_id!r}"
                    ),
                )
            )
        if (
            se.parent_entity_id is not None
            and se.parent_entity_id not in all_entity_ids
            and se.parent_entity_id not in all_group_ids
        ):
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.new_seed_entities[{s_idx}].parent_entity_id",
                    error_code="DANGLING_REFERENCE",
                    message=(
                        f"Seed entity {se.entity_id!r} references unknown parent "
                        f"{se.parent_entity_id!r}"
                    ),
                )
            )
        for a_idx, aid in enumerate(se.shared_with_actor_ids):
            if aid not in all_actor_ids:
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"delta.new_seed_entities[{s_idx}].shared_with_actor_ids[{a_idx}]",
                        error_code="DANGLING_REFERENCE",
                        message=f"Unknown shared actor {aid!r}",
                    )
                )
        for g_idx, gid in enumerate(se.shared_with_group_ids):
            if gid not in all_group_ids:
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"delta.new_seed_entities[{s_idx}].shared_with_group_ids[{g_idx}]",
                        error_code="DANGLING_REFERENCE",
                        message=f"Unknown shared group {gid!r}",
                    )
                )

    # 7. Validate new_outcomes & new_routines (owner, requester, source_entity_id, duplicate ID)
    seen_ob_ids = set(existing_obligation_ids)
    for o_idx, oc in enumerate(delta.new_outcomes):
        if oc.obligation_id in seen_ob_ids:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.new_outcomes[{o_idx}].obligation_id",
                    error_code="DUPLICATE_ID",
                    message=f"Duplicate or existing obligation_id {oc.obligation_id!r}",
                )
            )
        seen_ob_ids.add(oc.obligation_id)
        if oc.owner_id not in active_post_delta:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.new_outcomes[{o_idx}].owner_id",
                    error_code="DANGLING_REFERENCE",
                    message=f"New outcome owner {oc.owner_id!r} is unknown or departed",
                )
            )
        if oc.requester_id not in all_actor_ids and oc.requester_id != "system":
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.new_outcomes[{o_idx}].requester_id",
                    error_code="DANGLING_REFERENCE",
                    message=f"New outcome requester {oc.requester_id!r} is unknown",
                )
            )
        if oc.source_entity_id not in all_entity_ids:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.new_outcomes[{o_idx}].source_entity_id",
                    error_code="DANGLING_REFERENCE",
                    message=f"New outcome source_entity_id {oc.source_entity_id!r} is unknown",
                )
            )

    for r_idx, rt in enumerate(delta.new_routines):
        if rt.obligation_id in seen_ob_ids:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.new_routines[{r_idx}].obligation_id",
                    error_code="DUPLICATE_ID",
                    message=f"Duplicate or existing obligation_id {rt.obligation_id!r}",
                )
            )
        seen_ob_ids.add(rt.obligation_id)
        if rt.owner_id not in active_post_delta:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.new_routines[{r_idx}].owner_id",
                    error_code="DANGLING_REFERENCE",
                    message=f"New routine owner {rt.owner_id!r} is unknown or departed",
                )
            )
        if rt.requester_id not in all_actor_ids and rt.requester_id != "system":
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.new_routines[{r_idx}].requester_id",
                    error_code="DANGLING_REFERENCE",
                    message=f"New routine requester {rt.requester_id!r} is unknown",
                )
            )
        if rt.source_entity_id not in all_entity_ids:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.new_routines[{r_idx}].source_entity_id",
                    error_code="DANGLING_REFERENCE",
                    message=f"New routine source_entity_id {rt.source_entity_id!r} is unknown",
                )
            )

    # 8. Validate arrival flows (both delta.new_arrival_flows and inherited flows)
    seen_new_flows: set[str] = set()
    for f_idx, flow in enumerate(delta.new_arrival_flows):
        if flow.flow_id in seen_new_flows:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"delta.new_arrival_flows[{f_idx}].flow_id",
                    error_code="DUPLICATE_ID",
                    message=f"Duplicate flow_id {flow.flow_id!r}",
                )
            )
        seen_new_flows.add(flow.flow_id)

    for f_idx, flow in enumerate(effective_arrival_flows):
        if flow.channel != "system_notice" and flow.sender_actor_id not in active_post_delta:
            errors.append(
                BootstrapValidationErrorItem(
                    field_path=f"arrival_flows[{f_idx}].sender_actor_id",
                    error_code="DANGLING_REFERENCE",
                    message=(
                        f"Arrival flow {flow.flow_id!r} references unknown/departed sender "
                        f"{flow.sender_actor_id!r}"
                    ),
                )
            )
        for rec_idx, rid in enumerate(flow.recipient_actor_ids):
            if rid not in active_post_delta:
                errors.append(
                    BootstrapValidationErrorItem(
                        field_path=f"arrival_flows[{f_idx}].recipient_actor_ids[{rec_idx}]",
                        error_code="DANGLING_REFERENCE",
                        message=(
                            f"Arrival flow {flow.flow_id!r} references unknown/departed "
                            f"recipient {rid!r}"
                        ),
                    )
                )

    return tuple(errors)


__all__ = ["validate_continuation_delta"]
