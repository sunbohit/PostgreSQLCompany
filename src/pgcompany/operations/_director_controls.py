"""Supply-control & selection-control execution helpers for Director (TC-18 / Chapter 11).

Protected by ``R4-OPS-VIA-KERNEL`` (all mutations go through ``kernel.commit.commit_command``)
and ``R11-DIRECTOR-NO-EVAL-SECRETS`` (zero direct/transitive access to evaluation secrets).
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.bootstrap import ArrivalFlowSpec
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.kernel import (
    CommandConflictError,
    ControlInterventionWrite,
    EventSpec,
    KernelCommand,
    ScheduledEventWrite,
    StaleEpochError,
)
from pgcompany.contracts.operations import (
    ERR_DIRECTOR_HISTORY_MUTATION,
    ERR_DIRECTOR_IMPERSONATION,
    ERR_DIRECTOR_PHASE_MISMATCH,
    ERR_DIRECTOR_RULE_RELAXATION,
    ERR_DIRECTOR_TERMINAL_READONLY,
    DirectorPermissionError,
    InterventionResult,
    SelectionControlPolicy,
    classify_director_phase,
)
from pgcompany.contracts.simulation import PHASE_EXTERNAL
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.store import _director_diag_queries, inspector_queries


@contextmanager
def readonly_cursor(conn: psycopg.Connection[Any]) -> Iterator[psycopg.Cursor[Any]]:
    """Open a ``READ ONLY`` cursor cleanly whether or not an outer transaction is active."""
    if conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS:
        with conn.cursor() as cur:
            yield cur
        return
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        yield cur


def validate_unit_ratio(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number in [0.0, 1.0]")
    fval = float(value)
    if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
        raise ValueError(f"{label}={value!r} must be finite and within [0.0, 1.0]")
    return fval


def require_running_company(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
) -> tuple[str, str, int, int, datetime, datetime, dict[str, Any]]:
    """Read company metadata & strictly enforce running-phase write lock."""
    with readonly_cursor(conn) as cur:
        ov = inspector_queries.fetch_company_overview(cur, company_id=company_id)
    if ov is None:
        raise ValueError(f"Company {company_id} does not exist")
    org_name, domain_pack, state, cur_epoch, cur_seq, sim_clock, horizon_end, cfg = ov
    phase = classify_director_phase(state)
    if phase == "terminal":
        raise DirectorPermissionError(
            ERR_DIRECTOR_TERMINAL_READONLY,
            (
                f"Company {company_id} is in terminal state {state!r} and is strictly "
                "read-only. Use branch_from_terminal_via_fork() or continue_from_terminal()."
            ),
            lifecycle_state=state,
        )
    if state != "running":
        raise DirectorPermissionError(
            ERR_DIRECTOR_PHASE_MISMATCH,
            f"Running-phase interventions require lifecycle_state='running', got {state!r}.",
            lifecycle_state=state,
        )
    return org_name, domain_pack, cur_epoch, cur_seq, sim_clock, horizon_end, cfg


def execute_external_arrival_stimulus(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    flow: ArrivalFlowSpec,
    occurrence_time: datetime,
    operator_or_rule: str,
    reason: str,
    expected_effect: str,
    occurrence_index: int = 1,
    command_id: str | None = None,
) -> InterventionResult:
    """Supply-control knob: schedule an approved external stimulus with immutable audit."""
    if occurrence_time.tzinfo is None:
        raise ValueError("occurrence_time must be timezone-aware")
    if occurrence_index < 1:
        raise ValueError("occurrence_index must be >= 1")
    occ_utc = occurrence_time.astimezone(UTC)

    _org, _pack, cur_epoch, cur_seq, sim_clock, horizon_end, _cfg = require_running_company(
        conn, company_id=company_id
    )
    if worker_epoch != cur_epoch:
        raise StaleEpochError(company_id, worker_epoch, cur_epoch)

    if occ_utc < sim_clock.astimezone(UTC):
        raise DirectorPermissionError(
            ERR_DIRECTOR_HISTORY_MUTATION,
            (
                f"Cannot inject stimulus at {occ_utc.isoformat()} before current sim_clock "
                f"{sim_clock.astimezone(UTC).isoformat()} (historical mutation forbidden)."
            ),
            lifecycle_state="running",
        )
    if occ_utc > horizon_end.astimezone(UTC):
        raise ValueError(
            f"Cannot inject stimulus at {occ_utc.isoformat()} past company horizon_end "
            f"{horizon_end.astimezone(UTC).isoformat()}"
        )

    with readonly_cursor(conn) as cur:
        actors = _director_diag_queries.fetch_actors_for_diagnosis(cur, company_id=company_id)
    if flow.channel == "system_notice":
        if flow.sender_actor_id != "system":
            raise DirectorPermissionError(
                ERR_DIRECTOR_IMPERSONATION,
                "system_notice stimulus must use sender_actor_id='system'",
                lifecycle_state="running",
            )
    else:
        s_info = actors.get(flow.sender_actor_id)
        if s_info is None or not s_info[1]:
            raise ValueError(
                f"Stimulus sender {flow.sender_actor_id!r} does not exist or is inactive"
            )
        if s_info[0] != "external":
            raise DirectorPermissionError(
                ERR_DIRECTOR_IMPERSONATION,
                (
                    f"External arrival stimulus cannot use internal actor "
                    f"{flow.sender_actor_id!r} as sender (no employee impersonation)."
                ),
                lifecycle_state="running",
            )
    for rid in flow.recipient_actor_ids:
        r_info = actors.get(rid)
        if r_info is None or not r_info[1]:
            raise ValueError(f"Stimulus recipient {rid!r} does not exist or is inactive")

    eff_cmd_id = command_id or f"director:stimulus:{flow.flow_id}:{occurrence_index:05d}"
    int_id = uuid.uuid5(company_id, f"intervention:{eff_cmd_id}")
    dedup_tok = f"director_arrival:{flow.flow_id}:{occurrence_index:05d}:{int_id.hex[:12]}"
    req_sha = canonical_sha256(
        {
            "operator_or_rule": operator_or_rule,
            "reason": reason,
            "expected_effect": expected_effect,
            "flow": flow.model_dump(mode="json"),
            "occurrence_time": occ_utc.isoformat(),
            "occurrence_index": occurrence_index,
        }
    )
    expected_change = {
        "control_knob": "supply_control",
        "action": "inject_external_arrival_stimulus",
        "flow_id": flow.flow_id,
        "channel": flow.channel,
        "sender_actor_id": flow.sender_actor_id,
        "recipient_actor_ids": list(flow.recipient_actor_ids),
        "occurrence_time": occ_utc.isoformat(),
        "dedup_token": dedup_tok,
        "request_sha256": req_sha,
    }
    with readonly_cursor(conn) as cur:
        prior = inspector_queries.fetch_recorded_intervention_and_receipt(
            cur, company_id=company_id, command_id=eff_cmd_id, intervention_id=int_id
        )
    if prior is not None:
        p_seq, _p_op, _p_reason, _p_eff, p_change = prior
        if p_change.get("request_sha256") != req_sha:
            raise CommandConflictError(
                f"Command {eff_cmd_id!r} already committed with different stimulus parameters"
            )
        return InterventionResult(
            company_id=company_id,
            applied=True,
            intervention_id=int_id,
            commit_seq=p_seq,
            command_id=eff_cmd_id,
            replayed=True,
            details={"dedup_token": dedup_tok, "occurrence_time": occ_utc.isoformat()},
        )

    deadline_iso = (
        (occ_utc + timedelta(minutes=flow.ttl_minutes)).isoformat()
        if flow.ttl_minutes is not None
        else None
    )
    target_refs = tuple(sorted({flow.sender_actor_id, *flow.recipient_actor_ids, flow.flow_id}))

    cmd = KernelCommand(
        company_id=company_id,
        command_id=eff_cmd_id,
        worker_epoch=worker_epoch,
        actor_id="control_plane",
        actor_kind="system",
        origin_kind="control_plane",
        observed_seq=cur_seq,
        occurred_at=sim_clock.astimezone(UTC),
        tool_name="director_inject_stimulus",
        scheduled_events=(
            ScheduledEventWrite(
                scheduled_time=occ_utc,
                phase=PHASE_EXTERNAL,
                event_kind="arrival_trigger",
                actor_id=flow.sender_actor_id,
                dedup_token=dedup_tok,
                payload={
                    "flow_id": flow.flow_id,
                    "title": flow.title,
                    "channel": flow.channel,
                    "sender_actor_id": flow.sender_actor_id,
                    "recipient_actor_ids": list(flow.recipient_actor_ids),
                    "occurrence_index": occurrence_index,
                    "scenario_brief": flow.scenario_brief,
                    "subject_template": flow.subject_template,
                    "body_template": flow.body_template,
                    "deadline_iso": deadline_iso,
                    "ttl_minutes": flow.ttl_minutes,
                    "control_intervention_id": str(int_id),
                },
            ),
        ),
        intervention_write=ControlInterventionWrite(
            intervention_id=int_id,
            operator_or_rule=operator_or_rule,
            lifecycle_phase="running",
            reason=reason,
            target_refs=target_refs,
            change=expected_change,
            expected_effect=expected_effect,
        ),
        events=(
            EventSpec(
                event_type="director_stimulus_injected",
                entity_refs=target_refs,
                payload={
                    "intervention_id": str(int_id),
                    "flow_id": flow.flow_id,
                    "dedup_token": dedup_tok,
                    "occurrence_time": occ_utc.isoformat(),
                },
            ),
        ),
        is_measurable_act=False,
    )
    rcpt = commit_command(conn, cmd, allowed_lifecycle_states=("running",))
    return InterventionResult(
        company_id=company_id,
        applied=True,
        intervention_id=int_id,
        commit_seq=rcpt.commit_seq,
        command_id=eff_cmd_id,
        replayed=rcpt.replayed,
        details={"dedup_token": dedup_tok, "occurrence_time": occ_utc.isoformat()},
    )


def execute_selection_weight_adjustment(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    control_key: str,
    tool_name: str,
    observed_ratio: float,
    target_ratio: float,
    operator_or_rule: str,
    reason: str,
    expected_effect: str,
    policy: SelectionControlPolicy,
    registry: DomainPackRegistry | None = None,
    command_id: str | None = None,
) -> InterventionResult:
    """Selection-control knob with measurable-act guard, deadband, cooldown & idempotency."""
    if not control_key.strip() or not tool_name.strip():
        raise ValueError("control_key and tool_name must be non-empty")
    obs_r = validate_unit_ratio(observed_ratio, "observed_ratio")
    tgt_r = validate_unit_ratio(target_ratio, "target_ratio")

    _org, domain_pack, cur_epoch, cur_seq, sim_clock, _horizon, cfg = require_running_company(
        conn, company_id=company_id
    )
    if worker_epoch != cur_epoch:
        raise StaleEpochError(company_id, worker_epoch, cur_epoch)

    now_utc = sim_clock.astimezone(UTC)

    # Chapter 11 'preact' lesson: NEVER boost non-measurable read-only prep tools!
    if registry is not None and domain_pack in set(registry.list_packs()):
        pack = registry.get(domain_pack)
        tool_spec = next((t for t in pack.canonical_tools() if t.canonical_name == tool_name), None)
        if tool_spec is None:
            raise ValueError(f"Tool {tool_name!r} is not declared in pack {domain_pack!r}")
        if tool_spec.kind == "read":
            raise DirectorPermissionError(
                ERR_DIRECTOR_RULE_RELAXATION,
                (
                    f"Tool {tool_name!r} is a non-measurable read/prep tool and cannot be "
                    "boosted as a selection-control deliverable."
                ),
                lifecycle_state="running",
            )
    elif tool_name == "read_record":
        raise DirectorPermissionError(
            ERR_DIRECTOR_RULE_RELAXATION,
            "Non-measurable read tool 'read_record' cannot be boosted by selection control.",
            lifecycle_state="running",
        )

    req_sha = canonical_sha256(
        {
            "operator_or_rule": operator_or_rule,
            "reason": reason,
            "expected_effect": expected_effect,
            "control_key": control_key,
            "tool_name": tool_name,
            "observed_ratio": obs_r,
            "target_ratio": tgt_r,
        }
    )

    if command_id is not None:
        prior_int_id = uuid.uuid5(company_id, f"intervention:{command_id}")
        with readonly_cursor(conn) as cur:
            prior = inspector_queries.fetch_recorded_intervention_and_receipt(
                cur, company_id=company_id, command_id=command_id, intervention_id=prior_int_id
            )
        if prior is not None:
            p_seq, _p_op, _p_reason, _p_eff, p_change = prior
            if p_change.get("request_sha256") != req_sha:
                raise CommandConflictError(
                    f"Command {command_id!r} already committed with different selection args"
                )
            return InterventionResult(
                company_id=company_id,
                applied=True,
                intervention_id=prior_int_id,
                commit_seq=p_seq,
                command_id=command_id,
                replayed=True,
                details={
                    "previous_weight": p_change.get("previous_weight"),
                    "new_weight": p_change.get("new_weight"),
                },
            )

    gap = tgt_r - obs_r
    if abs(gap) <= policy.deadband:
        return InterventionResult(
            company_id=company_id,
            applied=False,
            intervention_id=None,
            commit_seq=None,
            command_id=None,
            suppression_reason="within_deadband",
            details={"control_key": control_key, "gap": round(gap, 4), "deadband": policy.deadband},
        )

    with readonly_cursor(conn) as cur:
        last_t = inspector_queries.fetch_last_control_intervention_time(
            cur, company_id=company_id, control_key=control_key
        )
    if last_t is not None:
        elapsed_min = (now_utc - last_t.astimezone(UTC)).total_seconds() / 60.0
        if elapsed_min < policy.cooldown_minutes:
            return InterventionResult(
                company_id=company_id,
                applied=False,
                intervention_id=None,
                commit_seq=None,
                command_id=None,
                suppression_reason="cooldown_active",
                details={
                    "control_key": control_key,
                    "elapsed_minutes": round(elapsed_min, 2),
                    "cooldown_minutes": policy.cooldown_minutes,
                },
            )

    raw_weights = cfg.get("director_selection_weights")
    weights: dict[str, float] = (
        {str(k): float(v) for k, v in raw_weights.items()} if isinstance(raw_weights, dict) else {}
    )
    prev_w = weights.get(tool_name, 1.0)
    clamped_delta = max(-policy.max_weight_delta, min(policy.max_weight_delta, gap))
    new_w = round(max(policy.min_weight, min(policy.max_weight, prev_w + clamped_delta)), 4)
    weights[tool_name] = new_w

    eff_cmd_id = command_id or f"director:sel:{control_key}:{cur_seq}"
    int_id = uuid.uuid5(company_id, f"intervention:{eff_cmd_id}")

    cmd = KernelCommand(
        company_id=company_id,
        command_id=eff_cmd_id,
        worker_epoch=worker_epoch,
        actor_id="control_plane",
        actor_kind="system",
        origin_kind="control_plane",
        observed_seq=cur_seq,
        occurred_at=now_utc,
        tool_name="director_adjust_selection_weights",
        config_patch={"director_selection_weights": weights},
        intervention_write=ControlInterventionWrite(
            intervention_id=int_id,
            operator_or_rule=operator_or_rule,
            lifecycle_phase="running",
            reason=reason,
            target_refs=(tool_name, control_key),
            change={
                "control_knob": "selection_control",
                "control_key": control_key,
                "tool_name": tool_name,
                "previous_weight": prev_w,
                "new_weight": new_w,
                "observed_ratio": obs_r,
                "target_ratio": tgt_r,
                "request_sha256": req_sha,
            },
            expected_effect=expected_effect,
        ),
        events=(
            EventSpec(
                event_type="director_selection_weight_adjusted",
                entity_refs=(tool_name,),
                payload={
                    "intervention_id": str(int_id),
                    "control_key": control_key,
                    "tool_name": tool_name,
                    "new_weight": new_w,
                },
            ),
        ),
        is_measurable_act=False,
    )
    rcpt = commit_command(conn, cmd, allowed_lifecycle_states=("running",))
    return InterventionResult(
        company_id=company_id,
        applied=True,
        intervention_id=int_id,
        commit_seq=rcpt.commit_seq,
        command_id=eff_cmd_id,
        replayed=rcpt.replayed,
        details={"previous_weight": prev_w, "new_weight": new_w},
    )


__all__ = [
    "execute_external_arrival_stimulus",
    "execute_selection_weight_adjustment",
    "readonly_cursor",
    "require_running_company",
    "validate_unit_ratio",
]
