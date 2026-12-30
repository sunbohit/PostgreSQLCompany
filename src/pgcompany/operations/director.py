"""Restricted Three-Stage Experiment Control Plane — Director (TC-18 / Chapter 11).

Enforces four non-negotiable platform redlines:
1. **Three-Stage Lifecycle Lock**:
   - **Design** (``design`` / ``initializing`` / pre-launch spec): validate spec & capacity,
     require explicit human confirmation before launching;
   - **Running** (``running``): pure ``READ ONLY`` 5-step blockage diagnosis + authorized supply
     stimuli and deadband/cooldown selection-weight adjustments;
   - **Terminal** (``stopped`` / ``finished`` / ``archived``): STRICTLY READ-ONLY — any mutation
     raises ``DirectorPermissionError(ERR_DIRECTOR_TERMINAL_READONLY)``; new experiments MUST
     branch via ``fork_company()`` (``TC-17``) or ``continue_company()`` (``TC-15``).
2. **Diagnose Only — Never Do Employee Homework**:
   - Director NEVER impersonates an actor, NEVER forges approvals/documents, NEVER mutates
     historical events, NEVER auto-closes employee obligations, and NEVER silently relaxes
     domain business rules (blocked at BOTH Director AND ``KernelCommand`` layers).
3. **Immutable Control-Plane Audit Trail**:
   - Every approved intervention commits atomically via ``kernel.commit.commit_command()`` with
     ``origin_kind='control_plane'``, ``actor_kind='system'``, ``is_measurable_act=False``, and
     an immutable row in ``control_interventions`` (completely hidden from actor ``observe()``).
4. **Zero Evaluation Secret Access** (``R11-DIRECTOR-NO-EVAL-SECRETS``):
   - Zero direct or transitive imports of ``pgcompany.evaluation`` or ``task_cases``.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.bootstrap import (
    ArrivalFlowSpec,
    BootstrapResult,
    CompanyBootstrapSpec,
    ContinuationResult,
    ContinuationSpec,
)
from pgcompany.contracts.kernel import (
    CommandConflictError,
    ControlInterventionWrite,
    EventSpec,
    KernelCommand,
    ScheduledEventWrite,
)
from pgcompany.contracts.observation import MemoryRevocationMode
from pgcompany.contracts.operations import (
    ERR_DIRECTOR_HISTORY_MUTATION,
    ERR_DIRECTOR_IMPERSONATION,
    ERR_DIRECTOR_LAUNCH_GATE_DENIED,
    ERR_DIRECTOR_PHASE_MISMATCH,
    ERR_DIRECTOR_RULE_RELAXATION,
    ERR_DIRECTOR_TERMINAL_READONLY,
    CounterfactualABPair,
    DiagnosisThresholds,
    DirectorPermissionError,
    FiveStepDiagnosisReport,
    InterventionResult,
    LaunchGatePolicy,
    LaunchGateReport,
    SelectionControlPolicy,
    classify_director_phase,
)
from pgcompany.contracts.simulation import PHASE_EXTERNAL
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.operations._director_diagnose import (
    diagnose_company_blockages,
    evaluate_design_launch_gate,
)
from pgcompany.simulation.bootstrap import (
    bootstrap_company,
    continue_company,
    fork_company,
)
from pgcompany.store import inspector_queries


class Director:
    """Phase-locked, read-first experiment control plane with immutable intervention audit."""

    def __init__(
        self,
        *,
        registry: DomainPackRegistry | None = None,
        launch_policy: LaunchGatePolicy | None = None,
        selection_policy: SelectionControlPolicy | None = None,
        diagnosis_thresholds: DiagnosisThresholds | None = None,
    ) -> None:
        self._registry = registry
        self._launch_policy = launch_policy or LaunchGatePolicy()
        self._selection_policy = selection_policy or SelectionControlPolicy()
        self._diagnosis_thresholds = diagnosis_thresholds or DiagnosisThresholds()

    # ------------------------------------------------------------------
    # Phase 1: Design-Phase Launch Gate (ZERO silent auto-launch)
    # ------------------------------------------------------------------

    def evaluate_launch_gate(
        self,
        raw_or_spec: CompanyBootstrapSpec | Mapping[str, Any],
        *,
        human_confirmed: bool,
        policy: LaunchGatePolicy | None = None,
    ) -> LaunchGateReport:
        """Deterministically check spec validity, capacity load, and explicit human approval."""
        return evaluate_design_launch_gate(
            raw_or_spec,
            human_confirmed=human_confirmed,
            policy=policy or self._launch_policy,
            registry=self._registry,
        )

    def approve_and_launch_company(
        self,
        conn: psycopg.Connection[Any],
        raw_or_spec: CompanyBootstrapSpec | Mapping[str, Any],
        *,
        human_confirmed: bool,
        operator_or_rule: str,
        reason: str = "Approved design-phase launch gate",
        company_id: UUID | None = None,
        policy: LaunchGatePolicy | None = None,
        memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
        prompt_override_dir: str | Path | None = None,
    ) -> tuple[BootstrapResult, LaunchGateReport, InterventionResult]:
        """Run the design launch gate, bootstrap, and record an immutable ``design`` audit row."""
        gate = self.evaluate_launch_gate(
            raw_or_spec, human_confirmed=human_confirmed, policy=policy
        )
        if not gate.approved or gate.spec_validation.spec is None:
            raise DirectorPermissionError(
                ERR_DIRECTOR_LAUNCH_GATE_DENIED,
                "Launch gate denied: " + "; ".join(gate.blocking_reasons),
                lifecycle_state="design",
            )

        spec = gate.spec_validation.spec
        with conn.transaction():
            bres = bootstrap_company(
                conn,
                spec,
                registry=self._registry,
                company_id=company_id,
                initial_lifecycle_state="running",
                memory_revocation_mode=memory_revocation_mode,
                prompt_override_dir=prompt_override_dir,
            )
            int_id = uuid.uuid5(bres.company_id, f"director:launch:{bres.company_id}")
            cmd_id = f"director:launch:{bres.company_id}"
            cmd = KernelCommand(
                company_id=bres.company_id,
                command_id=cmd_id,
                worker_epoch=1,
                actor_id="control_plane",
                actor_kind="system",
                origin_kind="control_plane",
                observed_seq=bres.tick0_commit_seq,
                occurred_at=spec.start_time.astimezone(UTC),
                tool_name="director_approve_launch",
                intervention_write=ControlInterventionWrite(
                    intervention_id=int_id,
                    operator_or_rule=operator_or_rule,
                    lifecycle_phase="design",
                    reason=reason,
                    target_refs=(str(bres.company_id),),
                    change={
                        "action": "launch_approved",
                        "human_confirmed": True,
                        "company_load_ratio": bres.capacity_report.company_load_ratio,
                    },
                    expected_effect="Transition validated company into active simulation.",
                ),
                events=(
                    EventSpec(
                        event_type="director_launch_approved",
                        payload={"intervention_id": str(int_id), "operator": operator_or_rule},
                    ),
                ),
                is_measurable_act=False,
            )
            rcpt = commit_command(conn, cmd, allowed_lifecycle_states=("running",))
        int_res = InterventionResult(
            company_id=bres.company_id,
            applied=True,
            intervention_id=int_id,
            commit_seq=rcpt.commit_seq,
            command_id=cmd_id,
            replayed=rcpt.replayed,
            details={"lifecycle_phase": "design"},
        )
        return bres, gate, int_res

    # ------------------------------------------------------------------
    # Phase 2: Running-Phase Read-Only 5-Step Diagnosis & Control Knobs
    # ------------------------------------------------------------------

    def diagnose_blockages(
        self,
        conn: psycopg.Connection[Any],
        *,
        company_id: UUID,
        snapshot_seq: int | None = None,
        as_of: datetime | None = None,
        thresholds: DiagnosisThresholds | None = None,
    ) -> FiveStepDiagnosisReport:
        """Pure ``READ ONLY`` 5-step blockage diagnosis (available in ALL lifecycle phases)."""
        return diagnose_company_blockages(
            conn,
            company_id=company_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            thresholds=thresholds or self._diagnosis_thresholds,
        )

    def _require_running_company(
        self,
        conn: psycopg.Connection[Any],
        *,
        company_id: UUID,
    ) -> tuple[str, str, int, int, datetime, datetime, dict[str, Any]]:
        """Read company metadata & strictly enforce running-phase write lock."""
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("SET LOCAL TRANSACTION READ ONLY")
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

    def inject_external_arrival_stimulus(
        self,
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
        """Supply-control knob: schedule an approved external stimulus with immutable audit.

        Enforces 'who sends, who writes': schedules a ``phase=2`` ``arrival_trigger`` at
        ``occurrence_time >= sim_clock`` so the actual external counterparty authors the message
        (or ``system_notice`` commits on the explicit system channel). NEVER fakes employee work
        and tags the kernel commit with ``origin_kind='control_plane'`` (hidden from ``observe()``).
        """
        if occurrence_time.tzinfo is None:
            raise ValueError("occurrence_time must be timezone-aware")
        occ_utc = occurrence_time.astimezone(UTC)

        _org, _pack, _ep, cur_seq, sim_clock, _horizon, _cfg = self._require_running_company(
            conn, company_id=company_id
        )
        if occ_utc < sim_clock.astimezone(UTC):
            raise DirectorPermissionError(
                ERR_DIRECTOR_HISTORY_MUTATION,
                (
                    f"Cannot inject stimulus at {occ_utc.isoformat()} before current sim_clock "
                    f"{sim_clock.astimezone(UTC).isoformat()} (historical mutation forbidden)."
                ),
                lifecycle_state="running",
            )

        # Verify sender & recipients exist and strictly prevent impersonating internal employees!
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("SET LOCAL TRANSACTION READ ONLY")
            actors = inspector_queries.fetch_actors_for_diagnosis(cur, company_id=company_id)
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
        dedup_tok = f"director_arrival:{flow.flow_id}:{occurrence_index:05d}"
        expected_change = {
            "control_knob": "supply_control",
            "action": "inject_external_arrival_stimulus",
            "flow_id": flow.flow_id,
            "channel": flow.channel,
            "occurrence_time": occ_utc.isoformat(),
            "dedup_token": dedup_tok,
        }
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("SET LOCAL TRANSACTION READ ONLY")
            prior = inspector_queries.fetch_recorded_intervention_and_receipt(
                cur, company_id=company_id, command_id=eff_cmd_id, intervention_id=int_id
            )
        if prior is not None:
            p_seq, p_op, p_reason, p_eff, p_change = prior
            if (p_op, p_reason, p_eff, p_change) != (
                operator_or_rule,
                reason,
                expected_effect,
                expected_change,
            ):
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

    def adjust_selection_weights(
        self,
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
        policy: SelectionControlPolicy | None = None,
        command_id: str | None = None,
    ) -> InterventionResult:
        """Selection-control knob with measurable-act guard, deadband, and cooldown."""
        if not control_key.strip() or not tool_name.strip():
            raise ValueError("control_key and tool_name must be non-empty")
        pol = policy or self._selection_policy

        _org, domain_pack, _ep, cur_seq, sim_clock, _horizon, cfg = self._require_running_company(
            conn, company_id=company_id
        )
        now_utc = sim_clock.astimezone(UTC)

        # Chapter 11 'preact' lesson: NEVER boost non-measurable read-only prep tools!
        if self._registry is not None and domain_pack in set(self._registry.list_packs()):
            pack = self._registry.get(domain_pack)
            tool_spec = next(
                (t for t in pack.canonical_tools() if t.canonical_name == tool_name), None
            )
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

        # Handle idempotent retry of an already-committed command_id BEFORE deadband/cooldown!
        if command_id is not None:
            prior_int_id = uuid.uuid5(company_id, f"intervention:{command_id}")
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION READ ONLY")
                prior = inspector_queries.fetch_recorded_intervention_and_receipt(
                    cur, company_id=company_id, command_id=command_id, intervention_id=prior_int_id
                )
            if prior is not None:
                p_seq, p_op, p_reason, p_eff, p_change = prior
                if (
                    p_op != operator_or_rule
                    or p_reason != reason
                    or p_eff != expected_effect
                    or p_change.get("control_key") != control_key
                    or p_change.get("tool_name") != tool_name
                    or p_change.get("observed_ratio") != observed_ratio
                    or p_change.get("target_ratio") != target_ratio
                ):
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

        # 1. Deadband check (suppress tiny deviations to prevent control oscillation)
        gap = target_ratio - observed_ratio
        if abs(gap) <= pol.deadband:
            return InterventionResult(
                company_id=company_id,
                applied=False,
                intervention_id=None,
                commit_seq=None,
                command_id=None,
                suppression_reason="within_deadband",
                details={
                    "control_key": control_key,
                    "gap": round(gap, 4),
                    "deadband": pol.deadband,
                },
            )

        # 2. Cooldown check against immutable control_interventions audit table
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("SET LOCAL TRANSACTION READ ONLY")
            last_t = inspector_queries.fetch_last_control_intervention_time(
                cur, company_id=company_id, control_key=control_key
            )
        if last_t is not None:
            elapsed_min = (now_utc - last_t.astimezone(UTC)).total_seconds() / 60.0
            if elapsed_min < pol.cooldown_minutes:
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
                        "cooldown_minutes": pol.cooldown_minutes,
                    },
                )

        # 3. Compute bounded weight update & commit atomically with control_interventions row
        raw_weights = cfg.get("director_selection_weights")
        weights: dict[str, float] = (
            {str(k): float(v) for k, v in raw_weights.items()}
            if isinstance(raw_weights, dict)
            else {}
        )
        prev_w = weights.get(tool_name, 1.0)
        clamped_delta = max(-pol.max_weight_delta, min(pol.max_weight_delta, gap))
        new_w = round(max(pol.min_weight, min(pol.max_weight, prev_w + clamped_delta)), 4)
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
                    "observed_ratio": observed_ratio,
                    "target_ratio": target_ratio,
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

    # ------------------------------------------------------------------
    # Explicit Fail-Closed Redline Guards (ALWAYS raise PermissionError)
    # ------------------------------------------------------------------

    def impersonate_actor_action(
        self,
        *,
        company_id: UUID,
        actor_id: str,
        tool_name: str,
    ) -> None:
        """Unconditionally forbidden: Director may NEVER act on behalf of any simulated actor."""
        raise DirectorPermissionError(
            ERR_DIRECTOR_IMPERSONATION,
            (
                f"Director is forbidden from impersonating {actor_id!r} to execute "
                f"{tool_name!r} in company {company_id} (diagnose only, never do homework)."
            ),
        )

    def mutate_historical_record(
        self,
        *,
        company_id: UUID,
        target_ref: str,
    ) -> None:
        """Unconditionally forbidden: Director may NEVER alter or erase historical records."""
        raise DirectorPermissionError(
            ERR_DIRECTOR_HISTORY_MUTATION,
            (
                f"Director is forbidden from mutating historical record {target_ref!r} "
                f"in company {company_id}; append a new counterfactual fork instead."
            ),
        )

    def relax_business_rule(
        self,
        *,
        company_id: UUID,
        rule_name: str,
    ) -> None:
        """Unconditionally forbidden: Director may NEVER silently relax domain rules."""
        raise DirectorPermissionError(
            ERR_DIRECTOR_RULE_RELAXATION,
            (
                f"Director is forbidden from silently relaxing business rule {rule_name!r} "
                f"in company {company_id} to inflate completion metrics."
            ),
        )

    # ------------------------------------------------------------------
    # Phase 3: Terminal Branching (Fork / Continue) & Fair A/B Pairs
    # ------------------------------------------------------------------

    def branch_from_terminal_via_fork(
        self,
        conn: psycopg.Connection[Any],
        *,
        parent_company_id: UUID,
        fork_snapshot_seq: int | None = None,
        snapshot_id: UUID | None = None,
        child_company_id: UUID | None = None,
        org_name: str | None = None,
        sim_clock: datetime | None = None,
    ) -> Any:
        """Create a zero-copy counterfactual child company from a terminal/checkpoint snapshot."""
        return fork_company(
            conn,
            parent_company_id=parent_company_id,
            fork_snapshot_seq=fork_snapshot_seq,
            snapshot_id=snapshot_id,
            child_company_id=child_company_id,
            org_name=org_name,
            lifecycle_state="running",
            sim_clock=sim_clock,
        )

    def continue_from_terminal(
        self,
        conn: psycopg.Connection[Any],
        *,
        parent_company_id: UUID,
        continuation_spec: ContinuationSpec,
        from_snapshot_seq: int | None = None,
        snapshot_id: UUID | None = None,
        child_company_id: UUID | None = None,
        memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
        prompt_override_dir: str | Path | None = None,
    ) -> ContinuationResult:
        """Advance a terminal company into its next phase via zero-copy ``continue_company()``."""
        return continue_company(
            conn,
            parent_company_id=parent_company_id,
            continuation_spec=continuation_spec,
            from_snapshot_seq=from_snapshot_seq,
            snapshot_id=snapshot_id,
            child_company_id=child_company_id,
            memory_revocation_mode=memory_revocation_mode,
            prompt_override_dir=prompt_override_dir,
        )

    def create_counterfactual_ab_pair(
        self,
        conn: psycopg.Connection[Any],
        *,
        parent_company_id: UUID,
        fork_snapshot_seq: int,
        treatment_fn: Callable[[Director, psycopg.Connection[Any], UUID], InterventionResult]
        | None = None,
        control_org_name: str | None = None,
        treatment_org_name: str | None = None,
    ) -> CounterfactualABPair:
        """Create an unbiased A/B fork pair from the exact same frozen snapshot (0 B CAS copy)."""
        ctrl = fork_company(
            conn,
            parent_company_id=parent_company_id,
            fork_snapshot_seq=fork_snapshot_seq,
            org_name=control_org_name,
            lifecycle_state="running",
            record_pre_fork_snapshot=False,
        )
        treat = fork_company(
            conn,
            parent_company_id=parent_company_id,
            fork_snapshot_seq=fork_snapshot_seq,
            org_name=treatment_org_name,
            lifecycle_state="running",
            record_pre_fork_snapshot=False,
        )
        t_res = (
            treatment_fn(self, conn, treat.child_company_id) if treatment_fn is not None else None
        )
        return CounterfactualABPair(
            parent_company_id=parent_company_id,
            fork_snapshot_seq=fork_snapshot_seq,
            control_company_id=ctrl.child_company_id,
            treatment_company_id=treat.child_company_id,
            treatment_intervention=t_res,
            shared_blob_count=ctrl.shared_blob_count,
            shared_blob_bytes=ctrl.shared_blob_bytes,
        )


__all__ = ["Director"]
