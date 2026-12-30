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
from datetime import UTC, datetime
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
    ControlInterventionWrite,
    EventSpec,
    KernelCommand,
)
from pgcompany.contracts.observation import MemoryRevocationMode
from pgcompany.contracts.operations import (
    ERR_DIRECTOR_HISTORY_MUTATION,
    ERR_DIRECTOR_IMPERSONATION,
    ERR_DIRECTOR_LAUNCH_GATE_DENIED,
    ERR_DIRECTOR_RULE_RELAXATION,
    CounterfactualABPair,
    DiagnosisThresholds,
    DirectorPermissionError,
    FiveStepDiagnosisReport,
    InterventionResult,
    LaunchGatePolicy,
    LaunchGateReport,
    SelectionControlPolicy,
)
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.operations._director_controls import (
    execute_external_arrival_stimulus,
    execute_selection_weight_adjustment,
)
from pgcompany.operations._director_diagnose import (
    diagnose_company_blockages,
    evaluate_design_launch_gate,
)
from pgcompany.simulation.bootstrap import (
    bootstrap_company,
    continue_company,
    fork_company,
)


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
        """Supply-control knob: schedule an approved external stimulus with immutable audit."""
        return execute_external_arrival_stimulus(
            conn,
            company_id=company_id,
            worker_epoch=worker_epoch,
            flow=flow,
            occurrence_time=occurrence_time,
            operator_or_rule=operator_or_rule,
            reason=reason,
            expected_effect=expected_effect,
            occurrence_index=occurrence_index,
            command_id=command_id,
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
        """Selection-control knob with measurable-act guard, deadband, and cooldown.

        Note: In M3, bounded weights are durably persisted to
        ``companies.config_json["director_selection_weights"]`` alongside an immutable
        ``control_interventions`` audit row for downstream runtime orchestration and ``TC-30``.
        """
        return execute_selection_weight_adjustment(
            conn,
            company_id=company_id,
            worker_epoch=worker_epoch,
            control_key=control_key,
            tool_name=tool_name,
            observed_ratio=observed_ratio,
            target_ratio=target_ratio,
            operator_or_rule=operator_or_rule,
            reason=reason,
            expected_effect=expected_effect,
            policy=policy or self._selection_policy,
            registry=self._registry,
            command_id=command_id,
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
        control_company_id: UUID | None = None,
        treatment_company_id: UUID | None = None,
    ) -> CounterfactualABPair:
        """Create an unbiased A/B fork pair atomically (0 B CAS copy; rolls back on error)."""
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            ctrl = fork_company(
                conn,
                parent_company_id=parent_company_id,
                fork_snapshot_seq=fork_snapshot_seq,
                child_company_id=control_company_id,
                org_name=control_org_name,
                lifecycle_state="running",
                record_pre_fork_snapshot=False,
            )
            treat = fork_company(
                conn,
                parent_company_id=parent_company_id,
                fork_snapshot_seq=fork_snapshot_seq,
                child_company_id=treatment_company_id,
                org_name=treatment_org_name,
                lifecycle_state="running",
                record_pre_fork_snapshot=False,
            )
            t_res = (
                treatment_fn(self, conn, treat.child_company_id)
                if treatment_fn is not None
                else None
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
