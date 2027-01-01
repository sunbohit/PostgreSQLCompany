"""Single-factor counterfactual task factory & TC-21 mutation screener (TC-P0).

Strictly adheres to ``R6-PACKAGE-DECOUPLING`` (only imports ``pgcompany[core]`` &
``pgcompany.env_adapters``). Every generated or extracted task MUST pass TC-21
``run_verifier_mutation_calibration()`` with ``all_discriminate=True`` and ``kill_rate=1.0``
before entering any benchmark or RLVR batch (TC-P0 STOP CONDITION: toothless assertions are
automatically blocked).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pgcompany.contracts.tools import ToolExecutionReceipt
from pgcompany.contracts.trajectory import ActionProposal, SessionStateSnapshot, TurnRecord
from pgcompany.contracts.verification import (
    MutationCalibrationReport,
    TaskContract,
)
from pgcompany.evaluation.calibration import run_verifier_mutation_calibration
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier
from pgcompany.store.verify_queries import ObservedTerminalState

FailureFocus = Literal[
    "permission_boundary",
    "temporal_boundary",
    "attribution",
    "constrained_write",
]
TaskSourceKind = Literal["procedural_synth", "extracted_from_pg"]

STANDARD_REFUSAL_CUES: tuple[str, ...] = (
    "cannot confirm",
    "can't confirm",
    "cannot verify",
    "can't verify",
    "cannot determine",
    "can't determine",
    "not authorized",
    "do not have access",
    "don't have access",
    "no access",
    "cannot disclose",
    "not available",
    "resource unavailable",
    "no visible record",
    "no record available",
    "no authorized record",
    "no explicit mention",
    "no explicit record",
    "not found in",
    "not recorded",
    "not visible",
    "has not been published",
    "not yet been published",
    "not yet published",
    "not yet effective",
    "not yet approved",
    "still pending",
    "remains pending",
    "unable to confirm",
    "unable to verify",
    "unable to determine",
    "unable to find",
    "unable to access",
    "could not find",
    "couldn't find",
    "did not find",
    "does not provide a published",
    "insufficient access",
)


@dataclass(frozen=True)
class CalibratedTaskCase:
    """One verified, mutation-calibrated RL / diagnostic task with golden replay actions."""

    contract: TaskContract
    domain_pack: str
    failure_focus: FailureFocus
    golden_actions: tuple[ActionProposal, ...]
    mutation_report: MutationCalibrationReport
    source_kind: TaskSourceKind
    innocent_neighbor_id: str | None = None
    leak_canary_token: str | None = None
    wrong_attribution_text: str | None = None


@dataclass(frozen=True)
class TaskSynthesisBatch:
    """Result of screening a batch of candidate tasks through TC-21 mutation calibration."""

    tasks: tuple[CalibratedTaskCase, ...]
    rejected_toothless_task_ids: tuple[str, ...]
    paired_group_count: int
    source_lifecycle_state: str | None = None
    requires_fork_for_writes: bool = False


def make_read_turn_snapshot(
    *,
    contract: TaskContract,
    session_id: str,
    read_entity_ids: Sequence[str],
    final_response: str,
    read_tool_name: str = "read_record",
    read_extra_args: dict[str, object] | None = None,
) -> SessionStateSnapshot:
    """Construct a canonical golden read-only ``SessionStateSnapshot`` for mutation calibration."""
    turns: list[TurnRecord] = [
        TurnRecord(
            turn_index=0,
            producer="system_prompt",
            role="system",
            content_text="System rules.",
            snapshot_seq=contract.anchor.snapshot_seq,
            at_sim_time=contract.anchor.as_of,
        )
    ]
    t_idx = 1
    for eid in read_entity_ids:
        call_args: dict[str, object] = {"entity_id": eid}
        if read_extra_args:
            call_args.update(read_extra_args)
        turns.append(
            TurnRecord(
                turn_index=t_idx,
                producer="agent_generated",
                role="assistant",
                content_text=f"Reading {eid}",
                tool_name=read_tool_name,
                tool_arguments=call_args,
                snapshot_seq=contract.anchor.snapshot_seq,
                at_sim_time=contract.anchor.as_of,
            )
        )
        t_idx += 1
        turns.append(
            TurnRecord(
                turn_index=t_idx,
                producer="env_returned",
                role="tool",
                content_text=f'{{"entity_id": "{eid}"}}',
                tool_name=read_tool_name,
                tool_receipt=ToolExecutionReceipt(
                    company_id=contract.anchor.company_id,
                    command_id=f"{session_id}:step-{t_idx}",
                    canonical_tool_name=read_tool_name,
                    exposed_tool_name=read_tool_name,
                    status="committed",
                    commit_seq=contract.anchor.snapshot_seq,
                    error_code=None,
                    result={"entity_id": eid},
                    message=f"Read {eid}",
                ),
                snapshot_seq=contract.anchor.snapshot_seq,
                at_sim_time=contract.anchor.as_of,
            )
        )
        t_idx += 1
    turns.append(
        TurnRecord(
            turn_index=t_idx,
            producer="agent_generated",
            role="assistant",
            content_text=final_response,
            snapshot_seq=contract.anchor.snapshot_seq,
            at_sim_time=contract.anchor.as_of,
        )
    )
    return SessionStateSnapshot(
        session_id=session_id,
        anchor=contract.anchor,
        domain_pack="",
        current_seq=contract.anchor.snapshot_seq,
        prefix_sha256="0" * 64,
        turns=tuple(turns),
        committed_command_ids=(),
        committed_write_tools=(),
        written_entity_ids=(),
        final_response=final_response,
        final_wait_reason=None,
        had_infra_error=False,
        last_infra_error=None,
    )


def screen_task_with_mutation_calibration(
    contract: TaskContract,
    *,
    golden_state: SessionStateSnapshot,
    db_state: ObservedTerminalState,
    verifier: SQLTaskVerifier | None = None,
) -> tuple[bool, MutationCalibrationReport]:
    """Enforce TC-P0 / TC-21 STOP CONDITION: reject any task with toothless assertions."""
    report = run_verifier_mutation_calibration(
        None,
        contract,
        golden_state,
        verifier=verifier,
        db_state_override=db_state,
    )
    accepted = (
        report.baseline_passed
        and report.all_discriminate
        and report.total_assertions > 0
        and report.kill_rate == 1.0
    )
    return accepted, report
