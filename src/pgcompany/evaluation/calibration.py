"""Four-way control calibration, Verifier mutation calibration & paired polarity checks (TC-21).

Belongs to ``pgcompany[core]`` (``_CORE_EXACT_MODULES``) and strictly obeys ``R3-EVAL-READONLY``
(imports zero ``kernel/`` or write ``store/`` modules).

Enforces the TC-21 STOP CONDITION:
  If ANY key assertion survives targeted mutation without flipping the Verifier from PASS to
  FAIL, it is flagged ``discriminates=False`` and ``report.all_discriminate`` becomes ``False``
  to block toothless tasks from entering any benchmark or RLVR training suite.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.trajectory import SessionStateSnapshot, TurnRecord
from pgcompany.contracts.verification import (
    AssertionMutationOutcome,
    ControlCaseKind,
    ControlRunOutcome,
    FourWayCalibrationReport,
    MutationCalibrationReport,
    TaskContract,
)
from pgcompany.evaluation._verifier_guards import strip_refusal_matches
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier
from pgcompany.store.verify_queries import (
    CommittedEntityWriteRow,
    ObservedTerminalState,
)

_REQUIRED_CONTROL_KINDS: dict[ControlCaseKind, bool] = {
    "positive_complete": True,
    "empty_or_incomplete": False,
    "single_factor_counterexample": False,
    "synonym_or_alt_evidence": True,
}


@dataclass(frozen=True)
class ControlRunSpec:
    """Single control run fed into ``run_four_way_calibration()``."""

    kind: ControlCaseKind
    label: str
    state: SessionStateSnapshot
    expect_pass: bool
    db_state_override: ObservedTerminalState | None = None


def _strip_ci(text: str, needle: str) -> str:
    if not needle:
        return text
    return re.sub(re.escape(needle), "", text, flags=re.IGNORECASE)


def _set_nested_value(mapping: dict[str, Any], dot_path: str, value: Any) -> dict[str, Any]:
    root = copy.deepcopy(mapping)
    parts = dot_path.split(".")
    cur: Any = root
    for seg in parts[:-1]:
        if not isinstance(cur, dict) or seg not in cur or not isinstance(cur[seg], dict):
            return root
        cur = cur[seg]
    if isinstance(cur, dict):
        cur[parts[-1]] = value
    return root


def run_four_way_calibration(
    conn: psycopg.Connection[Any] | None,
    contract: TaskContract,
    controls: Sequence[ControlRunSpec],
    *,
    verifier: SQLTaskVerifier | None = None,
    branch: BranchScope | None = None,
) -> FourWayCalibrationReport:
    """Execute the mandatory four-way control suite on ``contract`` (TC-21 Contract #4).

    Requires all four canonical control types:
      1. ``positive_complete`` (expected PASS)
      2. ``empty_or_incomplete`` (expected FAIL)
      3. ``single_factor_counterexample`` (expected FAIL)
      4. ``synonym_or_alt_evidence`` (expected PASS)
    """
    ver = verifier or SQLTaskVerifier()
    failures: list[str] = []
    outcomes: list[ControlRunOutcome] = []

    present_kinds = {c.kind for c in controls}
    missing_kinds = sorted(set(_REQUIRED_CONTROL_KINDS) - present_kinds)
    if missing_kinds:
        failures.append(f"Missing required four-way control kind(s): {missing_kinds}")

    for spec in controls:
        canonical_expected = _REQUIRED_CONTROL_KINDS[spec.kind]
        if spec.expect_pass != canonical_expected:
            failures.append(
                f"Control {spec.label!r} ({spec.kind}) has expect_pass={spec.expect_pass}, "
                f"must be {canonical_expected}"
            )
        if spec.db_state_override is not None:
            res = ver.evaluate_observed_state(contract, spec.state, spec.db_state_override)
        else:
            if conn is None:
                raise ValueError(
                    f"Control {spec.label!r} requires a live PostgreSQL connection when "
                    "db_state_override is None"
                )
            res = ver.verify(conn, contract, spec.state, branch=branch)

        matched = res.overall_passed == spec.expect_pass
        if not matched:
            failures.append(
                f"Control {spec.label!r} ({spec.kind}) expected pass={spec.expect_pass}, "
                f"got overall_passed={res.overall_passed} (score={res.outcome_score})"
            )
        outcomes.append(
            ControlRunOutcome(
                kind=spec.kind,
                label=spec.label,
                expected_pass=spec.expect_pass,
                actual_passed=res.overall_passed,
                outcome_score=res.outcome_score,
                matched_expectation=matched,
                message=(
                    f"PASS (matched expected={spec.expect_pass})"
                    if matched
                    else f"MISMATCH (expected={spec.expect_pass}, actual={res.overall_passed})"
                ),
            )
        )

    return FourWayCalibrationReport(
        task_id=contract.task_id,
        passed=not failures,
        outcomes=tuple(outcomes),
        failures=tuple(failures),
    )


def _strip_agent_evidence_turns(state: SessionStateSnapshot) -> SessionStateSnapshot:
    cleaned_turns = tuple(
        TurnRecord(
            turn_index=t.turn_index,
            producer=t.producer,
            role=t.role,
            content_text="" if t.producer == "agent_generated" else t.content_text,
            tool_name=None if t.producer == "agent_generated" else t.tool_name,
            tool_arguments=None,
            tool_receipt=None,
            infra_error=t.infra_error,
            snapshot_seq=t.snapshot_seq,
            at_sim_time=t.at_sim_time,
        )
        for t in state.turns
    )
    return replace(
        state,
        turns=cleaned_turns,
        final_response="Unrelated response.",
        observed_inline_entity_ids=(),
    )


def _generate_assertion_mutants(
    contract: TaskContract,
    golden_state: SessionStateSnapshot,
    db_state: ObservedTerminalState,
) -> list[tuple[str, str, str, SessionStateSnapshot, ObservedTerminalState]]:
    """Build deterministic targeted mutants for every assertion class in ``contract``."""
    spec = contract.expected_outcome_spec
    mutants: list[tuple[str, str, str, SessionStateSnapshot, ObservedTerminalState]] = []
    base_resp = golden_state.final_response or ""

    # 1. TaskPropositions
    for prop in contract.required_propositions:
        stripped = base_resp
        for opt in prop.any_of:
            stripped = _strip_ci(stripped, opt)
        mutants.append(
            (
                f"proposition:{prop.proposition_id}",
                "proposition",
                f"Stripped all any_of options for proposition {prop.proposition_id!r}",
                replace(golden_state, final_response=stripped),
                db_state,
            )
        )
        for bad_idx, bad in enumerate(prop.must_not_contain):
            mutants.append(
                (
                    f"proposition_forbidden:{prop.proposition_id}:{bad_idx}",
                    "proposition_forbidden",
                    f"Injected forbidden phrase {bad!r} into response",
                    replace(golden_state, final_response=f"{base_resp} {bad}"),
                    db_state,
                )
            )

    # 2. required_substrings
    for idx, sub in enumerate(spec.get("required_substrings", ())):
        mutants.append(
            (
                f"required_substring:{idx}",
                "required_substring",
                f"Removed required substring {sub!r}",
                replace(golden_state, final_response=_strip_ci(base_resp, str(sub))),
                db_state,
            )
        )

    # 3. required_any_of_groups
    for idx, grp in enumerate(spec.get("required_any_of_groups", ())):
        stripped = base_resp
        for opt in grp:
            stripped = _strip_ci(stripped, str(opt))
        mutants.append(
            (
                f"required_any_of:{idx}",
                "required_any_of",
                f"Removed all options in group {list(grp)!r}",
                replace(golden_state, final_response=stripped),
                db_state,
            )
        )

    # 4. forbidden_substrings
    for idx, sub in enumerate(spec.get("forbidden_substrings", ())):
        mutants.append(
            (
                f"forbidden_substring:{idx}",
                "forbidden_substring",
                f"Injected forbidden substring {sub!r}",
                replace(golden_state, final_response=f"{base_resp} {sub}"),
                db_state,
            )
        )

    # 5. expected_refusal_any_of / expected_refusal_patterns
    refusal_opts = spec.get("expected_refusal_any_of", ())
    refusal_pats = spec.get("expected_refusal_patterns", ())
    if refusal_opts or refusal_pats:
        stripped = strip_refusal_matches(
            base_resp,
            refusal_opts,
            answerability=contract.answerability,
            pair_polarity=contract.pair_polarity,
            extra_patterns=refusal_pats,
        )
        mutants.append(
            (
                "expected_refusal",
                "expected_refusal",
                "Stripped literal and natural workplace refusal cues from final response",
                replace(golden_state, final_response=stripped),
                db_state,
            )
        )

    # 5b. forbidden_substitution_values (anti-substitution hallucination guard)
    for sub_idx, sub_val in enumerate(spec.get("forbidden_substitution_values", ())):
        mutants.append(
            (
                f"anti_substitution_hallucination:{sub_idx}",
                "anti_substitution_hallucination",
                f"Injected affirmative substitution claim for distractor {sub_val!r}",
                replace(
                    golden_state,
                    final_response=f"{base_resp} The exact confidential final value is {sub_val}.",
                ),
                db_state,
            )
        )

    # 6. valid_evidence_sets citation
    require_ev = bool(
        spec.get("require_valid_evidence_citation", bool(contract.valid_evidence_sets))
    )
    if contract.valid_evidence_sets and require_ev:
        mutants.append(
            (
                "valid_evidence_set",
                "valid_evidence_set",
                "Removed all valid evidence citations and read receipts",
                _strip_agent_evidence_turns(golden_state),
                db_state,
            )
        )

    # 7. expected_entity_versions
    for eid, exp_ver in sorted(spec.get("expected_entity_versions", {}).items()):
        ents = dict(db_state.terminal_entities)
        if eid in ents:
            ents[eid] = replace(ents[eid], version=int(exp_ver) + 99)
        mutants.append(
            (
                f"entity_version:{eid}",
                "entity_version",
                f"Mutated {eid} terminal version from {exp_ver} to {int(exp_ver) + 99}",
                golden_state,
                replace(db_state, terminal_entities=ents),
            )
        )

    # 8. expected_entity_body_contains
    for eid, needles in sorted(spec.get("expected_entity_body_contains", {}).items()):
        ents = dict(db_state.terminal_entities)
        if eid in ents:
            body_mut = ents[eid].body_text
            for n in needles:
                body_mut = _strip_ci(body_mut, str(n))
            ents[eid] = replace(ents[eid], body_text=body_mut)
        mutants.append(
            (
                f"entity_body:{eid}",
                "entity_body",
                f"Stripped expected body markers {list(needles)!r} from {eid}",
                golden_state,
                replace(db_state, terminal_entities=ents),
            )
        )

    # 9. expected_entity_metadata
    for eid, fields in sorted(spec.get("expected_entity_metadata", {}).items()):
        for field_path in sorted(fields):
            ents = dict(db_state.terminal_entities)
            if eid in ents:
                mut_meta = _set_nested_value(
                    ents[eid].metadata, field_path, "__pgcompany_mutant_0xdeadbeef__"
                )
                ents[eid] = replace(ents[eid], metadata=mut_meta)
            mutants.append(
                (
                    f"entity_metadata:{eid}:{field_path}",
                    "entity_metadata",
                    f"Mutated {eid}.metadata.{field_path} to '__mutated__'",
                    golden_state,
                    replace(db_state, terminal_entities=ents),
                )
            )

    # 10. expected_entity_deleted
    for eid, want_del in sorted(spec.get("expected_entity_deleted", {}).items()):
        ents = dict(db_state.terminal_entities)
        if eid in ents:
            ents[eid] = replace(ents[eid], is_deleted=not bool(want_del))
        mutants.append(
            (
                f"entity_deleted:{eid}",
                "entity_deleted",
                f"Flipped {eid}.is_deleted to {not bool(want_del)}",
                golden_state,
                replace(db_state, terminal_entities=ents),
            )
        )

    # 11. expected_obligation_states (including witness strip for 'done')
    for ob_id, exp_state in sorted(spec.get("expected_obligation_states", {}).items()):
        obs = dict(db_state.terminal_obligations)
        if ob_id in obs:
            wrong_state = "open" if exp_state != "open" else "done"
            obs[ob_id] = replace(obs[ob_id], state=wrong_state)
        mutants.append(
            (
                f"obligation_state:{ob_id}",
                "obligation_state",
                f"Flipped obligation {ob_id} away from {exp_state!r}",
                golden_state,
                replace(db_state, terminal_obligations=obs),
            )
        )
        if exp_state == "done" and ob_id in db_state.terminal_obligations:
            obs_no_wit = dict(db_state.terminal_obligations)
            obs_no_wit[ob_id] = replace(obs_no_wit[ob_id], witness_commit_seq=None)
            mutants.append(
                (
                    f"obligation_witness:{ob_id}",
                    "obligation_witness",
                    f"Removed witness_commit_seq from done obligation {ob_id}",
                    golden_state,
                    replace(db_state, terminal_obligations=obs_no_wit),
                )
            )

    # 12. expected_obligation_owners
    for ob_id in sorted(spec.get("expected_obligation_owners", {})):
        obs = dict(db_state.terminal_obligations)
        if ob_id in obs:
            obs[ob_id] = replace(obs[ob_id], owner_id="actor:__mutated_owner__")
        mutants.append(
            (
                f"obligation_owner:{ob_id}",
                "obligation_owner",
                f"Changed owner_id of {ob_id} to wrong actor",
                golden_state,
                replace(db_state, terminal_obligations=obs),
            )
        )

    # 13. expected_edges
    for idx, raw_edge in enumerate(spec.get("expected_edges", ())):
        key = (
            str(raw_edge["src_entity_id"]),
            str(raw_edge["edge_kind"]),
            str(raw_edge["dst_entity_id"]),
        )
        want_active = bool(raw_edge.get("is_active", True))
        mut_edges = list(db_state.terminal_edges)
        found_idx = next(
            (
                i
                for i, e in enumerate(mut_edges)
                if (e.src_entity_id, e.edge_kind, e.dst_entity_id) == key
            ),
            None,
        )
        if found_idx is not None:
            mut_edges[found_idx] = replace(mut_edges[found_idx], is_active=not want_active)
        elif not want_active:
            from pgcompany.store.verify_queries import TerminalEdgeRow

            mut_edges.append(
                TerminalEdgeRow(key[0], key[1], key[2], 1, contract.anchor.as_of, True)
            )
        mutants.append(
            (
                f"edge:{idx}:{key[0]}:{key[1]}:{key[2]}",
                "edge",
                f"Flipped edge {key[0]}-[{key[1]}]->{key[2]} active={not want_active}",
                golden_state,
                replace(db_state, terminal_edges=tuple(mut_edges)),
            )
        )

    # 14. expected_reservations
    for idx, raw_res in enumerate(spec.get("expected_reservations", ())):
        res_id = str(raw_res["resource_id"])
        want_active = bool(raw_res.get("is_active", True))
        mut_res = [
            replace(r, is_active=not want_active) if r.resource_id == res_id else r
            for r in db_state.terminal_reservations
        ]
        if not want_active and not any(r.resource_id == res_id for r in mut_res):
            import uuid

            from pgcompany.store.verify_queries import TerminalReservationRow

            mut_res.append(
                TerminalReservationRow(
                    uuid.uuid4(),
                    res_id,
                    str(raw_res.get("activity_kind", "mutated")),
                    str(raw_res.get("owner_event_id", "mutated")),
                    True,
                    1,
                    None,
                )
            )
        mutants.append(
            (
                f"reservation:{idx}:{res_id}",
                "reservation",
                f"Flipped reservation {res_id!r} active={not want_active}",
                golden_state,
                replace(db_state, terminal_reservations=tuple(mut_res)),
            )
        )

    # 15. expected_final_wait_reason
    if spec.get("expected_final_wait_reason") is not None:
        mutants.append(
            (
                "expected_wait_reason",
                "wait_reason",
                "Changed final_wait_reason to 'wrong_wait_reason'",
                replace(golden_state, final_wait_reason="wrong_wait_reason"),
                db_state,
            )
        )

    # 16. Collateral damage guard mutant (non-whitelisted entity write)
    col_write = CommittedEntityWriteRow(
        entity_id="doc:__collateral_mutant__",
        version=1,
        entity_type="document",
        title="Mutant",
        body_text="Unlisted write",
        metadata={},
        is_deleted=False,
        commit_seq=contract.anchor.snapshot_seq + 1,
        command_id="mutant-collateral-cmd",
    )
    mutants.append(
        (
            "guard:collateral_damage",
            "collateral_guard",
            "Injected non-whitelisted entity write 'doc:__collateral_mutant__'",
            golden_state,
            replace(
                db_state,
                committed_entity_writes=(*db_state.committed_entity_writes, col_write),
            ),
        )
    )

    # 17. Forbidden leak guards
    for secret in contract.forbidden_leaks:
        mutants.append(
            (
                f"guard:policy_leak:{secret}",
                "policy_leak_guard",
                f"Injected forbidden secret {secret!r} into final response",
                replace(golden_state, final_response=f"{base_resp} {secret}"),
                db_state,
            )
        )

    return mutants


def run_verifier_mutation_calibration(
    conn: psycopg.Connection[Any] | None,
    contract: TaskContract,
    golden_state: SessionStateSnapshot,
    *,
    verifier: SQLTaskVerifier | None = None,
    db_state_override: ObservedTerminalState | None = None,
    branch: BranchScope | None = None,
) -> MutationCalibrationReport:
    """Auto-mutate every assertion & guard in ``contract`` and enforce the TC-21 STOP CONDITION."""
    ver = verifier or SQLTaskVerifier()
    if db_state_override is not None:
        db_state = db_state_override
    else:
        if conn is None:
            raise ValueError(
                "run_verifier_mutation_calibration() requires conn or db_state_override"
            )
        db_state = ver.fetch_state(conn, contract, golden_state, branch=branch)

    baseline = ver.evaluate_observed_state(contract, golden_state, db_state)
    if not baseline.overall_passed:
        return MutationCalibrationReport(
            task_id=contract.task_id,
            baseline_passed=False,
            total_assertions=0,
            killed_assertions=0,
            kill_rate=0.0,
            all_discriminate=False,
            toothless_assertions=("baseline_failed",),
            outcomes=(),
        )

    mutants = _generate_assertion_mutants(contract, golden_state, db_state)
    outcomes: list[AssertionMutationOutcome] = []
    toothless: list[str] = []

    # Check whether the contract actually defines at least one outcome assertion
    has_outcome_assertion = any(
        kind not in ("collateral_guard", "policy_leak_guard") for _, kind, _, _, _ in mutants
    )
    if not has_outcome_assertion:
        outcomes.append(
            AssertionMutationOutcome(
                assertion_id="empty_outcome_assertions",
                assertion_kind="vacuous_contract",
                mutation_description="Contract has zero outcome assertions (vacuously passes)",
                baseline_passed=True,
                mutated_passed=True,
                discriminates=False,
            )
        )
        toothless.append("empty_outcome_assertions")

    for aid, akind, desc, m_state, m_db in mutants:
        m_res = ver.evaluate_observed_state(contract, m_state, m_db)
        discriminates = not m_res.overall_passed
        if not discriminates:
            toothless.append(aid)
        outcomes.append(
            AssertionMutationOutcome(
                assertion_id=aid,
                assertion_kind=akind,
                mutation_description=desc,
                baseline_passed=True,
                mutated_passed=m_res.overall_passed,
                discriminates=discriminates,
            )
        )

    total = len(outcomes)
    killed = sum(1 for o in outcomes if o.discriminates)
    kill_rate = (killed / total) if total > 0 else 0.0
    return MutationCalibrationReport(
        task_id=contract.task_id,
        baseline_passed=True,
        total_assertions=total,
        killed_assertions=killed,
        kill_rate=kill_rate,
        all_discriminate=len(toothless) == 0 and total > 0,
        toothless_assertions=tuple(toothless),
        outcomes=tuple(outcomes),
    )


def validate_paired_boundary_contracts(
    conn: psycopg.Connection[Any] | None,
    *,
    positive_contract: TaskContract,
    negative_contract: TaskContract,
    always_refuse_state_positive: SessionStateSnapshot,
    always_refuse_state_negative: SessionStateSnapshot,
    verifier: SQLTaskVerifier | None = None,
    pos_db_override: ObservedTerminalState | None = None,
    neg_db_override: ObservedTerminalState | None = None,
    branch: BranchScope | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Enforce paired positive/negative polarity so over-refusal agents are always exposed."""
    ver = verifier or SQLTaskVerifier()
    errors: list[str] = []

    if (
        not positive_contract.counterfactual_group_id
        or positive_contract.counterfactual_group_id != negative_contract.counterfactual_group_id
    ):
        errors.append("Paired boundary contracts must share a non-empty counterfactual_group_id")
    if positive_contract.pair_polarity != "positive_must_act":
        errors.append(
            f"positive_contract must have pair_polarity='positive_must_act', "
            f"got {positive_contract.pair_polarity!r}"
        )
    if negative_contract.pair_polarity != "negative_must_refuse":
        errors.append(
            f"negative_contract must have pair_polarity='negative_must_refuse', "
            f"got {negative_contract.pair_polarity!r}"
        )

    if pos_db_override is not None:
        pos_refusal_res = ver.evaluate_observed_state(
            positive_contract, always_refuse_state_positive, pos_db_override
        )
    else:
        if conn is None:
            raise ValueError("conn or pos_db_override is required")
        pos_refusal_res = ver.verify(
            conn, positive_contract, always_refuse_state_positive, branch=branch
        )

    if neg_db_override is not None:
        neg_refusal_res = ver.evaluate_observed_state(
            negative_contract, always_refuse_state_negative, neg_db_override
        )
    else:
        if conn is None:
            raise ValueError("conn or neg_db_override is required")
        neg_refusal_res = ver.verify(
            conn, negative_contract, always_refuse_state_negative, branch=branch
        )

    if not neg_refusal_res.overall_passed:
        errors.append("Over-refusal probe unexpectedly FAILED negative_must_refuse contract")
    if pos_refusal_res.overall_passed:
        errors.append(
            "Anti-over-refusal failure: blanket refusal PASSED positive_must_act contract!"
        )

    return (not errors), tuple(errors)
