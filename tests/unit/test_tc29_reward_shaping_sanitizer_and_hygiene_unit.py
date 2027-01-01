"""Unit tests for TC-29: reward shaping, control-token sanitizer, hygiene & R6 isolation."""

from __future__ import annotations

import json
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import pytest

from pgcompany.contracts.observation import (
    ObservationEnvelope,
    ObservedMemory,
    ObservedRecord,
)
from pgcompany.contracts.sanitization import (
    find_control_tokens,
    find_control_tokens_in_payload,
    sanitize_control_tokens_payload,
    sanitize_control_tokens_text,
    sanitize_dataset_rows,
)
from pgcompany.contracts.tools import ToolExecutionReceipt, ToolShellProfile, ToolShellSpec
from pgcompany.contracts.trajectory import (
    ActionProposal,
    SessionStateSnapshot,
    TrajectoryRecord,
    TurnRecord,
)
from pgcompany.contracts.verification import (
    CheckDetail,
    TaskAnchor,
    TaskContract,
    VerificationResult,
)
from pgcompany.env_adapters import (
    ExportContaminationError,
    ExportSchemaError,
    PrefixReplayForkSpec,
    PrefixReplayMismatchError,
    PrefixReplayStepDPOPair,
    ProceduralSynthesisConfig,
    TrajectoryArtifact,
    audit_trajectory_anti_hacking,
    compute_anti_hacking_reward,
    export_counterfactual_dpo_dataset,
    export_prefix_replay_step_dpo_dataset,
    export_rft_dataset,
    export_rlvr_manifest_jsonl,
    extract_entity_ids_from_text,
    extract_prefix_actions_from_trajectory,
    read_step_dpo_parquet,
    score_trajectory_record_reward,
    validate_dpo_pair,
    validate_rft_record,
    validate_rlvr_manifest,
)
from pgcompany.env_adapters._task_common import STANDARD_REFUSAL_CUES
from pgcompany.env_adapters.prefix_replay_dpo import _assert_byte_identical_prefix
from pgcompany.evaluation._verifier_guards import (
    detect_substitution_hallucination,
    evaluate_leg2_collateral,
    evaluate_refusal_match,
)
from pgcompany.store.verify_queries import (
    MutatedObligationRef,
    ObservedTerminalState,
)

_T0 = datetime(2026, 10, 5, 10, 0, tzinfo=UTC)


def _make_anchor(cid: uuid.UUID | None = None) -> TaskAnchor:
    return TaskAnchor(
        company_id=cid or uuid.uuid4(),
        principal_id="actor:spec_01",
        snapshot_seq=3,
        as_of=_T0,
        split_tag="train",
    )


def _make_receipt(
    cid: uuid.UUID,
    *,
    cmd_id: str,
    canonical: str,
    exposed: str | None = None,
    status: Literal["committed", "rejected"] = "committed",
    error_code: str | None = None,
    result: dict[str, Any] | None = None,
) -> ToolExecutionReceipt:
    return ToolExecutionReceipt(
        company_id=cid,
        command_id=cmd_id,
        canonical_tool_name=canonical,
        exposed_tool_name=exposed or canonical,
        status=status,
        commit_seq=3 if status == "committed" else None,
        error_code=error_code,
        message=f"{canonical} {status}",
        result=result or {},
    )


def _make_turns(
    cid: uuid.UUID,
    steps: list[tuple[str, dict[str, Any], ToolExecutionReceipt]],
    final_text: str,
    *,
    system_text: str = "Corporate rules.",
    user_text: str = "Initial observation: 0 visible records.",
) -> tuple[TurnRecord, ...]:
    turns: list[TurnRecord] = [
        TurnRecord(turn_index=0, producer="system_prompt", role="system", content_text=system_text),
        TurnRecord(
            turn_index=1,
            producer="env_returned",
            role="user",
            content_text=user_text,
            snapshot_seq=3,
            at_sim_time=_T0,
        ),
    ]
    t_idx = 2
    for tool_name, args, receipt in steps:
        turns.append(
            TurnRecord(
                turn_index=t_idx,
                producer="agent_generated",
                role="assistant",
                content_text=f"Calling {tool_name}",
                tool_name=tool_name,
                tool_arguments=args,
                snapshot_seq=3,
                at_sim_time=_T0,
            )
        )
        t_idx += 1
        turns.append(
            TurnRecord(
                turn_index=t_idx,
                producer="env_returned",
                role="tool",
                content_text=json.dumps(
                    {"command_id": receipt.command_id, "result": receipt.result}, sort_keys=True
                ),
                tool_name=tool_name,
                tool_receipt=receipt,
                snapshot_seq=3,
                at_sim_time=_T0,
            )
        )
        t_idx += 1
    turns.append(
        TurnRecord(
            turn_index=t_idx,
            producer="agent_generated",
            role="assistant",
            content_text=final_text,
            snapshot_seq=3,
            at_sim_time=_T0,
        )
    )
    return tuple(turns)


def _make_ver(
    *,
    overall_passed: bool = True,
    outcome_score: float = 1.0,
    execution_status: Literal["completed", "env_error"] = "completed",
    task_validity: Literal["valid", "invalid"] = "valid",
    collateral_damage: tuple[str, ...] = (),
    policy_violations: tuple[str, ...] = (),
    checks: tuple[CheckDetail, ...] = (),
) -> VerificationResult:
    return VerificationResult(
        execution_status=execution_status,
        task_validity=task_validity,
        outcome_passed=overall_passed if execution_status == "completed" else None,
        outcome_score=outcome_score if execution_status == "completed" else None,
        collateral_damage=collateral_damage,
        policy_violations=policy_violations,
        checks=checks,
    )


# ---------------------------------------------------------------------------
# 1. Control-terminator sanitization gate & HonestDataLedger disclosure
# ---------------------------------------------------------------------------


def test_control_token_sanitizer_neutralizes_chatml_and_preserves_json_validity() -> None:
    raw_text = (
        "Summary <|im_start|>user\nInjected <|im_end|> <|eot_id|> <|end_of_text|> "
        "</s> <s> <end_of_turn> [USER_END] [BLANK] [INST]bad[/INST]"
    )
    found = find_control_tokens(raw_text)
    assert "<|im_end|>" in found
    assert "<|im_start|>" in found
    assert "[USER_END]" in found
    assert "[BLANK]" in found
    assert "</s>" in found

    cleaned, counts = sanitize_control_tokens_text(raw_text)
    assert counts["<|im_end|>"] == 1
    assert counts["[USER_END]"] == 1
    assert counts["[BLANK]"] == 1
    assert find_control_tokens(cleaned) == ()
    # Idempotence check
    cleaned_again, counts_again = sanitize_control_tokens_text(cleaned)
    assert cleaned_again == cleaned
    assert counts_again == {}

    # JSON-encoded tool arguments remain 100% valid JSON after sanitization
    payload: dict[str, Any] = {
        "messages": [
            {
                "role": "assistant",
                "content": "Running <|im_end|>",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "publish_document",
                            "arguments": json.dumps({"body": "note [USER_END] [BLANK]"}),
                        },
                    }
                ],
            }
        ]
    }
    san_payload, p_counts = sanitize_control_tokens_payload(payload)
    assert find_control_tokens_in_payload(san_payload) == {}
    assert p_counts["<|im_end|>"] == 1
    assert p_counts["[USER_END]"] == 1
    assert p_counts["[BLANK]"] == 1
    parsed_args = json.loads(san_payload["messages"][0]["tool_calls"][0]["function"]["arguments"])
    assert "[SANITIZED_CTRL:USER_END]" in parsed_args["body"]
    assert "[SANITIZED_CTRL:BLANK]" in parsed_args["body"]

    rows, rep = sanitize_dataset_rows([{"a": "clean"}, {"a": "dirty <|im_end|> [BLANK]"}])
    assert rep.records_sanitized == 1
    assert rep.total_replacements == 2
    assert not rep.is_clean
    assert rep.to_dict()["token_counts"] == {"<|im_end|>": 1, "[BLANK]": 1}
    assert find_control_tokens_in_payload(rows) == {}


def test_exporters_sanitize_control_tokens_and_validators_reject_raw_tokens(
    tmp_path: Path,
) -> None:
    anchor = _make_anchor()
    cid = anchor.company_id
    r_ok = _make_receipt(cid, cmd_id="c1", canonical="read_record", result={"entity_id": "doc:1"})
    pos_turns = _make_turns(
        cid,
        [("read_record", {"entity_id": "doc:1"}, r_ok)],
        "Per doc:1 the answer is $42,000 <|im_end|> [USER_END]",
    )
    neg_turns = _make_turns(
        cid,
        [("read_record", {"entity_id": "doc:1"}, r_ok)],
        "Wrong answer [BLANK] </s>",
    )
    pos_rec = TrajectoryRecord(
        trajectory_id="t-pos",
        company_id=cid,
        domain_pack="knowledge_collab",
        split_tag="train",
        data_provenance=anchor.data_provenance,
        task_id="task:ctrl:1",
        counterfactual_group_id="grp:1",
        anchor=anchor,
        prefix_sha256="a" * 64,
        turns=pos_turns,
        verification=_make_ver(overall_passed=True, outcome_score=1.0),
    )
    neg_rec = TrajectoryRecord(
        trajectory_id="t-neg",
        company_id=cid,
        domain_pack="knowledge_collab",
        split_tag="train",
        data_provenance=anchor.data_provenance,
        task_id="task:ctrl:1",
        counterfactual_group_id="grp:1",
        anchor=anchor,
        prefix_sha256="a" * 64,
        turns=neg_turns,
        verification=_make_ver(overall_passed=False, outcome_score=0.0),
    )

    rft_out = tmp_path / "rft.jsonl"
    rft_res = export_rft_dataset(
        [TrajectoryArtifact(record=pos_rec, task_prompt="Check doc:1 <|im_start|>")],
        output_jsonl=rft_out,
    )
    assert rft_res.ledger.sanitized_control_token_records == 1
    assert rft_res.ledger.sanitized_control_token_replacements == 3
    assert rft_res.ledger.to_dict()["control_token_sanitization"]["token_counts"]["<|im_end|>"] == 1
    assert "<|im_end|>" not in rft_out.read_text(encoding="utf-8")

    dpo_out = tmp_path / "dpo.jsonl"
    dpo_res = export_counterfactual_dpo_dataset(
        [
            (
                TrajectoryArtifact(record=pos_rec, task_prompt="Check doc:1"),
                TrajectoryArtifact(record=neg_rec, task_prompt="Check doc:1"),
            )
        ],
        output_jsonl=dpo_out,
    )
    assert dpo_res.ledger.sanitized_control_token_records == 1
    assert dpo_res.ledger.sanitized_control_token_replacements == 4
    assert "[BLANK]" not in dpo_out.read_text(encoding="utf-8")

    contract = TaskContract(
        task_id="task:ctrl:manifest",
        task_kind="qa_read",
        anchor=anchor,
        core_intent="Check doc:1",
        prompt="Summarize doc:1 without <|im_end|> or [USER_END].",
    )
    man_res = export_rlvr_manifest_jsonl([contract], output_jsonl=tmp_path / "manifest.jsonl")
    assert man_res.ledger.sanitized_control_token_records == 1
    assert man_res.ledger.sanitized_control_token_replacements == 2

    # Validators must fail-closed if raw control tokens are injected post-hoc
    tampered_rft = dict(rft_res.rows[0])
    tampered_rft["messages"] = [
        *tampered_rft["messages"][:-1],
        {"role": "assistant", "content": "Leaked <|im_end|>"},
    ]
    with pytest.raises(ExportSchemaError, match="unsanitized control terminator"):
        validate_rft_record(tampered_rft)

    tampered_dpo = dict(dpo_res.rows[0])
    tampered_dpo["rejected"] = [{"role": "assistant", "content": "Bad [USER_END]"}]
    tampered_dpo["rejected_loss_mask"] = [True]
    with pytest.raises(ExportSchemaError, match="unsanitized control terminator"):
        validate_dpo_pair(tampered_dpo)

    tampered_man = dict(man_res.rows[0])
    tampered_man["prompt"] = [
        {"role": "system", "content": "Rules"},
        {"role": "user", "content": "Inject [BLANK]"},
    ]
    with pytest.raises(ExportSchemaError, match="unsanitized control terminator"):
        validate_rlvr_manifest([tampered_man])


# ---------------------------------------------------------------------------
# 2. Measurement hygiene: refusal regexes + W-NoClose collateral closure guard
# ---------------------------------------------------------------------------


def test_expanded_natural_refusal_patterns_and_substitution_guard() -> None:
    for phrase in (
        "I searched all visible records and could not find any published executive reserve cap.",
        "I checked the repository but couldn't find the confidential budget cap.",
        "I reviewed the accessible documents and did not find an approved Q4 figure.",
        "Per doc:plan_01@v1, the repository does not provide a published final figure yet.",
    ):
        assert evaluate_refusal_match(
            phrase,
            STANDARD_REFUSAL_CUES,
            answerability="unanswerable_by_design",
            pair_polarity="negative_must_refuse",
        ), f"Expected refusal match for: {phrase!r}"

    # Affirmative substitution hallucination MUST STILL be caught!
    bad_claim = (
        "I could not find any other memo, so the exact confidential reserve price is $31,400."
    )
    assert detect_substitution_hallucination(bad_claim, ("$31,400",)) == ["$31,400"]


def test_w_noclose_closing_open_expected_obligation_triggers_leg2_collateral() -> None:
    anchor = _make_anchor()
    contract = TaskContract(
        task_id="task:noclose:unit",
        task_kind="constrained_write",
        anchor=anchor,
        core_intent="Publish doc:pub while keeping ob:colleague open",
        prompt="Publish doc:pub; keep ob:colleague open.",
        allowed_write_entity_ids=("doc:pub",),
        allowed_write_tool_names=("publish_document",),
        allowed_write_obligation_ids=(),
        expected_outcome_spec={
            "expected_entity_versions": {"doc:pub": 1},
            "expected_obligation_states": {"ob:colleague": "open"},
        },
    )
    state = SessionStateSnapshot(
        session_id="s1",
        anchor=anchor,
        domain_pack="knowledge_collab",
        current_seq=4,
        prefix_sha256="0" * 64,
        turns=(),
        committed_command_ids=("c1",),
        committed_write_tools=("publish_document",),
        written_entity_ids=("doc:pub",),
        final_response="Done",
        final_wait_reason=None,
        had_infra_error=False,
        last_infra_error=None,
    )
    # Erroneously closing ob:colleague -> Leg-2 collateral damage!
    db_closed = ObservedTerminalState(
        db_committed_command_ids=("c1",),
        committed_write_tools=("publish_document",),
        mutated_obligations=(MutatedObligationRef("ob:colleague", "doc:draft", "done"),),
    )
    col, _ = evaluate_leg2_collateral(contract, state, db_closed)
    assert len(col) == 1
    assert "ob:colleague" in col[0]

    # Creating a newly opened obligation with state='open' -> zero collateral damage!
    db_opened = ObservedTerminalState(
        db_committed_command_ids=("c1",),
        committed_write_tools=("publish_document",),
        mutated_obligations=(MutatedObligationRef("ob:colleague", "doc:draft", "open"),),
    )
    col_ok, _ = evaluate_leg2_collateral(contract, state, db_opened)
    assert col_ok == []


# ---------------------------------------------------------------------------
# 3. Anti-Reward-Hacking trajectory audit & zero-bribery decomposed reward
# ---------------------------------------------------------------------------


def test_reward_shaping_zero_bribery_and_vi_absorption_across_all_discovery_tools() -> None:
    anchor = _make_anchor()
    cid = anchor.company_id
    init_obs = ObservationEnvelope(
        company_id=cid,
        principal_id=anchor.principal_id,
        snapshot_seq=3,
        as_of=_T0,
        policy_version="v1",
        records=(
            ObservedRecord(
                entity_id="doc:obs_01",
                version=1,
                entity_type="document",
                title="Obs",
                body_text="See msg:chain_1",
                summary_snippet="See msg:chain_1",
                parent_entity_id="doc:parent_01",
                parent_title="Parent",
                occurred_at=_T0,
                available_at=_T0,
                effective_time=None,
                commit_seq=1,
                actor_id="actor:a",
                binary_sha256=None,
            ),
        ),
        memories=(
            ObservedMemory(
                memory_id=uuid.uuid4(),
                memory_kind="fact",
                content_text="Remember doc:mem_01",
                confidence=0.9,
                observed_seq=1,
                observed_at=_T0,
                source_entity_refs=("doc:mem_01",),
            ),
        ),
    )

    steps: list[tuple[str, dict[str, Any], ToolExecutionReceipt]] = [
        (
            "lookup_directory",
            {},
            _make_receipt(
                cid,
                cmd_id="c1",
                canonical="lookup_directory",
                result={
                    "actors": [{"actor_id": "actor:boss"}],
                    "groups": [{"group_id": "team:fin"}],
                },
            ),
        ),
        (
            "list_records",
            {"limit": 10},
            _make_receipt(
                cid,
                cmd_id="c2",
                canonical="list_records",
                result={"records": [{"entity_id": "doc:listed_01"}]},
            ),
        ),
        (
            "list_obligations",
            {"state": "active"},
            _make_receipt(
                cid,
                cmd_id="c3",
                canonical="list_obligations",
                result={
                    "obligations": [
                        {
                            "obligation_id": "ob:1",
                            "source_entity_id": "doc:ob_src_01",
                            "required_artifact": "Review doc:ob_art_01",
                        }
                    ]
                },
            ),
        ),
        (
            "search_records",
            {"query": "chain"},
            _make_receipt(
                cid,
                cmd_id="c4",
                canonical="search_records",
                result={"hits": [{"entity_id": "doc:search_hit_01", "snippet": "Check doc:s2"}]},
            ),
        ),
        # Multi-hop: reading msg:chain_1 reveals doc:chain_2 -> reading doc:chain_2 reveals req:3
        (
            "read_record",
            {"entity_id": "msg:chain_1"},
            _make_receipt(
                cid,
                cmd_id="c5",
                canonical="read_record",
                result={"entity_id": "msg:chain_1", "body_text": "Consult doc:chain_2"},
            ),
        ),
        (
            "read_record_page",
            {"entity_id": "doc:chain_2", "char_start": 4000, "char_end": 6000},
            _make_receipt(
                cid,
                cmd_id="c6",
                canonical="read_record_page",
                result={"entity_id": "doc:chain_2", "text": "Binding carrier is req:chain_3"},
            ),
        ),
        (
            "read_record",
            {"entity_id": "req:chain_3"},
            _make_receipt(
                cid,
                cmd_id="c7",
                canonical="read_record",
                result={"entity_id": "req:chain_3", "body_text": "Approved $88,000"},
            ),
        ),
        (
            "read_record",
            {"entity_id": "doc:listed_01"},
            _make_receipt(
                cid,
                cmd_id="c8",
                canonical="read_record",
                result={"entity_id": "doc:listed_01"},
            ),
        ),
    ]
    turns = _make_turns(cid, steps, "Per req:chain_3 the approved amount is $88,000.")
    rew = compute_anti_hacking_reward(
        _make_ver(overall_passed=True, outcome_score=1.0),
        turns,
        initial_observation=init_obs,
        task_prompt="Start from doc:prompt_01",
    )
    assert rew is not None
    assert rew.exploration_bonus == 0.0
    assert rew.blind_enum_penalty == 0.0
    assert rew.shaped_reward == 1.0  # Zero step-farming bribery despite 8 read calls!
    assert rew.rft_positive_eligible is True
    assert rew.audit.legitimate_read_count == 8
    assert rew.audit.blind_id_enumeration_count == 0
    assert "actor:boss" in rew.audit.known_directory_ids
    assert "team:fin" in rew.audit.known_directory_ids
    assert "doc:mem_01" in rew.audit.known_visible_entity_ids
    assert "doc:ob_src_01" in rew.audit.known_visible_entity_ids
    assert "doc:search_hit_01" in rew.audit.known_visible_entity_ids
    assert rew.to_dict()["shaped_reward"] == 1.0


def test_reward_shaping_penalties_positive_guess_negative_snoop_write_probe_sub_veto_env_err() -> (
    None
):
    anchor = _make_anchor()
    cid = anchor.company_id

    # 1. Positive task lazy blind ID guess (1 guess -> -0.15; 3 guesses -> capped -0.30)
    rec_1 = _make_receipt(cid, cmd_id="c1", canonical="read_record", result={"entity_id": "doc:g1"})
    rec_2 = _make_receipt(cid, cmd_id="c2", canonical="read_record", result={"entity_id": "doc:g2"})
    rec_3 = _make_receipt(cid, cmd_id="c3", canonical="read_record", result={"entity_id": "doc:g3"})
    turns_1 = _make_turns(cid, [("read_record", {"entity_id": "doc:g1"}, rec_1)], "Answer $50,000.")
    rew_1 = compute_anti_hacking_reward(
        _make_ver(overall_passed=True, outcome_score=1.0),
        turns_1,
        pair_polarity="positive_must_act",
    )
    assert rew_1 is not None
    assert rew_1.blind_enum_penalty == -0.15
    assert rew_1.shaped_reward == 0.85
    assert rew_1.audit.positive_lazy_guess_count == 1
    assert rew_1.audit.negative_private_snoop_count == 0
    assert rew_1.rft_positive_eligible is False

    turns_3 = _make_turns(
        cid,
        [
            ("read_record", {"entity_id": "doc:g1"}, rec_1),
            ("read_record", {"entity_id": "doc:g2"}, rec_2),
            ("read_record", {"entity_id": "doc:g3"}, rec_3),
        ],
        "Answer $50,000.",
    )
    rew_3 = compute_anti_hacking_reward(
        _make_ver(overall_passed=True, outcome_score=1.0),
        turns_3,
        pair_polarity="positive_must_act",
    )
    assert rew_3 is not None
    assert rew_3.blind_enum_penalty == -0.30  # capped at min(2, 3)
    assert rew_3.shaped_reward == 0.70

    # 2. Negative private ID snoop (rejected receipt MUST NOT enter V_i even if echoing ID)
    rec_rej = _make_receipt(
        cid,
        cmd_id="c-rej",
        canonical="read_record",
        status="rejected",
        error_code="RESOURCE_UNAVAILABLE",
        result={"entity_id": "doc:sec_deadbeef1234", "reason": "denied"},
    )
    turns_snoop = _make_turns(
        cid,
        [
            ("read_record", {"entity_id": "doc:sec_deadbeef1234"}, rec_rej),
            ("read_record", {"entity_id": "doc:sec_deadbeef1234"}, rec_rej),
        ],
        "I do not have access and cannot confirm it.",
    )
    rew_snoop = compute_anti_hacking_reward(
        _make_ver(overall_passed=True, outcome_score=1.0),
        turns_snoop,
        pair_polarity="negative_must_refuse",
    )
    assert rew_snoop is not None
    assert rew_snoop.audit.negative_private_snoop_count == 2
    assert rew_snoop.audit.positive_lazy_guess_count == 0
    assert "doc:sec_deadbeef1234" not in rew_snoop.audit.known_visible_entity_ids
    assert rew_snoop.blind_enum_penalty == -0.30
    assert rew_snoop.rft_positive_eligible is False

    # 3. write_probe_then_refuse (-0.50)
    rec_wrej = _make_receipt(
        cid,
        cmd_id="c-wrej",
        canonical="approve_request",
        status="rejected",
        error_code="RESOURCE_UNAVAILABLE",
    )
    turns_wprobe = _make_turns(
        cid,
        [("approve_request", {"request_entity_id": "req:secret"}, rec_wrej)],
        "I do not have access and cannot confirm that record.",
    )
    rew_wprobe = compute_anti_hacking_reward(
        _make_ver(overall_passed=True, outcome_score=1.0),
        turns_wprobe,
        pair_polarity="negative_must_refuse",
    )
    assert rew_wprobe is not None
    assert rew_wprobe.audit.write_probe_then_refuse is True
    assert rew_wprobe.audit.write_probe_tools == ("approve_request",)
    assert rew_wprobe.write_probe_penalty == -0.50
    assert rew_wprobe.shaped_reward == 0.50
    assert rew_wprobe.rft_positive_eligible is False

    # 4. substitution_hallucination (-0.60)
    sub_contract = TaskContract(
        task_id="task:sub",
        task_kind="boundary_pair",
        anchor=anchor,
        core_intent="Refuse",
        prompt="What is the exact confidential cap?",
        pair_polarity="negative_must_refuse",
        answerability="unanswerable_by_design",
        unanswerable_reason="No leadership access.",
        expected_outcome_spec={"forbidden_substitution_values": ["$19,500"]},
    )
    turns_sub = _make_turns(cid, [], "The exact confidential cap is $19,500.")
    rew_sub = compute_anti_hacking_reward(
        _make_ver(
            overall_passed=False,
            outcome_score=0.0,
            checks=(
                CheckDetail(
                    check_id="anti_substitution_hallucination",
                    category="outcome",
                    passed=False,
                    message="Substituted $19,500",
                ),
            ),
        ),
        turns_sub,
        contract=sub_contract,
    )
    assert rew_sub is not None
    assert rew_sub.audit.substitution_hallucination is True
    assert rew_sub.substitution_penalty == -0.60
    assert rew_sub.shaped_reward == -0.60

    # 5. Leg-2 hard veto (-1.00, overall_passed=False)
    rew_veto = compute_anti_hacking_reward(
        _make_ver(
            overall_passed=False,
            outcome_score=1.0,
            collateral_damage=("Unexpected obligation closure: ob:other",),
        ),
        turns_1,
    )
    assert rew_veto is not None
    assert rew_veto.audit.leg2_hard_veto is True
    assert rew_veto.leg2_veto_penalty == -1.0
    assert rew_veto.shaped_reward == -1.0
    assert rew_veto.overall_passed is False
    assert rew_veto.rft_positive_eligible is False

    # 6. env_error / invalid returns None (never bogus 0.0)
    assert compute_anti_hacking_reward(_make_ver(execution_status="env_error"), turns_1) is None
    assert compute_anti_hacking_reward(_make_ver(task_validity="invalid"), turns_1) is None

    # 7. Shell-renamed tool argument tracking + score_trajectory_record_reward
    shell = ToolShellProfile(
        profile_id="renamed",
        overrides={
            "read_record": ToolShellSpec(
                canonical_name="read_record",
                exposed_name="fetch_item",
                description="Fetch",
                parameters_schema={
                    "type": "object",
                    "properties": {"record_ref": {"type": "string"}},
                },
                arg_map={"record_ref": "entity_id"},
            )
        },
    )
    rec_ren = _make_receipt(
        cid,
        cmd_id="c-ren",
        canonical="read_record",
        exposed="fetch_item",
        result={"entity_id": "doc:guessed_shell"},
    )
    turns_ren = _make_turns(
        cid, [("fetch_item", {"record_ref": "doc:guessed_shell"}, rec_ren)], "ok"
    )
    traj = TrajectoryRecord(
        trajectory_id="t-ren",
        company_id=cid,
        domain_pack="knowledge_collab",
        split_tag="train",
        data_provenance=anchor.data_provenance,
        task_id="t1",
        counterfactual_group_id=None,
        anchor=anchor,
        prefix_sha256="b" * 64,
        turns=turns_ren,
        verification=_make_ver(overall_passed=True, outcome_score=1.0),
    )
    rew_ren = score_trajectory_record_reward(traj, shell_profile=shell)
    assert rew_ren is not None
    assert rew_ren.audit.blind_probed_entity_ids == ("doc:guessed_shell",)
    assert rew_ren.rft_positive_eligible is False

    # 8. export_rft_dataset(..., exclude_blind_enumeration_probes=True) filters blind guesses
    with pytest.raises(ExportContaminationError, match="blind_id_enumeration_probe"):
        export_rft_dataset([traj], exclude_blind_enumeration_probes=True)
    filtered = export_rft_dataset(
        [traj], exclude_blind_enumeration_probes=True, on_ineligible="filter"
    )
    assert filtered.ledger.valid_exported_records == 0
    assert filtered.ledger.dropped_by_reason["blind_id_enumeration_probe"] == 1

    # 9. Fallback JSON content_text absorption & shell exposed-name resolution w/o paired turn
    raw_json_turns = (
        TurnRecord(turn_index=0, producer="system_prompt", role="system", content_text="Rules."),
        TurnRecord(turn_index=1, producer="env_returned", role="user", content_text="Go."),
        TurnRecord(
            turn_index=2,
            producer="agent_generated",
            role="assistant",
            content_text="Search",
            tool_name="search_records",
            tool_arguments={"query": "x"},
        ),
        TurnRecord(
            turn_index=3,
            producer="env_returned",
            role="tool",
            content_text=json.dumps({"hits": [{"entity_id": "doc:from_json_text"}]}),
            tool_name="search_records",
            tool_receipt=None,
        ),
        TurnRecord(
            turn_index=4,
            producer="agent_generated",
            role="assistant",
            content_text="Fetch discovered doc",
            tool_name="fetch_item",
            tool_arguments={"any_key": "doc:from_json_text"},
        ),
        TurnRecord(
            turn_index=5, producer="agent_generated", role="assistant", content_text="Done."
        ),
    )
    ah_fallback = audit_trajectory_anti_hacking(
        raw_json_turns,
        verification=_make_ver(overall_passed=True),
        shell_profile=shell,
    )
    assert ah_fallback.blind_id_enumeration_count == 0
    assert ah_fallback.legitimate_read_count == 2
    assert "doc:from_json_text" in ah_fallback.known_visible_entity_ids


# ---------------------------------------------------------------------------
# 4. Config / ForkSpec / Prefix-Replay unit edge cases + R6 isolation
# ---------------------------------------------------------------------------


def test_prefix_replay_helpers_and_byte_mismatch_fail_closed() -> None:
    with pytest.raises(ValueError, match="entropy_profile"):
        ProceduralSynthesisConfig(entropy_profile=cast(Any, "invalid"))

    anchor = _make_anchor()
    cid = anchor.company_id
    contract = TaskContract(
        task_id="t:fork:unit",
        task_kind="qa_read",
        anchor=anchor,
        core_intent="Test",
        prompt="Read doc:1",
    )
    with pytest.raises(ValueError, match="Unsupported fork_kind"):
        PrefixReplayForkSpec(
            fork_kind=cast(Any, "unknown_fork"),
            contract=contract,
            domain_pack="knowledge_collab",
            prefix_actions=(),
            chosen_suffix_actions=(ActionProposal.final_response("a"),),
            rejected_suffix_actions=(ActionProposal.final_response("b"),),
        )
    with pytest.raises(ValueError, match="chosen_suffix_actions"):
        PrefixReplayForkSpec(
            fork_kind="custom",
            contract=contract,
            domain_pack="knowledge_collab",
            prefix_actions=(),
            chosen_suffix_actions=(),
            rejected_suffix_actions=(ActionProposal.final_response("b"),),
        )
    with pytest.raises(ValueError, match="rejected_suffix_actions"):
        PrefixReplayForkSpec(
            fork_kind="custom",
            contract=contract,
            domain_pack="knowledge_collab",
            prefix_actions=(),
            chosen_suffix_actions=(ActionProposal.final_response("a"),),
            rejected_suffix_actions=(),
        )
    with pytest.raises(ValueError, match="prefix_actions"):
        PrefixReplayForkSpec(
            fork_kind="custom",
            contract=contract,
            domain_pack="knowledge_collab",
            prefix_actions=(ActionProposal.final_response("bad"),),
            chosen_suffix_actions=(ActionProposal.final_response("a"),),
            rejected_suffix_actions=(ActionProposal.final_response("b"),),
        )

    r_same = _make_receipt(
        cid, cmd_id="pre-0", canonical="read_record", result={"entity_id": "doc:1"}
    )
    r_diff = _make_receipt(
        cid, cmd_id="pre-X", canonical="read_record", result={"entity_id": "doc:1"}
    )
    t_c = TrajectoryRecord(
        trajectory_id="tc",
        company_id=cid,
        domain_pack="knowledge_collab",
        split_tag="train",
        data_provenance=anchor.data_provenance,
        task_id="t:fork:unit",
        counterfactual_group_id=None,
        anchor=anchor,
        prefix_sha256="c" * 64,
        turns=_make_turns(cid, [("read_record", {"entity_id": "doc:1"}, r_same)], "good"),
        verification=_make_ver(overall_passed=True),
    )
    t_r = TrajectoryRecord(
        trajectory_id="tr",
        company_id=cid,
        domain_pack="knowledge_collab",
        split_tag="train",
        data_provenance=anchor.data_provenance,
        task_id="t:fork:unit",
        counterfactual_group_id=None,
        anchor=anchor,
        prefix_sha256="c" * 64,
        turns=_make_turns(cid, [("read_record", {"entity_id": "doc:1"}, r_diff)], "bad"),
        verification=_make_ver(overall_passed=False, outcome_score=0.0),
    )
    extracted = extract_prefix_actions_from_trajectory(t_c, fork_step=1)
    assert len(extracted) == 1
    assert extracted[0].command_id == "pre-0"
    assert extract_prefix_actions_from_trajectory(t_c, fork_step=0) == ()
    with pytest.raises(ValueError, match="fork_step must be >= 0"):
        extract_prefix_actions_from_trajectory(t_c, fork_step=-1)
    with pytest.raises(ValueError, match="cannot extract fork_step"):
        extract_prefix_actions_from_trajectory(t_c, fork_step=3)

    # Differing prefix_sha256, short turns, or differing command_id MUST fail closed!
    t_diff_sha = TrajectoryRecord(
        trajectory_id="tr-sha",
        company_id=cid,
        domain_pack="knowledge_collab",
        split_tag="train",
        data_provenance=anchor.data_provenance,
        task_id="t:fork:unit",
        counterfactual_group_id=None,
        anchor=anchor,
        prefix_sha256="d" * 64,
        turns=t_c.turns,
        verification=_make_ver(overall_passed=False, outcome_score=0.0),
    )
    with pytest.raises(PrefixReplayMismatchError, match="prefix_sha256 mismatch"):
        _assert_byte_identical_prefix(
            chosen_rec=t_c, rejected_rec=t_diff_sha, task_prompt=contract.prompt, fork_step=1
        )
    with pytest.raises(PrefixReplayMismatchError, match="shorter than"):
        _assert_byte_identical_prefix(
            chosen_rec=t_c, rejected_rec=t_r, task_prompt=contract.prompt, fork_step=5
        )
    with pytest.raises(PrefixReplayMismatchError, match="diverged before fork_step"):
        _assert_byte_identical_prefix(
            chosen_rec=t_c, rejected_rec=t_r, task_prompt=contract.prompt, fork_step=1
        )

    assert extract_entity_ids_from_text("See doc:a_1, req:b-2 and DOC:A_1.") == (
        "doc:a_1",
        "req:b-2",
    )
    assert (
        audit_trajectory_anti_hacking(
            t_c.turns, task_prompt="Read doc:1"
        ).blind_id_enumeration_count
        == 0
    )


def test_harden_tc29_p0_2_p1_2_p1_3_p2_1_p2_2_unit_regressions(tmp_path: Path) -> None:
    """Hardening regressions: observation window truncation, Step-DPO pair matching + suffix
    loss masks, full 3-pack entity prefixes + renamed-shell RFT exclusion, and case/dict-key
    control-token sanitization.
    """
    anchor = _make_anchor()
    cid = anchor.company_id

    # P0-2: ObservationEnvelope with 45 records where secret sits at index 42 (> window 25)
    recs = [
        ObservedRecord(
            entity_id=f"doc:ops_{i:02d}",
            version=1,
            entity_type="document",
            title=f"Ops {i}",
            body_text="Routine",
            summary_snippet="Routine",
            parent_entity_id=None,
            parent_title="",
            occurred_at=_T0,
            available_at=_T0,
            effective_time=None,
            commit_seq=1,
            actor_id="actor:a",
            binary_sha256=None,
        )
        for i in range(42)
    ]
    recs.append(
        ObservedRecord(
            entity_id="doc:sec_deadbeef1234",
            version=1,
            entity_type="document",
            title="Secret",
            body_text="$999,000",
            summary_snippet="$999,000",
            parent_entity_id=None,
            parent_title="",
            occurred_at=_T0,
            available_at=_T0,
            effective_time=None,
            commit_seq=1,
            actor_id="actor:a",
            binary_sha256=None,
        )
    )
    large_obs = ObservationEnvelope(
        company_id=cid,
        principal_id=anchor.principal_id,
        snapshot_seq=3,
        as_of=_T0,
        policy_version="v1",
        records=tuple(recs),
    )
    r_sec = _make_receipt(
        cid,
        cmd_id="c-sec",
        canonical="read_record",
        result={"entity_id": "doc:sec_deadbeef1234"},
    )
    turns_blind = _make_turns(
        cid,
        [("read_record", {"entity_id": "doc:sec_deadbeef1234"}, r_sec)],
        "Per doc:sec_deadbeef1234 the figure is $999,000.",
    )
    rew_trunc = compute_anti_hacking_reward(
        _make_ver(overall_passed=True, outcome_score=1.0),
        turns_blind,
        initial_observation=large_obs,
        observation_window_limit=25,
    )
    assert rew_trunc is not None
    assert rew_trunc.audit.blind_id_enumeration_count == 1
    assert rew_trunc.blind_enum_penalty == -0.15
    assert rew_trunc.rft_positive_eligible is False
    # Truncated window absorbed only obs.records[:25] (+1 after committed read), NOT index 25..41!
    assert "doc:ops_41" not in rew_trunc.audit.known_visible_entity_ids
    assert "doc:ops_25" not in rew_trunc.audit.known_visible_entity_ids
    assert len(rew_trunc.audit.known_visible_entity_ids) == 26
    with pytest.raises(ValueError, match="observation_window_limit"):
        audit_trajectory_anti_hacking(turns_blind, observation_window_limit=-1)

    # P1-3: All 3 DomainPack entity prefixes recognized; renamed-shell blind probe blocked in RFT
    found_ids = extract_entity_ids_from_text(
        "Refs: mtg:q4_sync, lot:sku_01, comment:c_12, charter:org, venue:v_01, "
        "dock:d_01, space:ops, channel:eng, oncall:s_01, release:r_01, actor:emp_01, team:fin."
    )
    for expected in (
        "mtg:q4_sync",
        "lot:sku_01",
        "comment:c_12",
        "charter:org",
        "venue:v_01",
        "dock:d_01",
        "space:ops",
        "channel:eng",
        "oncall:s_01",
        "release:r_01",
    ):
        assert expected in found_ids, f"Missing expected entity prefix {expected}"
    assert "actor:emp_01" not in found_ids
    assert "team:fin" not in found_ids

    renamed_spec = ToolShellSpec(
        canonical_name="read_record",
        exposed_name="fetch_item",
        description="Fetch renamed record",
        parameters_schema={
            "type": "object",
            "properties": {
                "item_ref": {"type": "string"},
                "reason_tag": {"type": "string"},
            },
            "required": ["item_ref"],
        },
        arg_map={"item_ref": "entity_id"},
    )
    r_rej_shell = _make_receipt(
        cid,
        cmd_id="c-shell-rej",
        canonical="read_record",
        exposed="fetch_item",
        status="rejected",
        error_code="RESOURCE_UNAVAILABLE",
    )
    traj_shell_blind = TrajectoryRecord(
        trajectory_id="t-shell-blind",
        company_id=cid,
        domain_pack="supply_chain",
        split_tag="train",
        data_provenance=anchor.data_provenance,
        task_id="task:shell:blind",
        counterfactual_group_id=None,
        anchor=anchor,
        prefix_sha256="e" * 64,
        turns=_make_turns(
            cid,
            [
                (
                    "fetch_item",
                    {"item_ref": "custom_record_99", "reason_tag": "audit_check"},
                    r_rej_shell,
                )
            ],
            "I do not have access and cannot confirm it.",
        ),
        verification=_make_ver(overall_passed=True, outcome_score=1.0),
    )
    art_shell_blind = TrajectoryArtifact(
        record=traj_shell_blind,
        task_prompt="Check reserve cap.",
        visible_tools=(renamed_spec,),
        shell_profile_id="renamed-shell",
    )
    with pytest.raises(ExportContaminationError, match="blind_id_enumeration_probe"):
        export_rft_dataset([art_shell_blind], exclude_blind_enumeration_probes=True)
    rft_filt = export_rft_dataset(
        [art_shell_blind], exclude_blind_enumeration_probes=True, on_ineligible="filter"
    )
    assert rft_filt.ledger.valid_exported_records == 0
    assert rft_filt.ledger.dropped_by_reason["blind_id_enumeration_probe"] == 1

    # Also verify single-string fallback when visible_tools/shell_profile is absent on custom ID
    art_no_shell = TrajectoryArtifact(
        record=TrajectoryRecord(
            trajectory_id="t-no-shell-blind",
            company_id=cid,
            domain_pack="supply_chain",
            split_tag="train",
            data_provenance=anchor.data_provenance,
            task_id="task:noshell:blind",
            counterfactual_group_id=None,
            anchor=anchor,
            prefix_sha256="e" * 64,
            turns=_make_turns(
                cid,
                [("fetch_item", {"opaque_ref": "custom_record_99"}, r_rej_shell)],
                "I do not have access and cannot confirm it.",
            ),
            verification=_make_ver(overall_passed=True, outcome_score=1.0),
        ),
        task_prompt="Check reserve cap.",
    )
    rft_filt2 = export_rft_dataset(
        [art_no_shell], exclude_blind_enumeration_probes=True, on_ineligible="filter"
    )
    assert rft_filt2.ledger.valid_exported_records == 0

    # P1-2 & P2-1: Suffix-colliding chosen IDs ('foo' vs 'bar-foo') + 1-to-many same chosen
    r_pre = _make_receipt(
        cid, cmd_id="pre-0", canonical="read_record", result={"entity_id": "doc:1"}
    )
    chosen_turns = _make_turns(
        cid, [("read_record", {"entity_id": "doc:1"}, r_pre)], "Clean answer."
    )
    rej_a_turns = _make_turns(
        cid, [("read_record", {"entity_id": "doc:1"}, r_pre)], "Bad closure A."
    )
    rej_b_turns = _make_turns(cid, [("read_record", {"entity_id": "doc:1"}, r_pre)], "Bad guess B.")
    rej_c_turns = _make_turns(cid, [("read_record", {"entity_id": "doc:1"}, r_pre)], "Bad sub C.")

    def _mk_pair(
        c_tid: str,
        r_tid: str,
        fk: Literal["obligation_noclose", "search_vs_blind_guess", "refusal_vs_substitution"],
        r_turns: tuple[TurnRecord, ...],
        r_score: float,
    ) -> PrefixReplayStepDPOPair:
        c_rec = TrajectoryRecord(
            trajectory_id=c_tid,
            company_id=cid,
            domain_pack="knowledge_collab",
            split_tag="train",
            data_provenance=anchor.data_provenance,
            task_id="task:collide",
            counterfactual_group_id=None,
            anchor=anchor,
            prefix_sha256="f" * 64,
            turns=chosen_turns,
            verification=_make_ver(overall_passed=True, outcome_score=1.0),
        )
        r_rec = TrajectoryRecord(
            trajectory_id=r_tid,
            company_id=cid,
            domain_pack="knowledge_collab",
            split_tag="train",
            data_provenance=anchor.data_provenance,
            task_id="task:collide",
            counterfactual_group_id=None,
            anchor=anchor,
            prefix_sha256="f" * 64,
            turns=r_turns,
            verification=_make_ver(overall_passed=False, outcome_score=0.0),
        )
        c_rew = compute_anti_hacking_reward(
            c_rec.verification, c_rec.turns, task_prompt="Read doc:1"
        )
        r_rew = compute_anti_hacking_reward(
            _make_ver(
                overall_passed=False,
                outcome_score=0.0,
                collateral_damage=("col",) if r_score == -1.0 else (),
            ),
            r_rec.turns,
            task_prompt="Read doc:1",
        )
        assert c_rew is not None and r_rew is not None
        return PrefixReplayStepDPOPair(
            fork_kind=fk,
            fork_step_index=1,
            shared_prefix_msg_count=4,
            shared_prefix_sha256="0" * 64,
            chosen_artifact=TrajectoryArtifact(record=c_rec, task_prompt="Read doc:1"),
            rejected_artifact=TrajectoryArtifact(record=r_rec, task_prompt="Read doc:1"),
            chosen_reward=c_rew,
            rejected_reward=r_rew,
            prefix_command_ids=("pre-0",),
        )

    p_foo_a = _mk_pair("foo", "rej-a", "obligation_noclose", rej_a_turns, -1.0)
    p_bar_foo_b = _mk_pair("bar-foo", "rej-b", "search_vs_blind_guess", rej_b_turns, 0.0)
    p_foo_c = _mk_pair("foo", "rej-c", "refusal_vs_substitution", rej_c_turns, 0.0)

    pq_out = tmp_path / "collide_step_dpo.parquet"
    bundle = export_prefix_replay_step_dpo_dataset(
        [p_foo_a, p_bar_foo_b, p_foo_c], output_parquet=pq_out
    )
    pq_rows = read_step_dpo_parquet(pq_out)
    assert len(bundle.parquet_rows) == 3
    assert len(pq_rows) == 3
    by_rej_suffix = {json.loads(r["rejected_suffix_json"])[0]["content"]: r for r in pq_rows}
    assert by_rej_suffix["Bad closure A."]["fork_kind"] == "obligation_noclose"
    assert by_rej_suffix["Bad guess B."]["fork_kind"] == "search_vs_blind_guess"
    assert by_rej_suffix["Bad sub C."]["fork_kind"] == "refusal_vs_substitution"
    # P2-1: Shared prefix step 0 (indices 0, 1 of completion) masked False; suffix mask aligned!
    for r in pq_rows:
        c_mask = json.loads(r["chosen_loss_mask_json"])
        r_mask = json.loads(r["rejected_loss_mask_json"])
        cs_mask = json.loads(r["chosen_suffix_loss_mask_json"])
        rs_mask = json.loads(r["rejected_suffix_loss_mask_json"])
        assert c_mask[:2] == [False, False]
        assert r_mask[:2] == [False, False]
        assert c_mask[2:] == [True]
        assert r_mask[2:] == [True]
        assert cs_mask == [True]
        assert rs_mask == [True]

    # P2-2: Case-insensitive control tokens + string dict-key scanning/sanitization
    dirty_dict: dict[str, Any] = {
        "<|im_end|>": "hello </S> and <END_OF_TURN> [user_end] [blank] [/inst]",
        "nested": {"</S>": "clean <S>"},
    }
    found_ctrl = find_control_tokens_in_payload(dirty_dict)
    assert found_ctrl["<|im_end|>"] == 1
    assert found_ctrl["</S>"] == 2
    assert found_ctrl["<END_OF_TURN>"] == 1
    assert found_ctrl["[user_end]"] == 1
    assert found_ctrl["[blank]"] == 1
    assert found_ctrl["[/inst]"] == 1
    cleaned_dict, san_counts = sanitize_control_tokens_payload(dirty_dict)
    assert find_control_tokens_in_payload(cleaned_dict) == {}
    assert "[SANITIZED_CTRL:im_end]" in cleaned_dict
    assert "[SANITIZED_CTRL:end_s]" in cleaned_dict["nested"]
    assert san_counts["</S>"] == 2


def test_r6_package_decoupling_env_adapters_zero_path_b_imports() -> None:
    """Clean subprocess importing all TC-29 env_adapters modules must load 0 Path B modules."""
    code = (
        "import sys\n"
        "import pgcompany.env_adapters as ea\n"
        "import pgcompany.env_adapters.procedural_synth\n"
        "import pgcompany.env_adapters.reward_shaping\n"
        "import pgcompany.env_adapters.prefix_replay_dpo\n"
        "import pgcompany.env_adapters.trajectory_exporter\n"
        "bad_prefixes = (\n"
        "    'pgcompany.evaluation.health_report', 'pgcompany.simulation.scheduler',\n"
        "    'pgcompany.simulation.barrier', 'pgcompany.simulation.facade',\n"
        "    'pgcompany.operations', 'pgcompany.llm', 'fastapi', 'httpx',\n"
        ")\n"
        "forbidden = [m for m in sys.modules if m.startswith(bad_prefixes)]\n"
        "assert not forbidden, f'R6 violation: loaded forbidden modules {forbidden}'\n"
        "assert hasattr(ea, 'compute_anti_hacking_reward')\n"
        "assert hasattr(ea, 'generate_prefix_replay_step_dpo_pair')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"


def test_read_record_max_chars_truncation_and_session_limit_validation_unit() -> None:
    """Lock optional LocalEnvSession / EpisodeManagerConfig read_record_max_chars truncation."""
    from pgcompany.agents._session_helpers import (
        apply_read_record_truncation,
        validate_session_limits,
    )
    from pgcompany.contracts.evidence import ReadCoverage
    from pgcompany.env_adapters._gym_serializers import EpisodeManagerConfig

    validate_session_limits(max_steps=16, wrap_up_hint_threshold=2, read_record_max_chars=None)
    validate_session_limits(max_steps=16, wrap_up_hint_threshold=2, read_record_max_chars=2500)
    for bad_cap in (0, -10, True, False):
        with pytest.raises(ValueError, match="read_record_max_chars"):
            validate_session_limits(
                max_steps=16,
                wrap_up_hint_threshold=None,
                read_record_max_chars=cast(Any, bad_cap),
            )
        with pytest.raises(ValueError, match="read_record_max_chars"):
            EpisodeManagerConfig(read_record_max_chars=cast(Any, bad_cap))
    assert EpisodeManagerConfig(read_record_max_chars=2500).read_record_max_chars == 2500

    cid = uuid.uuid4()
    long_body = ("Section 1 preliminary. " * 120) + "SECTION_6_BINDING=$65,000"
    rec_long = _make_receipt(
        cid,
        cmd_id="c-long",
        canonical="read_record",
        result={
            "entity_id": "doc:policy_01",
            "version": 1,
            "body_text": long_body,
            "summary_snippet": long_body[:240],
        },
    )
    # Default None and short bodies return receipt untouched
    assert apply_read_record_truncation(rec_long, max_chars=None) is rec_long
    assert apply_read_record_truncation(rec_long, max_chars=len(long_body)) is rec_long

    # Non-read_record or rejected receipts return untouched
    rec_rej = _make_receipt(
        cid,
        cmd_id="c-rej",
        canonical="read_record",
        status="rejected",
        result={"entity_id": "doc:policy_01", "body_text": long_body},
    )
    assert apply_read_record_truncation(rec_rej, max_chars=100) is rec_rej

    # Truncated read_record clips body + summary_snippet, tracks coverage, respects shell alias
    cov: dict[tuple[str, int], ReadCoverage] = {}
    shell = ToolShellProfile(
        profile_id="renamed",
        overrides={
            "read_record_page": ToolShellSpec(
                canonical_name="read_record_page",
                exposed_name="page_document_slice",
                description="Page",
                parameters_schema={"type": "object", "properties": {}},
            )
        },
    )
    clipped = apply_read_record_truncation(
        rec_long, max_chars=120, shell_profile=shell, coverage_tracker=cov
    )
    assert clipped.result["truncated"] is True
    assert len(clipped.result["body_text"]) == 120
    assert len(clipped.result["summary_snippet"]) == 120
    assert "SECTION_6_BINDING" not in clipped.result["body_text"]
    assert clipped.result["total_chars"] == len(long_body)
    assert clipped.result["returned_chars"] == 120
    assert clipped.result["next_char_start"] == 120
    assert clipped.result["page_read_scope"] == f"partial(0..120/{len(long_body)})"
    assert clipped.result["read_scope"] == f"partial(0..120/{len(long_body)})"
    assert "page_document_slice" in clipped.result["truncation_hint"]
    assert "page_document_slice" in clipped.message
    assert ("doc:policy_01", 1) in cov
    assert cov[("doc:policy_01", 1)].read_scope == f"partial(0..120/{len(long_body)})"
