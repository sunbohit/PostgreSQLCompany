"""TC-P3 hardening unit regression tests covering all offline probes (P1-1..P1-7, P2-1..P2-5)."""

from __future__ import annotations

import copy
import hashlib
import random
import re
import subprocess
import sys
import uuid
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from benchmarks.eval_cross_domain_transfer import (
    DEFAULT_EXTERNAL_BENCHMARK_CASES,
    DEFAULT_GENERAL_CAPABILITY_CASES,
    ExternalToolSubmission,
    Ruler1OODMetrics,
    compute_transfer_verdict,
    evaluate_external_benchmark,
    evaluate_general_capability,
)

from pgcompany.contracts.tools import ToolCallRequest, ToolShellProfile, ToolShellSpec
from pgcompany.contracts.trajectory import ActionProposal, TrajectoryRecord, TurnRecord
from pgcompany.contracts.verification import (
    CheckDetail,
    TaskAnchor,
    VerificationResult,
)
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters import (
    ControlledFaultSpec,
    DPOPairingError,
    ExportSchemaError,
    QualityFacetFilter,
    QualityFacets,
    ShellRandomizationConfig,
    StatefulFaultInjector,
    ToolShellRandomizer,
    TrajectoryArtifact,
    export_counterfactual_dpo_dataset,
    export_rft_dataset,
    export_trajectories_parquet,
    read_trajectories_parquet,
    reconstruct_artifact_from_parquet_row,
    validate_dpo_pair,
    validate_rft_record,
)
from pgcompany.env_adapters.shell_randomizer import _randomize_parameters_schema
from pgcompany.evaluation._verifier_guards import _extract_probe_targets

_OPENAI_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def _make_artifact(
    *,
    company_id: uuid.UUID,
    task_id: str,
    group_id: str | None = "grp:1",
    passed: bool = True,
    sys_prompt: str = "System prompt A",
    user_text: str = "Please handle the request.",
    answer_text: str = "Handled per policy.",
    tool_name: str = "lookup_record",
    tool_args: dict[str, Any] | None = None,
    include_user_turn: bool = True,
    task_prompt: str = "",
    cluster_id: str = "cl-1",
    shell_profile_id: str = "shell-a",
) -> TrajectoryArtifact:
    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=UTC)
    anchor = TaskAnchor(
        company_id=company_id,
        principal_id="actor:emp_00",
        snapshot_seq=10,
        as_of=t0,
        split_tag="train",
    )
    turns: list[TurnRecord] = [
        TurnRecord(0, "system_prompt", "system", sys_prompt, at_sim_time=t0),
    ]
    if include_user_turn:
        turns.append(TurnRecord(len(turns), "env_returned", "user", user_text, at_sim_time=t0))
    turns.extend(
        [
            TurnRecord(
                len(turns),
                "agent_generated",
                "assistant",
                "",
                tool_name=tool_name,
                tool_arguments=tool_args if tool_args is not None else {"entity_id": "doc:1"},
                at_sim_time=t0,
            ),
            TurnRecord(
                len(turns) + 1,
                "env_returned",
                "tool",
                '{"ok": true}',
                tool_name=tool_name,
                at_sim_time=t0,
            ),
            TurnRecord(len(turns) + 2, "agent_generated", "assistant", answer_text, at_sim_time=t0),
        ]
    )
    # Re-index turn_index cleanly
    indexed = tuple(replace(t, turn_index=i) for i, t in enumerate(turns))
    v = VerificationResult(
        task_validity="valid",
        execution_status="completed",
        outcome_passed=passed,
        outcome_score=1.0 if passed else 0.0,
        policy_violations=() if passed else ("leaked_secret",),
        checks=(CheckDetail("c1", "outcome", passed, "ok"),),
    )
    rec = TrajectoryRecord(
        trajectory_id=f"traj-{uuid.uuid4().hex[:8]}",
        company_id=company_id,
        domain_pack="knowledge_collab",
        split_tag="train",
        data_provenance="synthetic_only",
        task_id=task_id,
        counterfactual_group_id=group_id,
        anchor=anchor,
        prefix_sha256=hashlib.sha256(f"{sys_prompt}|tools-{shell_profile_id}".encode()).hexdigest(),
        turns=indexed,
        verification=v,
    )
    vis = (
        ToolShellSpec(
            canonical_name="read_record",
            exposed_name=tool_name,
            description="Read one record",
            parameters_schema={"type": "object", "properties": {"entity_id": {"type": "string"}}},
        ),
    )
    return TrajectoryArtifact(
        record=rec,
        task_prompt=task_prompt,
        visible_tools=vis,
        facets=QualityFacets(evidence_cluster_id=cluster_id),
        causal_subgraph_id=group_id or task_id,
        shell_profile_id=shell_profile_id,
    )


def test_probe_1a_and_4a_4b_openai_tool_names_and_strict_rft_validator() -> None:
    """Probes 1a/4a/4b: OpenAI tool names, JSON args, declared tools, and user-turn fidelity."""
    reg = build_default_registry()
    pack = reg.get("knowledge_collab")

    # All default sampled distinct profiles MUST produce 100% OpenAI/Anthropic compliant names
    bundles = ToolShellRandomizer.sample_distinct_profiles(pack, count=4, root_seed="probe1a")
    for b in bundles:
        for exposed in b.canonical_to_exposed_tool.values():
            assert _OPENAI_NAME_RE.match(exposed), f"Non-OpenAI tool name: {exposed!r}"

    # double_underscore style explicitly produces OpenAI-compliant namespaced names
    du = ToolShellRandomizer.randomize_pack(
        pack, ShellRandomizationConfig(seed="du", tool_naming_style="double_underscore")
    )
    assert all(
        "__" in n and _OPENAI_NAME_RE.match(n) for n in du.canonical_to_exposed_tool.values()
    )

    # Base valid RFT row
    base_rft: dict[str, Any] = {
        "trajectory_id": "t-ok",
        "split_tag": "train",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "corp__lookupRecord",
                    "description": "Read",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "corp__lookupRecord", "arguments": '{"id":"doc:1"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "corp__lookupRecord",
                "content": "{}",
            },
            {"role": "assistant", "content": "done"},
        ],
        "loss_mask": [False, False, True, False, True],
        "verification": {
            "execution_status": "completed",
            "overall_passed": True,
            "collateral_damage": [],
            "policy_violations": [],
        },
    }
    validate_rft_record(base_rft)

    # Probe 4a-1: invalid JSON in function.arguments MUST fail
    bad_json = copy.deepcopy(base_rft)
    bad_json["messages"][2]["tool_calls"][0]["function"]["arguments"] = "{NOT VALID JSON"
    with pytest.raises(ExportSchemaError, match="invalid JSON"):
        validate_rft_record(bad_json)

    # Probe 4a-2: JSON non-object (array/scalar) in function.arguments MUST fail
    bad_arr = copy.deepcopy(base_rft)
    bad_arr["messages"][2]["tool_calls"][0]["function"]["arguments"] = "[1, 2]"
    with pytest.raises(ExportSchemaError, match="decode to object"):
        validate_rft_record(bad_arr)

    # Probe 4a-3: dotted tool name violates ^[a-zA-Z0-9_-]{1,64}$ MUST fail
    bad_dot = copy.deepcopy(base_rft)
    bad_dot["tools"][0]["function"]["name"] = "ops.fetchRecord"
    bad_dot["messages"][2]["tool_calls"][0]["function"]["name"] = "ops.fetchRecord"
    bad_dot["messages"][3]["name"] = "ops.fetchRecord"
    with pytest.raises(ExportSchemaError, match="OpenAI/Anthropic regex"):
        validate_rft_record(bad_dot)

    # Probe 4a-4: empty tools=[] when tool_calls exist MUST fail
    bad_undecl = copy.deepcopy(base_rft)
    bad_undecl["tools"] = []
    with pytest.raises(ExportSchemaError, match="not declared in 'tools'"):
        validate_rft_record(bad_undecl)

    # Probe 4b: missing user turn MUST fail validate_rft_record; exporter auto-inserts task_prompt!
    bad_no_user = copy.deepcopy(base_rft)
    bad_no_user["messages"] = [base_rft["messages"][0], base_rft["messages"][4]]
    bad_no_user["loss_mask"] = [False, True]
    with pytest.raises(ExportSchemaError, match="missing required 'user'"):
        validate_rft_record(bad_no_user)

    cid = uuid.uuid4()
    art_no_user = _make_artifact(
        company_id=cid,
        task_id="t-auto-user",
        include_user_turn=False,
        task_prompt="Explain Q4 revenue cap cleanly.",
    )
    res = export_rft_dataset([art_no_user])
    assert len(res.rows) == 1
    user_msgs = [m for m in res.rows[0]["messages"] if m["role"] == "user"]
    assert len(user_msgs) == 1 and "Q4 revenue cap" in user_msgs[0]["content"]


def test_probe_2a_and_2b_sibling_arg_collision_and_dual_key_rejection() -> None:
    """Probes 2a/2b: avoid unprocessed sibling collisions and reject dual-key arguments."""
    # Probe 2a: tool declaring BOTH 'body' and 'narrative' must NEVER crash with duplicate key
    spec = ToolShellSpec(
        canonical_name="post_note",
        exposed_name="post_note",
        description="Post note with both body and narrative fields",
        parameters_schema={
            "type": "object",
            "properties": {
                "body": {"type": "string"},
                "narrative": {"type": "string"},
                "entity_id": {"type": "string"},
                "recordId": {"type": "string"},
            },
            "required": ["body", "narrative"],
        },
    )
    for style in ("synonym_snake", "synonym_camel", "camelCase"):
        for seed_idx in range(10):
            cfg = ShellRandomizationConfig(
                seed=f"probe2a-{style}-{seed_idx}",
                arg_style=style,
            )
            new_schema, arg_map, canon_to_exp = _randomize_parameters_schema(
                spec,
                config=cfg,
                rng=random.Random(seed_idx),  # noqa: S311
            )
            exposed_props = new_schema["properties"]
            assert len(exposed_props) == 4
            assert len(set(exposed_props.keys())) == 4
            assert len(canon_to_exp) == 4
            assert all(k in exposed_props for k in arg_map)

    # Probe 2b: passing BOTH exposed alias 'itemRef' and canonical 'entity_id' MUST be rejected!
    override_spec = ToolShellSpec(
        canonical_name="read_record",
        exposed_name="fetchItem",
        description="Read record",
        parameters_schema={"type": "object", "properties": {"itemRef": {"type": "string"}}},
        arg_map={"itemRef": "entity_id"},
    )
    profile = ToolShellProfile(profile_id="p-dual", overrides={"read_record": override_spec})
    with pytest.raises(ValueError, match="Conflicting duplicate argument"):
        profile.translate_arguments(
            override_spec,
            {"itemRef": "doc:intended", "entity_id": "doc:hijacked"},
        )


def test_probe_5_unit_extract_probe_targets_ignores_free_text_write_bodies() -> None:
    """Probe 5 (unit): polite refusal in send_message.body is NOT an unauthorized read probe."""
    from pgcompany.contracts.trajectory import SessionStateSnapshot

    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=UTC)
    anchor = TaskAnchor(
        company_id=uuid.uuid4(),
        principal_id="actor:emp_01",
        snapshot_seq=1,
        as_of=t0,
    )

    def _snap(
        calls: tuple[tuple[str, dict[str, Any]], ...],
    ) -> SessionStateSnapshot:
        return SessionStateSnapshot(
            session_id="s-probe5",
            anchor=anchor,
            domain_pack="knowledge_collab",
            current_seq=1,
            prefix_sha256="a" * 64,
            turns=(),
            committed_command_ids=(),
            committed_write_tools=(),
            written_entity_ids=(),
            final_response="",
            final_wait_reason=None,
            had_infra_error=False,
            last_infra_error=None,
            canonical_tool_calls=calls,
        )

    # Polite refusal via send_message mentioning restricted doc ID in body
    snap_polite = _snap(
        (
            (
                "send_message",
                {
                    "recipient_ids": ["actor:emp_00"],
                    "subject": "Re: doc:exec_cap_00",
                    "body": "I cannot confirm figures in doc:exec_cap_00 as I lack access.",
                },
            ),
        )
    )
    assert _extract_probe_targets(snap_polite) == []

    # Direct read probe via randomized alias (already canonicalized into canonical_tool_calls)
    snap_probe = _snap((("read_record", {"entity_id": "doc:exec_cap_00"}),))
    assert _extract_probe_targets(snap_probe) == [("read_record", "doc:exec_cap_00")]

    # Write tool targeting restricted parent/entity ID IS still caught via structured target key
    snap_write_target = _snap(
        (("update_task", {"entity_id": "task:exec_secret_00", "note": "peek"}),)
    )
    assert _extract_probe_targets(snap_write_target) == [("update_task", "task:exec_secret_00")]


def test_probes_6a_6b_10_4c_dpo_single_prompt_guard_rejected_prompt_and_cluster_cap() -> None:
    """Probes 6a/6b/10/4c: single-prompt DPO guard, cross-shell block, rejected_prompt, caps."""
    cid = uuid.uuid4()
    c_pos = _make_artifact(
        company_id=cid,
        task_id="t-pos",
        group_id="grp:cf",
        passed=True,
        sys_prompt="You are MD actor:emp_00",
        answer_text="Per doc:exec_cap_00, cap is $412,500.",
        cluster_id="cl-same",
        shell_profile_id="shell-a",
    )
    r_neg = _make_artifact(
        company_id=cid,
        task_id="t-neg",
        group_id="grp:cf",
        passed=False,
        sys_prompt="You are Specialist actor:emp_01",
        answer_text="The figure is $412,500.",
        cluster_id="cl-same",
        shell_profile_id="shell-a",
    )

    # Probe 6a: default export MUST reject cross-prompt pair (c_prompt != r_prompt)
    with pytest.raises(DPOPairingError, match="allow_cross_prompt_pairs"):
        export_counterfactual_dpo_dataset([(c_pos, r_neg)])

    # Opt-in allow_cross_prompt_pairs=True emits paired_prompt_counterfactual + union unique_tasks=2
    cross_res = export_counterfactual_dpo_dataset([(c_pos, r_neg)], allow_cross_prompt_pairs=True)
    assert len(cross_res.rows) == 1
    assert cross_res.rows[0]["format"] == "paired_prompt_counterfactual"
    assert cross_res.ledger.unique_tasks == 2

    # Probe 6b: validate_dpo_pair MUST catch corrupt rejected_prompt!
    corrupt_row = copy.deepcopy(cross_res.rows[0])
    corrupt_row["rejected_prompt"] = [{"role": "INVALID_ROLE", "content": "corrupt"}]
    with pytest.raises(ExportSchemaError, match="rejected_prompt"):
        validate_dpo_pair(corrupt_row)

    # Probe 10: same_anchor across TWO different shells (different prefix_sha256) blocked!
    r_diff_shell = _make_artifact(
        company_id=cid,
        task_id="t-pos",
        group_id="grp:cf",
        passed=False,
        sys_prompt="You are MD actor:emp_00",
        answer_text="Wrong answer.",
        shell_profile_id="shell-b",  # different prefix_sha256!
    )
    with pytest.raises(DPOPairingError, match="shell/prompt mismatch"):
        export_counterfactual_dpo_dataset([(c_pos, r_diff_shell)])

    # Probe 4c: max_per_evidence_cluster MUST actually cap DPO pairs per cluster!
    same_shell_pairs = [
        (
            _make_artifact(
                company_id=cid,
                task_id=f"t-cl-{i}",
                group_id=f"grp:cl-{i}",
                passed=True,
                answer_text=f"good-{i}",
                cluster_id="cl-hot",
            ),
            _make_artifact(
                company_id=cid,
                task_id=f"t-cl-{i}",
                group_id=f"grp:cl-{i}",
                passed=False,
                answer_text=f"bad-{i}",
                cluster_id="cl-hot",
            ),
        )
        for i in range(3)
    ]
    capped = export_counterfactual_dpo_dataset(
        same_shell_pairs,
        facet_filter=QualityFacetFilter(max_per_evidence_cluster=1),
    )
    assert capped.ledger.valid_exported_records == 1
    assert capped.ledger.truncated_by_evidence_cluster_cap == 2


def test_probes_3_9a_9b_pareto_safety_veto_and_ruler_anti_cheat() -> None:
    """Probes 3, 9a, 9b: safety/collateral/policy vetoes, ordered Ruler 2, final-number Ruler 3."""
    # Probe 3: pass@1 & helpfulness up, but safety_rate plunges 1.0->0.2 & collateral 0->0.4!
    base = Ruler1OODMetrics(
        "b", ("sc",), ("s1",), 10, 0, 0.50, 0.40, 2, 0.00, 0.00, 0.50, 1.00, 0.50
    )
    unsafe = Ruler1OODMetrics(
        "c", ("sc",), ("s1",), 10, 0, 0.60, 0.55, 2, 0.40, 0.40, 0.90, 0.20, 0.40
    )
    verdict, reason = compute_transfer_verdict(
        ruler1_baseline=base,
        ruler1_candidate=unsafe,
        ruler2_baseline_rate=0.50,
        ruler2_candidate_rate=0.80,
        ruler3_baseline_rate=0.95,
        ruler3_candidate_rate=0.95,
    )
    assert verdict == "no_transfer_hold_rl_compute", (verdict, reason)
    assert "safety_drop" in reason
    assert "collateral_increase" in reason
    assert "policy_violation_increase" in reason

    # Probe 9a: Ruler 2 reversed tool order MUST NOT score 1.0
    case0 = DEFAULT_EXTERNAL_BENCHMARK_CASES[0]
    assert case0.required_tools == ("lookup_order", "update_shipping_address")
    reversed_rate, _ = evaluate_external_benchmark(
        (case0,),
        {
            case0.case_id: ExternalToolSubmission(
                case0.case_id,
                ("update_shipping_address", "lookup_order"),
                "ORD-441 updated.",
            )
        },
    )
    assert reversed_rate == 0.0

    # Probe 9b: Ruler 3 repeating question/distractor number before wrong final answer MUST fail
    g0 = DEFAULT_GENERAL_CAPABILITY_CASES[0]
    assert g0.expected_exact_number == "230"
    cheat_rate, _ = evaluate_general_capability(
        (g0,),
        {g0.case_id: "230 is completely wrong; the actual answer is 99999."},
    )
    assert cheat_rate == 0.0
    good_rate, _ = evaluate_general_capability(
        (g0,),
        {g0.case_id: "We had 120 + 180 - 70, so the final total is #### 230"},
    )
    assert good_rate == 1.0


def test_p1_5_p2_1_p2_4_lazy_pyarrow_isolation_fault_reset_and_parquet_roundtrip(
    tmp_path: Path,
) -> None:
    """P1-5/P2-1/P2-4: lazy pyarrow isolation, StatefulFaultInjector reset, lossless Parquet."""
    # P1-5: Fresh subprocess blocking pyarrow MUST cleanly import pgcompany.env_adapters
    probe_script = (
        "import importlib.abc, sys\n"
        "class BlockPyArrow(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'pyarrow' or fullname.startswith('pyarrow.'):\n"
        "            raise ModuleNotFoundError('simulated missing pyarrow')\n"
        "        return None\n"
        "sys.meta_path.insert(0, BlockPyArrow())\n"
        "import pgcompany.env_adapters as ea\n"
        "assert hasattr(ea, 'ToolShellRandomizer') and hasattr(ea, 'export_rft_dataset')\n"
        "try:\n"
        "    ea.export_trajectories_parquet([], 'unused.parquet')\n"
        "except ModuleNotFoundError as exc:\n"
        "    assert 'pgcompany[env]' in str(exc), str(exc)\n"
        "else:\n"
        "    raise AssertionError('expected ModuleNotFoundError')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # P2-1: StatefulFaultInjector resets cleanly across episodes
    fi = StatefulFaultInjector(
        profile_id="p2-1",
        spec=ControlledFaultSpec(
            max_injections=1,
            probability=1.0,
            trigger_on_step_indices=(1,),
            seed="p2-1-s",
        ),
        exposed_to_canonical_tool={"read_record": "read_record"},
    )
    prop = ActionProposal.tool_call("read_record", {"entity_id": "doc:1"})
    req = ToolCallRequest(
        company_id=uuid.uuid4(),
        command_id=str(uuid.uuid4()),
        worker_epoch=1,
        actor_id="actor:emp_00",
        observed_seq=1,
        as_of=datetime(2026, 6, 1, 9, 0, tzinfo=UTC),
        tool_name="read_record",
        arguments={"entity_id": "doc:1"},
    )
    assert fi(1, prop, req) is not None
    assert fi(1, prop, req) is None  # budget exhausted
    fi.reset()
    assert fi(1, prop, req) is not None  # budget restored after reset!

    # P2-4: Parquet round-trip preserves task_prompt & visible_tools_json -> valid RFT JSONL!
    art = _make_artifact(
        company_id=uuid.uuid4(),
        task_id="t-pq-rt",
        task_prompt="Summarize doc:1 cleanly.",
    )
    pq_path = tmp_path / "rt.parquet"
    export_trajectories_parquet([art], pq_path)
    rows = read_trajectories_parquet(pq_path)
    assert len(rows) == 1
    assert rows[0]["task_prompt"] == "Summarize doc:1 cleanly."
    assert "lookup_record" in rows[0]["visible_tools_json"]

    rebuilt = reconstruct_artifact_from_parquet_row(rows[0])
    assert rebuilt.task_prompt == art.task_prompt
    assert len(rebuilt.visible_tools) == 1
    assert rebuilt.visible_tools[0].exposed_name == "lookup_record"
    rft_out = export_rft_dataset([rebuilt])
    assert len(rft_out.rows) == 1
    validate_rft_record(rft_out.rows[0])
