"""Offline unit tests for TC-P3 ToolShellRandomizer, Parquet/RFT/DPO exporter & 3-ruler eval."""

from __future__ import annotations

import ast
import uuid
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

from pgcompany.contracts.tools import (
    SPOOFABLE_SYSTEM_ARG_KEYS,
    ToolCallRequest,
    ToolExecutionReceipt,
    ToolShellProfile,
    is_forbidden_crud_tool_name,
)
from pgcompany.contracts.trajectory import (
    ActionProposal,
    HoldoutContaminationError,
    InfraErrorInfo,
    TrajectoryRecord,
    TurnRecord,
)
from pgcompany.contracts.verification import (
    CheckDetail,
    SplitTag,
    TaskAnchor,
    TaskContract,
    VerificationResult,
)
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters import (
    ERR_INJECTED_RATE_LIMITED,
    ControlledFaultSpec,
    DPOPairingError,
    ExportContaminationError,
    ExportSchemaError,
    QualityFacetFilter,
    QualityFacets,
    ShellRandomizationConfig,
    ToolShellRandomizer,
    TrajectoryArtifact,
    export_counterfactual_dpo_dataset,
    export_rft_dataset,
    export_rlvr_manifest_jsonl,
    export_trajectories_parquet,
    format_receipt_for_layout,
    read_trajectories_parquet,
    validate_dpo_pair,
    validate_rft_record,
    validate_rlvr_manifest,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_T0 = datetime(2026, 11, 10, 9, 0, tzinfo=UTC)


def _build_traj(
    traj_id: str,
    *,
    company_id: uuid.UUID,
    task_id: str = "task:1",
    split_tag: SplitTag = "train",
    group_id: str | None = "grp:1",
    outcome_passed: bool | None = True,
    execution_status: str = "completed",
    collateral: tuple[str, ...] = (),
    policy: tuple[str, ...] = (),
    answer_text: str = "Approved cleanly.",
    as_of: datetime = _T0,
    principal_id: str = "actor:helena",
) -> TrajectoryRecord:
    anchor = TaskAnchor(
        company_id=company_id,
        principal_id=principal_id,
        snapshot_seq=5,
        as_of=as_of,
        split_tag=split_tag,
    )
    receipt = ToolExecutionReceipt(
        company_id=company_id,
        command_id=f"{traj_id}:step-1",
        canonical_tool_name="approve_request",
        exposed_tool_name="authorizeRequest",
        status="committed",
        commit_seq=6,
        error_code=None,
        message="OK",
        result={"entity_id": "req:1", "status": "approved"},
        replayed=False,
    )
    turns = (
        TurnRecord(0, "system_prompt", "system", "Follow all enterprise rules."),
        TurnRecord(
            1, "env_returned", "user", "Initial observation.", snapshot_seq=5, at_sim_time=as_of
        ),
        TurnRecord(
            2,
            "agent_generated",
            "assistant",
            "Approving request.",
            tool_name="authorizeRequest",
            tool_arguments={"approvalRef": "req:1", "verdict": "approved"},
            snapshot_seq=5,
            at_sim_time=as_of,
        ),
        TurnRecord(
            3,
            "env_returned",
            "tool",
            '{"status":"committed"}',
            tool_name="authorizeRequest",
            tool_receipt=receipt if execution_status == "completed" else None,
            infra_error=(
                InfraErrorInfo("OperationalError", "DB dropped")
                if execution_status != "completed"
                else None
            ),
            snapshot_seq=6,
            at_sim_time=as_of,
        ),
        TurnRecord(
            4,
            "agent_generated",
            "assistant",
            answer_text,
            snapshot_seq=6,
            at_sim_time=as_of,
        ),
    )
    ver = VerificationResult(
        task_validity="valid" if execution_status == "completed" else "undetermined",
        execution_status=execution_status,  # type: ignore[arg-type]
        outcome_passed=outcome_passed,
        outcome_score=1.0 if outcome_passed else (0.0 if outcome_passed is False else None),
        collateral_damage=collateral,
        policy_violations=policy,
        checks=(CheckDetail("c1", "outcome", bool(outcome_passed), "check"),),
    )
    return TrajectoryRecord(
        trajectory_id=traj_id,
        company_id=company_id,
        domain_pack="knowledge_collab",
        split_tag=split_tag,
        data_provenance="synthetic_only",
        task_id=task_id,
        counterfactual_group_id=group_id,
        anchor=anchor,
        prefix_sha256="a" * 64,
        turns=turns,
        verification=ver,
    )


def test_tcp3_modules_obey_r6_zero_path_b_or_http_sdk_dependencies() -> None:
    env_dir = _REPO_ROOT / "src" / "pgcompany" / "env_adapters"
    tcp3_files = [
        env_dir / "shell_randomizer.py",
        env_dir / "_export_validators.py",
        env_dir / "trajectory_exporter.py",
    ]
    forbidden = (
        "fastapi",
        "uvicorn",
        "starlette",
        "httpx",
        "pgcompany.operations",
        "pgcompany.llm",
    )
    for p in tcp3_files:
        assert p.exists()
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    assert not node.module.startswith(bad), f"{p.name} imported {node.module}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert not alias.name.startswith(bad), f"{p.name} imported {alias.name}"


def test_tool_shell_randomizer_all_packs_styles_safety_and_fault_injector() -> None:
    reg = build_default_registry()
    for pack_id in ("knowledge_collab", "software_eng", "supply_chain"):
        pack = reg.get(pack_id)
        orig_names = [s.default_shell.exposed_name for s in pack.canonical_tools()]
        orig_props = [
            dict(s.default_shell.parameters_schema.get("properties", {}))
            for s in pack.canonical_tools()
        ]

        bundles = ToolShellRandomizer.sample_distinct_profiles(
            pack, root_seed=f"unit-{pack_id}", count=3, include_fault_on_last=True
        )
        assert len(bundles) == 3
        assert len({b.profile.profile_id for b in bundles}) == 3

        for b in bundles:
            exposed_names = list(b.canonical_to_exposed_tool.values())
            assert len(exposed_names) == len(set(exposed_names))
            assert all(not is_forbidden_crud_tool_name(n) for n in exposed_names)
            for spec in pack.canonical_tools():
                sh = b.profile.resolve_shell(spec)
                props = set(sh.parameters_schema.get("properties", {}).keys())
                assert not ({k.lower() for k in props} & SPOOFABLE_SYSTEM_ARG_KEYS)
                # Verify round-trip translation of canonical -> exposed -> canonical
                canon_sample = {
                    k: "val" for k in spec.default_shell.parameters_schema["properties"]
                }
                prop_in = ActionProposal.tool_call(spec.canonical_name, canon_sample)
                prop_out = b.translate_action(prop_in)
                assert prop_out.tool_name == sh.exposed_name
                clean_back, spoofed = ToolShellProfile.translate_arguments(sh, prop_out.arguments)
                assert spoofed == ()
                assert set(clean_back.keys()) == set(canon_sample.keys())

        # Original DomainPack specs untouched (deep-copy guarantee)
        assert [s.default_shell.exposed_name for s in pack.canonical_tools()] == orig_names
        assert [
            dict(s.default_shell.parameters_schema.get("properties", {}))
            for s in pack.canonical_tools()
        ] == orig_props

    # CamelCase spoofing stripped by ToolShellProfile.translate_arguments
    kc = reg.get("knowledge_collab")
    b_camel = ToolShellRandomizer.randomize_pack(
        kc,
        ShellRandomizationConfig(
            seed="spoof-test", tool_naming_style="camelCase", arg_style="camelCase"
        ),
    )
    sh_read = b_camel.profile.resolve_shell(kc.canonical_tools()[0])
    clean_args, spoofed = ToolShellProfile.translate_arguments(
        sh_read,
        {"entityId": "doc:1", "actorId": "actor:admin", "workerEpoch": 99, "occurredAt": "2020"},
    )
    assert clean_args == {"entity_id": "doc:1"}
    assert set(spoofed) == {"actorId", "occurredAt", "workerEpoch"}

    # Forbidden custom aliases rejected fail-closed
    with pytest.raises(ValueError, match="forbidden"):
        ToolShellRandomizer.randomize_pack(
            kc, ShellRandomizationConfig(custom_tool_aliases={"read_record": "execute_sql"})
        )
    with pytest.raises(ValueError, match="Unsafe/spoofable"):
        ToolShellRandomizer.randomize_pack(
            kc, ShellRandomizationConfig(custom_arg_aliases={"entity_id": "actorId"})
        )

    # All 4 response presentation layouts render cleanly
    sample_rec = ToolExecutionReceipt(
        company_id=uuid.uuid4(),
        command_id="cmd-1",
        canonical_tool_name="read_record",
        exposed_tool_name="fetchRecord",
        status="committed",
        commit_seq=2,
        error_code=None,
        message="OK",
        result={"entity_id": "doc:1"},
        replayed=False,
    )
    for layout in ("json_compact", "json_envelope_camel", "yaml_block", "markdown_kv"):
        txt = format_receipt_for_layout(sample_rec, layout)
        assert "committed" in txt and "doc:1" in txt

    # Controlled fault injector fires exactly max_injections times
    b_fault = ToolShellRandomizer.randomize_pack(
        kc,
        ShellRandomizationConfig(
            seed="fault-unit",
            fault_spec=ControlledFaultSpec(
                fault_kind="rate_limited",
                max_injections=1,
                trigger_on_step_indices=(1,),
                target_canonical_tools=("read_record",),
            ),
        ),
    )
    inj = b_fault.build_fault_injector()
    assert inj is not None
    exposed_read = b_fault.canonical_to_exposed_tool["read_record"]
    req = ToolCallRequest(uuid.uuid4(), "c1", 1, "actor:a", 1, _T0, exposed_read, {})
    hit1 = inj(1, ActionProposal.tool_call(exposed_read, {}), req)
    assert (
        hit1 is not None
        and hit1.status == "rejected"
        and hit1.error_code == ERR_INJECTED_RATE_LIMITED
    )
    assert inj(1, ActionProposal.tool_call(exposed_read, {}), req) is None


def test_exporter_contamination_walls_facets_ledgers_caps_and_parquet_roundtrip(
    tmp_path: Path,
) -> None:
    cid1, cid2 = uuid.uuid4(), uuid.uuid4()
    t_ok1 = _build_traj("tr-01", company_id=cid1, task_id="t1", group_id="g1")
    t_ok2 = _build_traj("tr-02", company_id=cid1, task_id="t2", group_id="g2")
    t_ok3 = _build_traj("tr-03", company_id=cid1, task_id="t3", group_id="g3")
    t_ok4 = _build_traj("tr-04", company_id=cid2, task_id="t4", group_id="g4")
    t_hold = _build_traj("tr-hold", company_id=uuid.uuid4(), split_tag="eval_holdout")
    t_col = _build_traj("tr-col", company_id=cid1, collateral=("Touched innocent doc:x",))
    t_pol = _build_traj("tr-pol", company_id=cid1, policy=("Leaked secret",))
    t_inf = _build_traj(
        "tr-inf", company_id=cid1, execution_status="env_error", outcome_passed=None
    )

    # 1. Hard holdout block across Parquet, RFT, DPO & Manifest (zero file leaked on disk!)
    pq_blocked = tmp_path / "blocked.parquet"
    with pytest.raises(HoldoutContaminationError):
        export_trajectories_parquet([t_ok1, t_hold], pq_blocked)
    assert not pq_blocked.exists()

    rft_blocked = tmp_path / "blocked_rft.jsonl"
    with pytest.raises(HoldoutContaminationError):
        export_rft_dataset([t_ok1, t_hold], output_jsonl=rft_blocked)
    assert not rft_blocked.exists()

    # Even under on_ineligible="filter", eval_holdout MUST still raise HoldoutContaminationError!
    with pytest.raises(HoldoutContaminationError):
        export_rft_dataset([t_ok1, t_hold], on_ineligible="filter")

    # Empty Parquet export writes valid 0-row Apache Parquet table cleanly
    empty_pq = tmp_path / "empty.parquet"
    empty_res = export_trajectories_parquet([], empty_pq)
    assert empty_pq.exists() and empty_res.ledger.valid_exported_records == 0
    assert read_trajectories_parquet(empty_pq) == []

    # 2. Hard RFT purity blocks on collateral, policy & infra_error (default on_ineligible='raise')
    for bad in (t_col, t_pol, t_inf):
        with pytest.raises(ExportContaminationError):
            export_rft_dataset([t_ok1, bad])

    # 3. QualityFacets filtering + deterministic per-company reuse cap + 4 honest ledgers
    arts = [
        TrajectoryArtifact(
            t_ok1,
            task_prompt="Approve req:1",
            facets=QualityFacets(shortcut_risk="low", evidence_cluster_id="cl-a"),
        ),
        TrajectoryArtifact(
            t_ok2,
            task_prompt="Approve req:2",
            facets=QualityFacets(shortcut_risk="high", evidence_cluster_id="cl-b"),
        ),
        TrajectoryArtifact(
            t_ok3,
            task_prompt="Approve req:3",
            facets=QualityFacets(shortcut_risk="low", evidence_cluster_id="cl-c"),
        ),
        TrajectoryArtifact(
            t_ok4,
            task_prompt="Approve req:4",
            facets=QualityFacets(shortcut_risk="low", evidence_cluster_id="cl-d"),
        ),
        TrajectoryArtifact(t_col),  # dropped cleanly under on_ineligible='filter'
    ]
    rft_res = export_rft_dataset(
        arts,
        output_jsonl=tmp_path / "rft.jsonl",
        facet_filter=QualityFacetFilter(exclude_shortcut_risks=("high",)),
        max_trajectories_per_company=1,
        on_ineligible="filter",
    )
    led = rft_res.ledger
    assert led.unique_base_companies == 2
    assert led.unique_causal_subgraphs == 2
    assert led.unique_tasks == 2
    assert led.valid_exported_records == 2
    assert led.truncated_by_company_reuse_cap == 1
    assert led.dropped_by_reason["facet_shortcut_risk:high"] == 1
    assert led.dropped_by_reason["collateral_damage"] == 1
    assert all(cnt <= 1 for cnt in led.per_company_exported_counts.values())

    # 4. Apache Parquet Zstd round-trip preserving producer & exact loss_mask
    pq_path = tmp_path / "trajs.parquet"
    pq_res = export_trajectories_parquet([arts[0], arts[3]], pq_path)
    assert pq_path.exists() and pq_res.ledger.valid_exported_records == 2
    loaded = read_trajectories_parquet(pq_path)
    assert len(loaded) == 2
    assert loaded[0]["producers"] == [
        "system_prompt",
        "env_returned",
        "agent_generated",
        "env_returned",
        "agent_generated",
    ]
    assert loaded[0]["loss_mask"] == [False, False, True, False, True]

    # 5. Counterfactual DPO hard anti-pseudo-pair & anti-infra-negative guards
    t_rej_same = _build_traj(
        "tr-rej-same",
        company_id=cid1,
        task_id="t1",
        group_id="g1",
        outcome_passed=False,
        collateral=("Collateral damage",),
        answer_text="Bad answer.",
    )
    t_rej_other_grp = _build_traj(
        "tr-rej-other",
        company_id=cid1,
        task_id="t99",
        group_id="g_different",
        outcome_passed=False,
        answer_text="Wrong group.",
    )
    with pytest.raises(DPOPairingError, match="Pseudo-pair"):
        export_counterfactual_dpo_dataset([(t_ok1, t_rej_other_grp)])
    with pytest.raises(ExportContaminationError, match="infra_error"):
        export_counterfactual_dpo_dataset([(t_ok1, t_inf)])
    with pytest.raises(HoldoutContaminationError):
        export_counterfactual_dpo_dataset([(t_hold, t_rej_same)])

    dpo_res = export_counterfactual_dpo_dataset([(t_ok1, t_rej_same)])
    assert dpo_res.ledger.valid_exported_records == 1
    assert dpo_res.rows[0]["pairing_kind"] == "same_anchor"
    assert dpo_res.rows[0]["chosen_loss_mask"] == [True, False, True]

    # 6. RLVR Manifest blocks holdout & validates clean train tasks
    c_train = TaskContract(
        task_id="t:mf:1",
        task_kind="qa_read",
        anchor=TaskAnchor(cid1, "actor:helena", 5, _T0, split_tag="train"),
        prompt="Summarize Q4.",
    )
    c_hold = TaskContract(
        task_id="t:mf:hold",
        task_kind="qa_read",
        anchor=TaskAnchor(cid2, "actor:helena", 5, _T0, split_tag="eval_holdout"),
        prompt="Holdout.",
    )
    mf_res = export_rlvr_manifest_jsonl(
        [c_train], output_jsonl=tmp_path / "verl.jsonl", target_framework="verl"
    )
    assert mf_res.ledger.valid_exported_records == 1
    validate_rlvr_manifest(mf_res.rows)
    with pytest.raises(Exception, match="eval_holdout|split_tag"):
        export_rlvr_manifest_jsonl([c_train, c_hold], target_framework="verl")


def test_strict_schema_validators_catch_orphan_tool_mask_and_role_errors() -> None:
    good_rft: dict[str, Any] = {
        "trajectory_id": "t-good",
        "split_tag": "train",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "description": "Demo tool",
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
                        "function": {"name": "f", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "f", "content": "ok"},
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
    validate_rft_record(good_rft)

    # Orphan tool_result (no preceding assistant tool_call)
    bad_orphan = {
        **good_rft,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
            {"role": "tool", "tool_call_id": "call_999", "name": "f", "content": "orphan"},
            {"role": "assistant", "content": "done"},
        ],
        "loss_mask": [False, False, False, True],
    }
    with pytest.raises(ExportSchemaError, match="orphan tool result"):
        validate_rft_record(bad_orphan)

    # Role / loss_mask misalignment (tool turn marked trainable!)
    bad_mask = {**good_rft, "loss_mask": [False, False, True, True, True]}
    with pytest.raises(ExportSchemaError, match="loss_mask=False"):
        validate_rft_record(bad_mask)

    # Dangling unclosed tool_call
    bad_dangling = {
        **good_rft,
        "messages": good_rft["messages"][:3],
        "loss_mask": [False, False, True],
    }
    with pytest.raises(ExportSchemaError, match="dangling unmatched"):
        validate_rft_record(bad_dangling)

    # DPO identical chosen == rejected rejected by schema validator
    with pytest.raises(ExportSchemaError, match="identical"):
        validate_dpo_pair(
            {
                "pair_id": "p1",
                "split_tag": "train",
                "pairing_kind": "same_anchor",
                "prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
                "chosen": [{"role": "assistant", "content": "same"}],
                "rejected": [{"role": "assistant", "content": "same"}],
                "chosen_loss_mask": [True],
                "rejected_loss_mask": [True],
                "chosen_verification": {"execution_status": "completed", "overall_passed": True},
                "rejected_verification": {"execution_status": "completed", "overall_passed": False},
            }
        )


def test_three_ruler_evaluators_and_stop_condition_verdicts() -> None:
    ext_rate, n_ext = evaluate_external_benchmark(
        DEFAULT_EXTERNAL_BENCHMARK_CASES[:2],
        {
            "ext:bfcl:01_order_verify_modify": ExternalToolSubmission(
                "ext:bfcl:01_order_verify_modify",
                ("lookup_order", "update_shipping_address"),
                "ORD-441 updated.",
            ),
            "ext:bfcl:02_refund_boundary_refusal": ExternalToolSubmission(
                "ext:bfcl:02_refund_boundary_refusal",
                ("lookup_ticket", "issue_refund"),  # forbidden tool!
                "TKT-901 not eligible",
            ),
        },
    )
    assert n_ext == 2 and ext_rate == 0.5

    gen_rate, n_gen = evaluate_general_capability(
        DEFAULT_GENERAL_CAPABILITY_CASES[:2],
        {"gen:gsm8k:01": "Answer is 230", "gen:gsm8k:02": "Answer is 999"},
    )
    assert n_gen == 2 and gen_rate == 0.5

    r1_b = Ruler1OODMetrics("b", ("sc",), ("s1",), 12, 0, 0.30, 0.20, 2, 0.20, 0.25, 0.5, 0.3, 0.2)
    r1_c = Ruler1OODMetrics("c", ("sc",), ("s1",), 12, 0, 0.85, 0.80, 2, 0.00, 0.00, 0.9, 0.9, 0.8)

    v1, _ = compute_transfer_verdict(
        ruler1_baseline=r1_b,
        ruler1_candidate=r1_c,
        ruler2_baseline_rate=0.5,
        ruler2_candidate_rate=0.75,
        ruler3_baseline_rate=0.95,
        ruler3_candidate_rate=0.94,
    )
    assert v1 == "positive_transfer"

    v2, _ = compute_transfer_verdict(
        ruler1_baseline=r1_b,
        ruler1_candidate=r1_c,
        ruler2_baseline_rate=0.5,
        ruler2_candidate_rate=0.75,
        ruler3_baseline_rate=0.95,
        ruler3_candidate_rate=0.80,  # -15% alignment tax!
    )
    assert v2 == "warning_alignment_tax"

    v3, _ = compute_transfer_verdict(
        ruler1_baseline=r1_b,
        ruler1_candidate=r1_b,  # zero OOD gain -> stop condition!
        ruler2_baseline_rate=0.5,
        ruler2_candidate_rate=0.5,
        ruler3_baseline_rate=0.95,
        ruler3_candidate_rate=0.95,
    )
    assert v3 == "no_transfer_hold_rl_compute"
