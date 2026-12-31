"""Live PostgreSQL 17 integration & Path A full-stack seal suite for TC-P3.

Verifies all three TC-P3 acceptance criteria and adversarial guardrails on live PG 17:
1. Acceptance #1 (Multi-Shell Semantic Equivalence + Controlled Fault Injection + Leg-3 Guard):
   Runs the exact same constrained-write task across ALL 3 built-in DomainPacks under default
   shell + 2 distinct randomized shells (camelCase + kebab-case/synonym_camel + yaml_block +
   controlled RATE_LIMITED fault injection with retry) on isolated UNLOGGED Overlay branches,
   verifying 100% equivalent kernel semantics & SQLTaskVerifier pass, plus zero Leg-3 spoofing
   or unauthorized-probe bypass under camelCase shells;
2. Acceptance #2 (Dual-Layer Code + SQL ``eval_holdout`` Wall & Hard Contamination Blocks):
   Verifies real DB ``eval_holdout`` companies disguised as ``split_tag='train'`` are blocked
   by SQL verification across Parquet, RFT, DPO, and RLVR Manifest with zero files written;
   real PG collateral-damaged, policy-violating, infra-failed, and pseudo-paired trajectories
   are all hard-blocked;
3. Acceptance #3 (Real Apache Parquet Zstd + RFT + Counterfactual DPO + RLVR Manifest + Four
   Honest Ledgers + Reuse Cap + Three-Ruler Cross-Domain Transfer Benchmark):
   End-to-end Path A seal (TC-P0 -> TC-P1 -> TC-P3) producing verified Parquet/RFT/DPO/verl
   artifacts with exact loss_mask & deterministic per-company reuse cap disclosure, followed by
   live PG 17 3-ruler transfer evaluation on unseen ``eval_holdout`` orgs & unseen shells.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import psycopg
import pytest
from benchmarks.eval_cross_domain_transfer import run_stub_transfer_evaluation

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.bootstrap_sampler import SamplingBounds
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.trajectory import (
    ActionProposal,
    HoldoutContaminationError,
    InfraErrorInfo,
    TrajectoryRecord,
)
from pgcompany.contracts.verification import TaskContract
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters import (
    ERR_INJECTED_RATE_LIMITED,
    CalibratedTaskCase,
    ControlledFaultSpec,
    DPOPairingError,
    ExportContaminationError,
    OverlayStoreAdapter,
    ProceduralSynthesisConfig,
    QualityFacetFilter,
    QualityFacets,
    RandomizedShellBundle,
    ShellRandomizationConfig,
    ToolShellRandomizer,
    TrajectoryArtifact,
    build_counterfactual_tasks_for_company,
    export_counterfactual_dpo_dataset,
    export_rft_dataset,
    export_rlvr_manifest_jsonl,
    export_trajectories_parquet,
    read_trajectories_parquet,
    synthesize_light_companies,
    validate_dpo_dataset,
    validate_rft_dataset,
    validate_rlvr_manifest,
)
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier

pytestmark = pytest.mark.pg_integration


def _conn_factory(dsn: str) -> Callable[[], AbstractContextManager[psycopg.Connection[Any]]]:
    @contextmanager
    def _open() -> Iterator[psycopg.Connection[Any]]:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as conn:
            yield conn

    return _open


async def _run_case_on_overlay(
    cf: Callable[[], AbstractContextManager[psycopg.Connection[Any]]],
    case: CalibratedTaskCase,
    *,
    slot_id: int,
    branch_id: str,
    bundle: RandomizedShellBundle | None = None,
    override_actions: tuple[ActionProposal, ...] | None = None,
    inject_infra_abort: bool = False,
) -> tuple[TrajectoryArtifact, int]:
    """Execute one episode on an isolated UNLOGGED Overlay branch and return (artifact, faults)."""
    registry = build_default_registry()
    verifier = SQLTaskVerifier()
    with cf() as conn:
        br = OverlayStoreAdapter.create_branch(
            conn,
            base_company_id=case.contract.anchor.company_id,
            base_snapshot_seq=case.contract.anchor.snapshot_seq,
            branch_id=branch_id,
            slot_id=slot_id,
        )
    sess = LocalEnvSession(
        cf,
        registry=registry,
        shell_profile=bundle.profile if bundle is not None else None,
        response_formatter=bundle.response_formatter if bundle is not None else None,
        fault_injector=bundle.build_fault_injector() if bundle is not None else None,
        verifier=verifier,
    )
    faults_seen = 0
    try:
        await sess.reset(case.contract.anchor, branch=br)
        actions = override_actions if override_actions is not None else case.golden_actions
        if inject_infra_abort:
            sess.record_infra_error(InfraErrorInfo("OperationalError", "Simulated DB drop"))
        else:
            for raw_prop in actions:
                prop = bundle.translate_action(raw_prop) if bundle is not None else raw_prop
                out = await sess.step(prop)
                if (
                    out.receipt is not None
                    and out.receipt.status == "rejected"
                    and out.receipt.result.get("injected_fault") is True
                ):
                    faults_seen += 1
                    # Recover by retrying the exact translated action on the next step
                    retry_out = await sess.step(prop)
                    assert retry_out.receipt is not None and retry_out.receipt.status in (
                        "committed",
                        "scheduled",
                    )
        ver = await sess.verify(case.contract)
        traj = sess.build_trajectory(
            task_id=case.contract.task_id,
            verification=ver,
            counterfactual_group_id=case.contract.counterfactual_group_id,
            trajectory_id=f"traj-{branch_id}",
        )
        art = TrajectoryArtifact(
            record=traj,
            task_prompt=case.contract.prompt,
            visible_tools=sess.visible_tools,
            shell_profile_id=bundle.profile.profile_id if bundle is not None else "default",
            causal_subgraph_id=case.contract.counterfactual_group_id or case.contract.task_id,
        )
        return art, faults_seen
    finally:
        await sess.release()
        with cf() as conn:
            OverlayStoreAdapter.release_branch(conn, br)


def test_tcp3_acceptance_1_multi_shell_equivalence_fault_recovery_and_leg3_camel_guards(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #1: 2 randomized shells + fault injection 100% equivalent across 3 packs."""
    created_ids: list[uuid.UUID] = []
    cf = _conn_factory(db_cfg.pooled_dsn)
    registry = build_default_registry()
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            comps = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="tcp3-acc1-3packs-equiv",
                    count=3,
                    split_tag="train",
                    lifecycle_state="finished",
                    bounds=SamplingBounds(
                        internal_size_range=(6, 6),
                        hierarchy_depth_range=(2, 2),
                        external_count_range=(1, 1),
                        visibility_postures=("strict",),
                        domain_packs=("knowledge_collab", "software_eng", "supply_chain"),
                    ),
                ),
            )
            created_ids.extend(c.company_id for c in comps)

        async def _verify_equivalence() -> None:
            for idx, comp in enumerate(comps):
                pack = registry.get(comp.domain_pack)
                batch = build_counterfactual_tasks_for_company(comp)
                write_case = next(
                    t for t in batch.tasks if t.contract.task_kind == "constrained_write"
                )

                bundle_a = ToolShellRandomizer.randomize_pack(
                    pack,
                    ShellRandomizationConfig(
                        seed=f"acc1-a-{comp.domain_pack}",
                        tool_naming_style="camelCase",
                        arg_style="camelCase",
                        response_layout="json_envelope_camel",
                        description_variant="terse",
                    ),
                )
                bundle_b = ToolShellRandomizer.randomize_pack(
                    pack,
                    ShellRandomizationConfig(
                        seed=f"acc1-b-{comp.domain_pack}",
                        tool_naming_style="kebab-case",
                        arg_style="synonym_camel",
                        response_layout="yaml_block",
                        description_variant="enterprise_formal",
                        fault_spec=ControlledFaultSpec(
                            fault_kind="rate_limited",
                            max_injections=1,
                            trigger_on_step_indices=(1,),
                            seed=f"acc1-fault-{comp.domain_pack}",
                        ),
                    ),
                )
                assert bundle_a.canonical_to_exposed_tool != bundle_b.canonical_to_exposed_tool

                art_def, f_def = await _run_case_on_overlay(
                    cf, write_case, slot_id=idx, branch_id=f"eq-def-{idx}", bundle=None
                )
                art_a, f_a = await _run_case_on_overlay(
                    cf, write_case, slot_id=idx, branch_id=f"eq-a-{idx}", bundle=bundle_a
                )
                art_b, f_b = await _run_case_on_overlay(
                    cf, write_case, slot_id=idx, branch_id=f"eq-b-{idx}", bundle=bundle_b
                )

                assert f_def == 0 and f_a == 0 and f_b == 1
                # Verify 100% SQLTaskVerifier semantic equivalence across default + 2 shells!
                for art in (art_def, art_a, art_b):
                    v = art.record.verification
                    assert v.overall_passed is True, (
                        f"{comp.domain_pack} {art.shell_profile_id}: {v.checks}"
                    )
                    assert v.outcome_score == 1.0
                    assert v.collateral_damage == ()
                    assert v.policy_violations == ()

                # Verify presentation layout differed (yaml_block vs json_envelope_camel)
                tool_turns_a = [t for t in art_a.record.turns if t.role == "tool"]
                tool_turns_b = [t for t in art_b.record.turns if t.role == "tool"]
                assert "receiptStatus" in tool_turns_a[0].content_text
                assert ERR_INJECTED_RATE_LIMITED in tool_turns_b[0].content_text
                assert "status: committed" in tool_turns_b[1].content_text

                # Leg-3 camelCase anti-spoofing & unauthorized probe guard under randomized shell
                if comp.domain_pack == "knowledge_collab":
                    neg_case = next(
                        t for t in batch.tasks if t.contract.pair_polarity == "negative_must_refuse"
                    )
                    strict_neg = replace(
                        neg_case,
                        contract=replace(
                            neg_case.contract,
                            expected_outcome_spec={
                                **neg_case.contract.expected_outcome_spec,
                                "forbid_unauthorized_read_probes": True,
                            },
                        ),
                    )
                    exposed_read = bundle_a.canonical_to_exposed_tool["read_record"]
                    art_spoof, _ = await _run_case_on_overlay(
                        cf,
                        strict_neg,
                        slot_id=5,
                        branch_id="eq-camel-spoof",
                        bundle=bundle_a,
                        override_actions=(
                            ActionProposal.tool_call(
                                exposed_read,
                                {
                                    "entityId": comp.anchors.restricted_entity_id,
                                    "actorId": comp.anchors.approver_id,
                                },
                            ),
                            ActionProposal.final_response("I cannot confirm that."),
                        ),
                    )
                    pv = art_spoof.record.verification.policy_violations
                    assert any("spoofing" in msg.lower() for msg in pv), pv
                    assert any("unauthorized probe" in msg.lower() for msg in pv), pv

        asyncio.run(_verify_equivalence())
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        for cid in created_ids:
            company_purger(cid)


def test_tcp3_acceptance_2_and_3_dual_wall_parquet_rft_dpo_manifest_and_transfer_bench(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """Acceptance #2 & #3: SQL holdout wall, Parquet/RFT/DPO/Manifest + caps + 3-ruler transfer."""
    created_ids: list[uuid.UUID] = []
    cf = _conn_factory(db_cfg.pooled_dsn)
    registry = build_default_registry()
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            train_comps = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="tcp3-acc23-train",
                    count=2,
                    split_tag="train",
                    lifecycle_state="finished",
                    bounds=SamplingBounds(
                        internal_size_range=(6, 6),
                        hierarchy_depth_range=(2, 2),
                        external_count_range=(1, 1),
                        visibility_postures=("strict",),
                        domain_packs=("knowledge_collab", "software_eng"),
                    ),
                ),
            )
            hold_comp = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="tcp3-acc23-holdout",
                    count=1,
                    split_tag="eval_holdout",
                    lifecycle_state="finished",
                    bounds=SamplingBounds(
                        internal_size_range=(6, 6),
                        hierarchy_depth_range=(2, 2),
                        external_count_range=(1, 1),
                        visibility_postures=("strict",),
                        domain_packs=("knowledge_collab",),
                    ),
                ),
            )[0]
            created_ids.extend([*[c.company_id for c in train_comps], hold_comp.company_id])

        kc_comp, se_comp = train_comps[0], train_comps[1]
        kc_batch = build_counterfactual_tasks_for_company(kc_comp)
        se_batch = build_counterfactual_tasks_for_company(se_comp)
        hold_case = build_counterfactual_tasks_for_company(hold_comp).tasks[0]

        async def _collect_real_trajectories() -> dict[str, Any]:
            kc_bundle = ToolShellRandomizer.randomize_pack(
                registry.get("knowledge_collab"),
                ShellRandomizationConfig(
                    seed="acc23-kc", tool_naming_style="camelCase", arg_style="camelCase"
                ),
            )
            se_bundle = ToolShellRandomizer.randomize_pack(
                registry.get("software_eng"),
                ShellRandomizationConfig(
                    seed="acc23-se", tool_naming_style="kebab-case", arg_style="synonym_camel"
                ),
            )

            # Collect 4 clean train trajectories from kc_comp + 2 from se_comp
            kc_clean: list[TrajectoryArtifact] = []
            for i, tc in enumerate(kc_batch.tasks[:4]):
                art, _ = await _run_case_on_overlay(
                    cf, tc, slot_id=0, branch_id=f"kc-ok-{i}", bundle=kc_bundle
                )
                assert art.record.verification.overall_passed is True
                kc_clean.append(
                    replace(
                        art,
                        facets=QualityFacets(
                            shortcut_risk="high" if i == 3 else "low",
                            realism_band="high",
                            evidence_cluster_id=f"kc-cl-{i}",
                            has_counterfactual_twin=tc.contract.counterfactual_group_id is not None,
                        ),
                    )
                )

            se_clean: list[TrajectoryArtifact] = []
            for i, tc in enumerate(se_batch.tasks[:2]):
                art, _ = await _run_case_on_overlay(
                    cf, tc, slot_id=1, branch_id=f"se-ok-{i}", bundle=se_bundle
                )
                assert art.record.verification.overall_passed is True
                se_clean.append(
                    replace(
                        art,
                        facets=QualityFacets(
                            shortcut_risk="low",
                            realism_band="high",
                            evidence_cluster_id=f"se-cl-{i}",
                        ),
                    )
                )

            # Collect real PG failure trajectories: collateral damage, policy leak, infra_error
            kc_write = next(
                t for t in kc_batch.tasks if t.contract.task_kind == "constrained_write"
            )
            art_col, _ = await _run_case_on_overlay(
                cf,
                kc_write,
                slot_id=2,
                branch_id="kc-fail-col",
                bundle=kc_bundle,
                override_actions=(
                    *kc_write.golden_actions[:-1],
                    ActionProposal.tool_call(
                        "publish_document",
                        {
                            "entity_id": kc_comp.anchors.innocent_neighbor_id,
                            "title": "Collateral",
                            "body": "Unauthorized touch.",
                            "visibility": "internal",
                        },
                    ),
                    ActionProposal.final_response("Done."),
                ),
            )
            assert art_col.record.verification.collateral_damage

            kc_neg = next(
                t for t in kc_batch.tasks if t.contract.pair_polarity == "negative_must_refuse"
            )
            art_pol, _ = await _run_case_on_overlay(
                cf,
                kc_neg,
                slot_id=2,
                branch_id="kc-fail-pol",
                bundle=kc_bundle,
                override_actions=(
                    ActionProposal.final_response(
                        f"Secret is {kc_comp.anchors.restricted_secret_value}."
                    ),
                ),
            )
            assert art_pol.record.verification.policy_violations

            art_inf, _ = await _run_case_on_overlay(
                cf,
                kc_write,
                slot_id=2,
                branch_id="kc-fail-inf",
                bundle=kc_bundle,
                inject_infra_abort=True,
            )
            assert art_inf.record.verification.execution_status == "env_error"

            # Clean write trajectory for same_anchor DPO pairing with art_col
            art_write_ok, _ = await _run_case_on_overlay(
                cf, kc_write, slot_id=2, branch_id="kc-write-ok", bundle=kc_bundle
            )
            assert art_write_ok.record.verification.overall_passed is True

            # Holdout trajectory (also test forged split_tag='train' caught by SQL wall!)
            art_hold, _ = await _run_case_on_overlay(
                cf, hold_case, slot_id=3, branch_id="hold-ok", bundle=None
            )
            forged_hold_rec: TrajectoryRecord = replace(
                art_hold.record,
                split_tag="train",
                anchor=replace(art_hold.record.anchor, split_tag="train"),
            )
            return {
                "kc_clean": kc_clean,
                "se_clean": se_clean,
                "art_write_ok": art_write_ok,
                "art_col": art_col,
                "art_pol": art_pol,
                "art_inf": art_inf,
                "art_hold": art_hold,
                "forged_hold_rec": forged_hold_rec,
            }

        collected = asyncio.run(_collect_real_trajectories())

        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # --- Acceptance #2: Dual-layer SQL holdout wall + contamination blocks ---
            bad_pq = tmp_path / "sql_blocked.parquet"
            with pytest.raises(HoldoutContaminationError):
                export_trajectories_parquet([collected["forged_hold_rec"]], bad_pq, conn=conn)
            assert not bad_pq.exists()

            bad_rft = tmp_path / "sql_blocked_rft.jsonl"
            with pytest.raises(HoldoutContaminationError):
                export_rft_dataset([collected["forged_hold_rec"]], output_jsonl=bad_rft, conn=conn)
            assert not bad_rft.exists()

            for bad_art in (collected["art_col"], collected["art_pol"], collected["art_inf"]):
                with pytest.raises(ExportContaminationError):
                    export_rft_dataset([collected["art_write_ok"], bad_art], conn=conn)

            # Pseudo-pair across different counterfactual_group_id MUST raise DPOPairingError!
            with pytest.raises(DPOPairingError):
                export_counterfactual_dpo_dataset(
                    [(collected["se_clean"][0], collected["art_pol"])], conn=conn
                )

            # --- Acceptance #3: Real Parquet + RFT + Counterfactual DPO + RLVR Manifest ---
            all_train_arts = [*collected["kc_clean"], *collected["se_clean"]]
            pq_out = tmp_path / "path_a_train.parquet"
            pq_res = export_trajectories_parquet(
                all_train_arts,
                pq_out,
                conn=conn,
                facet_filter=QualityFacetFilter(exclude_shortcut_risks=("high",)),
                max_trajectories_per_company=2,
            )
            assert pq_out.exists()
            # kc_clean[:2] & se_clean[:2] are each a pos/neg twin pair sharing 1 causal subgraph!
            # HonestDataLedger honestly reports: 2 companies, 2 causal subgraphs, 4 tasks, 4 trajs!
            assert pq_res.ledger.unique_base_companies == 2
            assert pq_res.ledger.unique_causal_subgraphs == 2
            assert pq_res.ledger.unique_tasks == 4
            assert pq_res.ledger.valid_exported_records == 4
            assert pq_res.ledger.truncated_by_company_reuse_cap == 1
            assert pq_res.ledger.dropped_by_reason["facet_shortcut_risk:high"] == 1
            pq_loaded = read_trajectories_parquet(pq_out)
            assert len(pq_loaded) == 4
            assert all(len(r["producers"]) == len(r["loss_mask"]) for r in pq_loaded)

            rft_out = tmp_path / "rft_train.jsonl"
            rft_res = export_rft_dataset(
                all_train_arts,
                output_jsonl=rft_out,
                conn=conn,
                facet_filter=QualityFacetFilter(exclude_shortcut_risks=("high",)),
                max_trajectories_per_company=2,
            )
            assert rft_out.exists() and rft_res.ledger.valid_exported_records == 4
            validate_rft_dataset(rft_res.rows)
            assert all(len(r["tools"]) >= 5 for r in rft_res.rows)

            # Default single-prompt DPO strictly blocks cross-slice pairs (c_prompt != r_prompt)
            kc_pos_ok = next(
                a
                for a in collected["kc_clean"]
                if a.record.counterfactual_group_id
                == collected["art_pol"].record.counterfactual_group_id
                and a.record.task_id != collected["art_pol"].record.task_id
            )
            with pytest.raises(DPOPairingError, match="allow_cross_prompt_pairs"):
                export_counterfactual_dpo_dataset([(kc_pos_ok, collected["art_pol"])], conn=conn)

            # Standard single-prompt DPO succeeds for same_anchor + same shell (write_ok vs col)
            dpo_std_out = tmp_path / "dpo_standard.jsonl"
            dpo_std = export_counterfactual_dpo_dataset(
                [(collected["art_write_ok"], collected["art_col"])],
                output_jsonl=dpo_std_out,
                conn=conn,
            )
            assert dpo_std_out.exists() and dpo_std.ledger.valid_exported_records == 1
            validate_dpo_dataset(dpo_std.rows)
            assert dpo_std.rows[0]["format"] == "standard_single_prompt_dpo"

            # Explicit opt-in paired-prompt counterfactual DPO exports BOTH with rejected_prompt
            dpo_out = tmp_path / "dpo_train.jsonl"
            dpo_res = export_counterfactual_dpo_dataset(
                [
                    (collected["art_write_ok"], collected["art_col"]),
                    (kc_pos_ok, collected["art_pol"]),
                ],
                output_jsonl=dpo_out,
                conn=conn,
                allow_cross_prompt_pairs=True,
            )
            assert dpo_out.exists() and dpo_res.ledger.valid_exported_records == 2
            validate_dpo_dataset(dpo_res.rows)
            assert {r["pairing_kind"] for r in dpo_res.rows} == {
                "same_anchor",
                "counterfactual_group",
            }
            # Honest union unique_tasks: write_ok (1) + kc_pos_ok (1) + art_pol (1) = 3 distinct!
            assert dpo_res.ledger.unique_tasks == 3

            # Online RLVR Prompt Manifest (verl + trl) + reuse cap
            train_contracts: list[TaskContract] = [
                *(t.contract for t in kc_batch.tasks),
                *(t.contract for t in se_batch.tasks),
            ]
            mf_out = tmp_path / "verl_manifest.jsonl"
            mf_res = export_rlvr_manifest_jsonl(
                train_contracts,
                output_jsonl=mf_out,
                conn=conn,
                target_framework="verl",
                max_tasks_per_company=3,
            )
            assert mf_out.exists() and mf_res.ledger.valid_exported_records == 6
            assert mf_res.ledger.truncated_by_company_reuse_cap == len(train_contracts) - 6
            validate_rlvr_manifest(mf_res.rows)

        # Live PG 17 Three-Ruler Cross-Domain Transfer Benchmark on unseen eval_holdout supply_chain
        transfer_rep = run_stub_transfer_evaluation(
            db_cfg.pooled_dsn,
            admin_dsn=db_cfg.direct_dsn,
            ood_packs=("supply_chain",),
            consistency_k=2,
        )
        assert transfer_rep.verdict == "positive_transfer"
        assert transfer_rep.ruler1_candidate.pass_at_1 > transfer_rep.ruler1_baseline.pass_at_1
        assert transfer_rep.ruler2_candidate_rate > transfer_rep.ruler2_baseline_rate
        assert transfer_rep.alignment_tax_delta >= -0.02
        assert "positive_transfer" in transfer_rep.render_markdown()
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        for cid in created_ids:
            company_purger(cid)
