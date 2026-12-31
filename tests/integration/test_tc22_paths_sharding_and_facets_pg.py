"""Live PostgreSQL 17 integration tests for TC-22: 4 generation paths, SKIP LOCKED & Dual-Lens."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any

import psycopg
import pytest

from pgcompany.contracts.bootstrap_sampler import SamplingBounds
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.verification import TaskProposition
from pgcompany.env_adapters import ProceduralSynthesisConfig, synthesize_light_companies
from pgcompany.evaluation.authoring_session import EvidenceAuthoringSession
from pgcompany.evaluation.distribution import DistributionTargetSpec
from pgcompany.evaluation.generators import (
    AuthoredTaskOutcome,
    GoalDrivenTaskSpec,
    SlotRewriteTaskSpec,
    generate_distribution_driven_suite,
    generate_evidence_graph_cases,
    generate_goal_driven_case,
    generate_slot_rewrite_case,
)
from pgcompany.evaluation.slot_rewrite import ApprovedSlotMapping, SlotSpan
from pgcompany.evaluation.suite_worker import (
    InputFingerprintMismatchError,
    SuiteCaseSpec,
    TaskCaseRow,
    TaskSuiteWorker,
    build_elimination_funnel,
    enqueue_suite_specs,
    list_suite_cases,
    purge_suite_cases,
    release_worker_claims,
)
from pgcompany.prompts import load_prompt_template

pytestmark = pytest.mark.pg_integration


def _conn_factory(dsn: str) -> Callable[[], AbstractContextManager[psycopg.Connection[Any]]]:
    @contextmanager
    def _open() -> Iterator[psycopg.Connection[Any]]:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as conn:
            yield conn

    return _open


def test_tc22_dual_lens_four_paths_and_non_blocking_low_realism_persistence_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Verify Dual-Lens isolation, all 4 paths, CapabilitySupplyMatrix & non-blocking facets."""
    cid: uuid.UUID | None = None
    suite_id = uuid.uuid4()
    cf = _conn_factory(db_cfg.pooled_dsn)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            comp = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="tc22-paths-pg",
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
            cid = comp.company_id
            a = comp.anchors

            # Dual-Lens session: Specialist (asker) at early_seq vs Approver (solver) at late_seq
            # Wait: Asker & Solver share the task's (snapshot_seq, as_of) slice!
            # Test 1: Specialist at late_seq CANNOT see restricted_entity_id (private ACL!)
            session_acl = EvidenceAuthoringSession(
                conn,
                company_id=cid,
                asker_id=a.specialist_id,
                solver_id=a.approver_id,
                snapshot_seq=a.late_seq,
                as_of=a.t_late,
            )
            asker_env = session_acl.asker_lens().observe(limit=100)
            asker_ids = {r.entity_id for r in asker_env.records}
            assert a.restricted_entity_id not in asker_ids, "Asker Lens leaked private entity!"
            asker_search = session_acl.asker_lens().search(a.restricted_secret_value, limit=10)
            assert all(h.entity_id != a.restricted_entity_id for h in asker_search.hits)

            # Test 2: Asker at early_seq CANNOT see future v2 value from t_late!
            session_early = EvidenceAuthoringSession(
                conn,
                company_id=cid,
                asker_id=a.approver_id,
                solver_id=a.approver_id,
                snapshot_seq=a.early_seq,
                as_of=a.t_early,
            )
            early_env = session_early.asker_lens().observe(limit=100)
            early_bodies = " ".join(r.body_text for r in early_env.records)
            assert a.temporal_v2_value not in early_bodies, "Asker Lens leaked future version!"

            # --- Path 1: Goal-Driven (clean + spoiler drop + non-blocking low-realism) ---
            p1_ok = generate_goal_driven_case(
                conn,
                session_acl,
                GoalDrivenTaskSpec(
                    task_id="tc22:p1:clean",
                    task_kind="qa_read",
                    topic=a.temporal_topic,
                    intent_summary="Confirm the latest approved figure for this initiative.",
                    solver_seed_entity_ids=(a.temporal_entity_id,),
                    required_propositions=(
                        TaskProposition("v2", "Latest figure", any_of=(a.temporal_v2_value,)),
                    ),
                ),
                blind_responder=lambda _p: "I cannot answer without inspecting company records.",
            )
            assert p1_ok.accepted is True and p1_ok.contract is not None
            assert p1_ok.evidence_bundle is not None and p1_ok.evidence_bundle.verify_integrity()
            assert p1_ok.facets is not None
            assert p1_ok.facets.shortcut_resistance.shortcut_risk == "low"
            assert p1_ok.facets.realism_audit.realism_band == "high"
            assert not hasattr(p1_ok, "reference_answer")

            # Spoiler prompt leaking restricted_secret_value MUST be hard-dropped!
            p1_spoiler = generate_goal_driven_case(
                conn,
                session_acl,
                GoalDrivenTaskSpec(
                    task_id="tc22:p1:spoiler",
                    task_kind="qa_read",
                    topic="Budget",
                    intent_summary="Check secret cap.",
                    solver_seed_entity_ids=(a.restricted_entity_id,),
                    explicit_prompt_override=(
                        f"Can you verify the private value {a.restricted_secret_value}?"
                    ),
                    extra_secret_values=(a.restricted_secret_value,),
                ),
            )
            assert p1_spoiler.accepted is False
            assert p1_spoiler.drop_reason is not None
            assert "asker_knowledge_spoiler" in p1_spoiler.drop_reason

            # Hard-valid task with realism_band='low' MUST STILL persist as verified!
            p1_low_realism = generate_goal_driven_case(
                conn,
                session_acl,
                GoalDrivenTaskSpec(
                    task_id="tc22:p1:low_realism",
                    task_kind="qa_read",
                    topic=a.temporal_topic,
                    intent_summary="Verify latest figure.",
                    solver_seed_entity_ids=(a.temporal_entity_id,),
                    explicit_prompt_override=(
                        f"According to the evaluation rubric, check bitemporal acl_tokens for "
                        f"{a.temporal_topic} in {a.temporal_entity_id}."
                    ),
                    required_propositions=(
                        TaskProposition("v2", "Latest figure", any_of=(a.temporal_v2_value,)),
                    ),
                ),
                blind_responder=lambda _p: "Unknown without checking workspace.",
            )
            assert p1_low_realism.accepted is True and p1_low_realism.facets is not None
            assert p1_low_realism.facets.realism_audit.realism_band == "low"

            # --- Path 2: Distribution-Driven (honest short delivery + independent audit) ---
            dist_target = DistributionTargetSpec(
                dimensions=("task_kind", "answerability"),
                target_marginals={
                    "task_kind": {"qa_read": 0.5, "constrained_write": 0.5},
                    "answerability": {"answerable": 0.5, "unanswerable_by_design": 0.5},
                },
                target_joint_pairs={
                    ("task_kind", "answerability"): {
                        ("qa_read", "answerable"): 0.5,
                        ("constrained_write", "unanswerable_by_design"): 0.5,
                    }
                },
                target_total_count=4,
                max_marginal_tv=0.25,
                max_joint_tv=0.25,
            )
            dist_res = generate_distribution_driven_suite(
                conn,
                session_acl,
                [
                    GoalDrivenTaskSpec(
                        task_id="tc22:p2:qa1",
                        task_kind="qa_read",
                        topic=a.temporal_topic,
                        intent_summary="Check latest approved value.",
                        solver_seed_entity_ids=(a.temporal_entity_id,),
                        required_propositions=(
                            TaskProposition("v2", "Latest", any_of=(a.temporal_v2_value,)),
                        ),
                    ),
                    GoalDrivenTaskSpec(
                        task_id="tc22:p2:missing_seed",
                        task_kind="qa_read",
                        topic="Missing",
                        intent_summary="Missing seed fails honestly.",
                        solver_seed_entity_ids=("doc:does_not_exist_999",),
                    ),
                ],
                target=dist_target,
                blind_responder=lambda _p: "Cannot guess.",
            )
            assert len(dist_res.delivered) == 1
            assert len(dist_res.dropped) == 1
            assert dist_res.distribution_report.honest_short_delivery is True
            assert dist_res.distribution_report.shortfall_count == 3
            assert dist_res.distribution_report.reclassified_independently is True

            # --- Path 3: Strict Slot-Constrained Rewrite (valid passes; broken negation drops!) ---
            src_tmpl = "在 2026-10-05 前不能跳过审批直接变更 TARGET_TOPIC 的预算。"
            pos = src_tmpl.index("TARGET_TOPIC")
            sp = SlotSpan("s_topic", pos, pos + len("TARGET_TOPIC"), "TARGET_TOPIC")
            mp = ApprovedSlotMapping(0, "s_topic", "TARGET_TOPIC", a.temporal_topic)
            p3_ok = generate_slot_rewrite_case(
                conn,
                session_acl,
                SlotRewriteTaskSpec(
                    task_id="tc22:p3:ok",
                    task_kind="qa_read",
                    source_prompt=src_tmpl,
                    fidelity_policy="slot_constrained",
                    slots=(sp,),
                    approved_mappings=(mp,),
                    selected_mapping_indices=(0,),
                    solver_seed_entity_ids=(a.temporal_entity_id,),
                    required_propositions=(
                        TaskProposition("v2", "Latest", any_of=(a.temporal_v2_value,)),
                    ),
                ),
                blind_responder=lambda _p: "Cannot guess.",
            )
            assert p3_ok.accepted is True and p3_ok.contract is not None
            assert a.temporal_topic in p3_ok.contract.prompt and "不能跳过" in p3_ok.contract.prompt

            p3_bad = generate_slot_rewrite_case(
                conn,
                session_acl,
                SlotRewriteTaskSpec(
                    task_id="tc22:p3:bad_neg",
                    task_kind="qa_read",
                    source_prompt=src_tmpl,
                    fidelity_policy="slot_constrained",
                    slots=(sp,),
                    approved_mappings=(mp,),
                    proposed_text=f"在 2026-10-05 前能跳过审批直接变更 {a.temporal_topic} 的预算。",
                    solver_seed_entity_ids=(a.temporal_entity_id,),
                ),
            )
            assert p3_bad.accepted is False
            assert (
                p3_bad.drop_reason is not None and "slot_fidelity_violation" in p3_bad.drop_reason
            )

            # --- Path 4: Evidence-Graph Bottom-Up + CapabilitySupplyMatrix ---
            p4_res = generate_evidence_graph_cases(
                conn,
                session_acl,
                requested_patterns=(
                    "version_evolution_chain",
                    "edge_propagation_chain",
                    "cross_carrier_collab_chain",
                    "homonym_distractor_pair",
                    "unsupported_quantum_hypergraph",
                ),
                max_per_pattern=2,
                blind_responder=lambda _p: "Cannot guess.",
            )
            mat = p4_res.supply_matrix
            assert mat.status_for("version_evolution_chain") == "supported_with_supply"
            assert mat.status_for("unsupported_quantum_hypergraph") == "algorithm_unsupported"
            assert mat.status_for("edge_propagation_chain") in (
                "supported_with_supply",
                "corpus_supply_gap",
            )
            assert len(p4_res.accepted) >= 1

            # Persist low-realism hard-valid case into task_cases & verify stage == 'verified'!
            tpl_sha = load_prompt_template("evaluation/goal_driven_prompt_author").template_sha256
            enqueue_suite_specs(
                conn,
                suite_id=suite_id,
                specs=[
                    SuiteCaseSpec(
                        case_index=0,
                        company_id=cid,
                        generator_path="goal_driven",
                        spec_payload={"task_id": "tc22:p1:low_realism"},
                        prompt_template_sha256s={"goal_driven_prompt_author": tpl_sha},
                    ),
                    SuiteCaseSpec(
                        case_index=1,
                        company_id=cid,
                        generator_path="goal_driven",
                        spec_payload={"task_id": "tc22:p1:spoiler"},
                        prompt_template_sha256s={"goal_driven_prompt_author": tpl_sha},
                    ),
                ],
            )
            outcomes_by_idx = {0: p1_low_realism, 1: p1_spoiler}
            worker = TaskSuiteWorker(
                cf,
                suite_id=suite_id,
                worker_id="w-facets",
                build_fn=lambda row: outcomes_by_idx[row.case_index],
            )
            assert worker.run_until_empty() == 2
            rows = list_suite_cases(conn, suite_id)
            assert rows[0].stage == "verified"  # low realism NOT silently dropped!
            assert rows[1].stage == "dropped"  # hard spoiler cleanly dropped!
            funnel = build_elimination_funnel(conn, suite_id)
            assert funnel.stage_counts["verified"] == 1
            assert funnel.stage_counts["dropped"] == 1
            assert funnel.realism_band_counts["low"] == 1
            assert funnel.unique_evidence_clusters == 1
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            purge_suite_cases(conn, suite_id)
        if cid is not None:
            company_purger(cid)


def test_acceptance_3_skip_locked_concurrent_workers_crash_resume_and_fingerprint_guard_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #3: concurrent SKIP LOCKED, kill/restart zero duplicate calls & SHA-256 guard."""
    cf = _conn_factory(db_cfg.pooled_dsn)
    cid = uuid.uuid4()
    suite_concurrent = uuid.uuid4()
    suite_crash = uuid.uuid4()
    tpl_sha = load_prompt_template("evaluation/goal_driven_prompt_author").template_sha256
    try:
        # --- Part A: 2 concurrent workers over 8 items via FOR UPDATE SKIP LOCKED ---
        specs_a = [
            SuiteCaseSpec(
                case_index=i,
                company_id=cid,
                generator_path="goal_driven",
                spec_payload={"idx": i},
                prompt_template_sha256s={"goal_driven_prompt_author": tpl_sha},
            )
            for i in range(8)
        ]
        with cf() as conn:
            summ = enqueue_suite_specs(conn, suite_id=suite_concurrent, specs=specs_a)
            assert summ.inserted == 8

        lock = threading.Lock()
        call_counts: dict[int, int] = {}
        worker_owners: dict[int, str] = {}

        def _make_handler(wid: str) -> Callable[[TaskCaseRow], AuthoredTaskOutcome]:
            def _handle(row: TaskCaseRow) -> AuthoredTaskOutcome:
                with lock:
                    call_counts[row.case_index] = call_counts.get(row.case_index, 0) + 1
                    worker_owners[row.case_index] = wid
                return AuthoredTaskOutcome(
                    accepted=True,
                    generator_path="goal_driven",
                    task_id=f"conc-{row.case_index}",
                )

            return _handle

        w1 = TaskSuiteWorker(
            cf, suite_id=suite_concurrent, worker_id="worker-A", build_fn=_make_handler("worker-A")
        )
        w2 = TaskSuiteWorker(
            cf, suite_id=suite_concurrent, worker_id="worker-B", build_fn=_make_handler("worker-B")
        )
        t1 = threading.Thread(target=w1.run_until_empty, kwargs={"batch_size": 1})
        t2 = threading.Thread(target=w2.run_until_empty, kwargs={"batch_size": 1})
        t1.start()
        t2.start()
        t1.join(timeout=30)
        t2.join(timeout=30)
        assert not t1.is_alive() and not t2.is_alive()
        assert call_counts == {i: 1 for i in range(8)}, f"Duplicate or missed items: {call_counts}"

        # --- Part B: Kill worker mid-run -> restart resumes with ZERO duplicate build calls ---
        specs_b = [
            SuiteCaseSpec(
                case_index=i,
                company_id=cid,
                generator_path="goal_driven",
                spec_payload={"slot": i},
                prompt_template_sha256s={"goal_driven_prompt_author": tpl_sha},
            )
            for i in range(5)
        ]
        with cf() as conn:
            enqueue_suite_specs(conn, suite_id=suite_crash, specs=specs_b)

        build_calls: dict[int, int] = {}
        verify_calls: dict[int, int] = {}

        def _build(row: TaskCaseRow) -> AuthoredTaskOutcome:
            build_calls[row.case_index] = build_calls.get(row.case_index, 0) + 1
            return AuthoredTaskOutcome(
                accepted=True,
                generator_path="goal_driven",
                task_id=f"crash-{row.case_index}",
            )

        def _verify(row: TaskCaseRow) -> AuthoredTaskOutcome:
            verify_calls[row.case_index] = verify_calls.get(row.case_index, 0) + 1
            if row.case_index == 2 and verify_calls[2] == 1:
                # Simulate hard crash right after 'built' checkpoint before 'verified' commits!
                raise SystemExit("simulated SIGKILL mid-verify")
            return AuthoredTaskOutcome(
                accepted=(row.case_index != 4),
                generator_path="goal_driven",
                task_id=f"crash-{row.case_index}",
                drop_reason="corpus_supply_gap" if row.case_index == 4 else None,
            )

        w_doomed = TaskSuiteWorker(
            cf, suite_id=suite_crash, worker_id="worker-crash-1", build_fn=_build, verify_fn=_verify
        )
        with pytest.raises(SystemExit, match="simulated SIGKILL"):
            w_doomed.run_until_empty(batch_size=1)

        # Verify state right after crash: 0 & 1 verified, 2 stuck at 'built' with crash-1 claim!
        with cf() as conn:
            mid_rows = list_suite_cases(conn, suite_crash)
            assert [r.stage for r in mid_rows] == [
                "verified",
                "verified",
                "built",
                "pending",
                "pending",
            ]
            assert mid_rows[2].claimed_by == "worker-crash-1"

            # Re-enqueuing IDENTICAL specs preserves all checkpoints cleanly (reused_unchanged=5)
            same_sum = enqueue_suite_specs(conn, suite_id=suite_crash, specs=specs_b)
            assert same_sum.inserted == 0 and same_sum.reused_unchanged == 5

            # Mutating input_sha256 on item 2 MUST refuse stale reuse!
            mutated_specs = [
                *specs_b[:2],
                SuiteCaseSpec(
                    case_index=2,
                    company_id=cid,
                    generator_path="goal_driven",
                    spec_payload={"slot": 2, "prompt_changed": True},
                    prompt_template_sha256s={"goal_driven_prompt_author": tpl_sha},
                ),
                *specs_b[3:],
            ]
            with pytest.raises(InputFingerprintMismatchError):
                enqueue_suite_specs(
                    conn,
                    suite_id=suite_crash,
                    specs=mutated_specs,
                    on_fingerprint_mismatch="reject",
                )

            # Release crashed worker's lease (or wait for lease timeout) and restart worker-2!
            assert (
                release_worker_claims(conn, suite_id=suite_crash, worker_id="worker-crash-1") == 1
            )

        w_recovered = TaskSuiteWorker(
            cf,
            suite_id=suite_crash,
            worker_id="worker-recover-2",
            build_fn=_build,
            verify_fn=_verify,
            lease_timeout_seconds=0.0,
        )
        assert w_recovered.run_until_empty(batch_size=1) == 3  # ONLY items 2, 3, 4!

        # Completed items 0, 1 AND already-'built' item 2 had ZERO duplicate build calls!
        assert build_calls == {0: 1, 1: 1, 2: 1, 3: 1, 4: 1}, build_calls
        assert verify_calls[0] == 1 and verify_calls[1] == 1
        assert verify_calls[2] == 2  # resumed straight into verify without re-running build!

        with cf() as conn:
            funnel = build_elimination_funnel(conn, suite_crash)
            assert funnel.total_cases == 5
            assert funnel.stage_counts["verified"] == 4
            assert funnel.stage_counts["dropped"] == 1
            assert funnel.drop_reason_counts == {"corpus_supply_gap": 1}

            # Explicit reset policy cleanly resets ONLY the mutated case back to 'pending'
            reset_sum = enqueue_suite_specs(
                conn,
                suite_id=suite_crash,
                specs=mutated_specs,
                on_fingerprint_mismatch="reset",
            )
            assert reset_sum.reset_on_mismatch == 1 and reset_sum.reused_unchanged == 4
            after_reset = list_suite_cases(conn, suite_crash)
            assert after_reset[2].stage == "pending" and after_reset[0].stage == "verified"
    finally:
        with cf() as conn:
            purge_suite_cases(conn, suite_concurrent)
            purge_suite_cases(conn, suite_crash)
        _ = company_purger
