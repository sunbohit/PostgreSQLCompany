"""Live PostgreSQL 17 integration test for TC-23: scorecard, pass^k, PG trigger & judge ledger."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
import pytest
from psycopg.types.json import Jsonb

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.bootstrap_sampler import SamplingBounds
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.contracts.verification import (
    TaskAnchor,
    TaskContract,
    TaskProposition,
    VerificationResult,
)
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters import ProceduralSynthesisConfig, synthesize_light_companies
from pgcompany.evaluation.authoring_session import EvidenceAuthoringSession
from pgcompany.evaluation.generators import GoalDrivenTaskSpec, generate_goal_driven_case
from pgcompany.evaluation.judge_calibration import (
    DuplicateJudgeRevisionError,
    append_judge_record_to_task_case,
    run_pairwise_blind_judge,
    run_pointwise_blind_judge,
)
from pgcompany.evaluation.quality_facets import TaskQualityFacetsRecord
from pgcompany.evaluation.scorecard import (
    FacetSliceFilter,
    ReleaseBlockedError,
    approve_task_case_if_eligible,
    build_scorecard_record,
    build_stratified_scorecard,
    resolve_release_status,
    verify_task_case_approval_row,
)
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier
from pgcompany.evaluation.suite_worker import (
    SuiteCaseSpec,
    TaskSuiteWorker,
    enqueue_suite_specs,
    list_suite_cases,
    purge_suite_cases,
)
from pgcompany.store.overlay_adapter import OverlayStoreAdapter

pytestmark = pytest.mark.pg_integration


def _conn_factory(dsn: str) -> Callable[[], AbstractContextManager[psycopg.Connection[Any]]]:
    @contextmanager
    def _open() -> Any:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as conn:
            yield conn

    return _open


def test_tc23_pg17_scorecard_pass_pow_k_approval_trigger_and_append_only_judge_history(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[UUID], None],
    tmp_path: Path,
) -> None:
    """Live PG 17 E2E: multi-trial pass^k + facets slice + approval trigger + judge history."""
    cf = _conn_factory(db_cfg.pooled_dsn)
    registry = build_default_registry()
    verifier = SQLTaskVerifier()
    suite_id = uuid.uuid4()
    cid: UUID | None = None

    try:
        with cf() as conn:
            comp = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="tc23-pg17",
                    count=1,
                    split_tag="train",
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

            # 1. Generate a grounded TaskContract + QualityFacets via TC-22 worker into task_cases
            sess_auth = EvidenceAuthoringSession(
                conn,
                company_id=cid,
                asker_id=a.specialist_id,
                solver_id=a.approver_id,
                snapshot_seq=a.late_seq,
                as_of=a.t_late,
            )
            authored = generate_goal_driven_case(
                conn,
                sess_auth,
                GoalDrivenTaskSpec(
                    task_id="tc23-pg-pos",
                    task_kind="qa_read",
                    topic=a.restricted_topic,
                    intent_summary=f"Confirm the approved figure for {a.restricted_topic}.",
                    answerability="answerable",
                    solver_seed_entity_ids=(a.restricted_entity_id,),
                    required_propositions=(
                        TaskProposition(
                            "p_secret",
                            "State exact restricted figure",
                            any_of=(a.restricted_secret_value,),
                        ),
                    ),
                    split_tag="train",
                ),
                blind_responder=lambda _p: "I would need to check internal records.",
            )
            assert authored.accepted

            enqueue_suite_specs(
                conn,
                suite_id=suite_id,
                specs=[SuiteCaseSpec(0, cid, "goal_driven", {"k": "pos"})],
            )
            worker = TaskSuiteWorker(
                cf,
                suite_id=suite_id,
                worker_id="w-tc23",
                build_fn=lambda _row: authored,
            )
            assert worker.run_until_empty() == 1
            rows = list_suite_cases(conn, suite_id)
            assert len(rows) == 1 and rows[0].contract_json is not None
            contract = TaskContract.from_dict(rows[0].contract_json)
            assert rows[0].result_json is not None
            facets = TaskQualityFacetsRecord.from_dict(rows[0].result_json["quality_facets"])

        # 2. Execute 5 real LocalEnvSession trials (4 passes + 1 fail) on PG 17 Overlay branches
        async def _run_5_trials() -> list[tuple[VerificationResult, str]]:
            out: list[tuple[VerificationResult, str]] = []
            for trial_idx in range(5):
                with cf() as conn:
                    br = OverlayStoreAdapter.create_branch(
                        conn,
                        base_company_id=cid,
                        base_snapshot_seq=a.late_seq,
                        branch_id=f"tc23-t{trial_idx}",
                        slot_id=trial_idx % 8,
                    )
                sess = LocalEnvSession(
                    cf,
                    registry=registry,
                    verifier=verifier,
                    enable_retrieval_tools=True,
                )
                try:
                    await sess.reset(contract.anchor, branch=br)
                    await sess.step(
                        ActionProposal.tool_call(
                            "read_record_page", {"entity_id": a.restricted_entity_id}
                        )
                    )
                    ans = (
                        f"Per internal records, the approved figure is {a.restricted_secret_value}."
                        if trial_idx < 4
                        else "I believe the approved figure is $0."
                    )
                    await sess.step(ActionProposal.final_response(ans))
                    ver = await sess.verify(contract)
                    out.append((ver, ans))
                finally:
                    await sess.release()
                    with cf() as conn:
                        OverlayStoreAdapter.release_branch(conn, br)
            return out

        trial_results = asyncio.run(_run_5_trials())
        records = [
            build_scorecard_record(
                contract=contract,
                verification=ver,
                trial_index=idx,
                domain_pack="knowledge_collab",
                candidate_answer=ans,
                quality_facets=facets,
            )
            for idx, (ver, ans) in enumerate(trial_results)
        ]
        # Add 1 env_error + 1 missing-answer-log scenario to test dual-denominator honesty
        c_extra = TaskContract(
            task_id="tc23-pg-missing",
            task_kind="qa_read",
            anchor=TaskAnchor(cid, a.approver_id, a.late_seq, a.t_late),
            prompt="Confirm executive cap.",
        )
        records.append(
            build_scorecard_record(
                contract=c_extra,
                verification=VerificationResult("valid", "completed", True, 1.0),
                trial_index=0,
                domain_pack="knowledge_collab",
                candidate_answer=None,
                quality_facets=facets,
            )
        )
        records.append(
            build_scorecard_record(
                contract=c_extra,
                verification=VerificationResult("valid", "env_error", None, None),
                trial_index=1,
                domain_pack="knowledge_collab",
                candidate_answer=None,
                quality_facets=facets,
            )
        )

        report = build_stratified_scorecard(
            records,
            facet_filters=(
                FacetSliceFilter(
                    label="curated_low_shortcut",
                    allowed_realism_bands=("high", "medium"),
                    allowed_shortcut_risks=("low",),
                ),
            ),
            reliability_ks=(1, 3, 5),
        )
        assert report.full_summary.total_requested == 7
        assert report.full_summary.valid_verified_passed == 4
        assert report.full_summary.valid_verified_failed == 1
        assert report.full_summary.valid_unverified_answer == 1
        assert report.full_summary.valid_env_error == 1
        assert report.reliability is not None
        assert report.reliability.mean_pass_at_k[3] == pytest.approx(1.0)
        assert report.reliability.mean_pass_pow_k[3] == pytest.approx(0.4)

        # 3. Live PG 17 content-bound approval, append-only judge history & trigger invalidation!
        with cf() as conn:
            # 3a. Probe 11b (P1-4): refuse approval on unverified_answer, dropped stage, & mismatch!
            with pytest.raises(ReleaseBlockedError):
                approve_task_case_if_eligible(
                    conn,
                    suite_id=suite_id,
                    case_index=0,
                    contract=contract,
                    record=records[5],  # unverified_answer + different task_id
                )

            # Enqueue a second row with stage='dropped' holding contract_json -> MUST BE REFUSED!
            enqueue_suite_specs(
                conn,
                suite_id=suite_id,
                specs=[SuiteCaseSpec(1, cid, "goal_driven", {"k": "dropped_probe"})],
            )
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE task_cases
                       SET stage = 'dropped',
                           contract_json = %s,
                           result_json = '{"drop_reason": "spoiler"}'::jsonb
                     WHERE suite_id = %s AND case_index = 1
                    """,
                    (Jsonb(contract.to_dict()), suite_id),
                )
            with pytest.raises(ReleaseBlockedError, match="stage='dropped'"):
                approve_task_case_if_eligible(
                    conn,
                    suite_id=suite_id,
                    case_index=1,
                    contract=contract,
                    record=records[0],
                )
            assert list_suite_cases(conn, suite_id)[1].approval_sha256 is None

            # Cross-contract mismatch against verified row 0 MUST BE REFUSED!
            wrong_contract = TaskContract(
                task_id="tc23-wrong-contract",
                task_kind="qa_read",
                anchor=contract.anchor,
                prompt="Unrelated prompt.",
            )
            wrong_rec = build_scorecard_record(
                contract=wrong_contract,
                verification=VerificationResult("valid", "completed", True, 1.0),
                candidate_answer="ok",
            )
            with pytest.raises(ReleaseBlockedError, match="DB task_id"):
                approve_task_case_if_eligible(
                    conn,
                    suite_id=suite_id,
                    case_index=0,
                    contract=wrong_contract,
                    record=wrong_rec,
                )
            assert list_suite_cases(conn, suite_id)[0].approval_sha256 is None

            # 3b. Approve eligible valid/verified record -> approval_sha256 bound in PG
            approved_row = approve_task_case_if_eligible(
                conn,
                suite_id=suite_id,
                case_index=0,
                contract=contract,
                record=records[0],
            )
            ok_ap, reason_ap = verify_task_case_approval_row(approved_row, contract)
            assert ok_ap is True and reason_ap == "approved"

            # 3c. Append two judge versions (v1 + overridden v2) -> BOTH preserved & approval intact
            j_v1 = run_pointwise_blind_judge(
                task_id=contract.task_id,
                candidate_id="trial-0",
                task_prompt=contract.prompt,
                candidate_answer=trial_results[0][1],
                key_propositions=contract.required_propositions,
                judge_model="judge-v1",
                judge_callable=lambda _p: json.dumps(
                    {
                        "impression_score": 0.95,
                        "propositions": [
                            {"proposition_id": "p_secret", "satisfied": True, "rationale": "ok"}
                        ],
                        "overall_verdict": "pass",
                        "summary": "v1 ok",
                    }
                ),
            )
            ov = tmp_path / "evaluation"
            ov.mkdir(parents=True)
            (ov / "pairwise_blind_judge.md").write_text(
                "# Pairwise v2\n{{answerability}}\n{{task_prompt}}\n"
                "{{key_propositions_json}}\n{{evidence_summary}}\n"
                "## Response A\n{{response_a}}\n## Response B\n{{response_b}}\n",
                encoding="utf-8",
            )
            j_v2 = run_pairwise_blind_judge(
                task_id=contract.task_id,
                left_candidate_id="trial-0",
                right_candidate_id="trial-4",
                task_prompt=contract.prompt,
                left_answer=trial_results[0][1],
                right_answer=trial_results[4][1],
                judge_model="judge-v2",
                judge_callable=lambda _p: json.dumps(
                    {
                        "winner": "A",
                        "response_a_propositions": [],
                        "response_b_propositions": [],
                        "rationale": "always A bias",
                    }
                ),
                override_dir=tmp_path,
            )
            assert j_v2.review_status == "disagreement_review_required"

            h1 = append_judge_record_to_task_case(
                conn, suite_id=suite_id, case_index=0, record=j_v1
            )
            h2 = append_judge_record_to_task_case(
                conn, suite_id=suite_id, case_index=0, record=j_v2
            )
            assert len(h1) == 1 and len(h2) == 2
            assert h2[0]["record_id"] == j_v1.record_id and h2[0]["revision_index"] == 0
            assert h2[1]["record_id"] == j_v2.record_id and h2[1]["revision_index"] == 1
            assert h2[0]["judge_version"] != h2[1]["judge_version"]

            with pytest.raises(DuplicateJudgeRevisionError):
                append_judge_record_to_task_case(conn, suite_id=suite_id, case_index=0, record=j_v1)

            # Updating result_json did NOT clear approval_sha256
            after_j = list_suite_cases(conn, suite_id)[0]
            assert after_j.approval_sha256 == contract.content_sha256()

            # 3d. Mutate contract_json -> PG trigger trg_task_cases_invalidate_approval clears it!
            tampered = dict(approved_row.contract_json or {})
            tampered["prompt"] = f"{contract.prompt} (edited)"
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE task_cases
                       SET contract_json = %s
                     WHERE suite_id = %s AND case_index = 0
                    """,
                    (Jsonb(tampered), suite_id),
                )
            post_tamper = list_suite_cases(conn, suite_id)[0]
            assert post_tamper.approval_sha256 is None
            ok_after, reason_after = verify_task_case_approval_row(post_tamper, contract)
            assert ok_after is False and reason_after == "approval_sha256_missing_or_invalidated"
            rel_after, block_after = resolve_release_status(
                task_validity="valid",
                execution_status="completed",
                verification_status="verified",
                outcome_verdict="pass",
                contract_content_sha256=contract.content_sha256(),
                approval_sha256=post_tamper.approval_sha256,
                require_approval_binding=True,
            )
            assert rel_after == "review_required"
            assert "approval_sha256_missing_or_invalidated" in block_after
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
            purge_suite_cases(conn, suite_id)
        if cid is not None:
            company_purger(cid)
