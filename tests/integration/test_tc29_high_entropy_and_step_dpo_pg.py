"""Live PG 17 acceptance tests for TC-29: rlvr_high_entropy, hygiene, eval sanitizer & Step-DPO."""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any

import psycopg
import pytest

from pgcompany.agents.llm_adapter import render_observation_prompt
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.evidence import (
    EvidenceBundle,
    EvidenceExcerpt,
    EvidenceRecord,
    ReadCoverage,
    ScopeCompletenessReceipt,
)
from pgcompany.contracts.hashing import canonical_json_bytes
from pgcompany.contracts.kernel import EntityWrite, EventSpec, KernelCommand, ObligationWrite
from pgcompany.contracts.retrieval import CharSpan
from pgcompany.contracts.sanitization import find_control_tokens_in_payload
from pgcompany.contracts.tools import ToolCallRequest
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters import (
    OverlayStoreAdapter,
    PrefixReplayForkSpec,
    ProceduralSynthesisConfig,
    build_canonical_step_dpo_fork_specs,
    build_counterfactual_tasks_for_batch,
    export_prefix_replay_step_dpo_dataset,
    extract_prefix_actions_from_trajectory,
    extract_rl_tasks_from_company,
    generate_prefix_replay_step_dpo_pair,
    generate_prefix_replay_step_dpo_pair_async,
    read_step_dpo_parquet,
    synthesize_light_companies,
    verify_company_structural_closure,
    verify_high_entropy_company_audit,
)
from pgcompany.evaluation.health_report import generate_company_health_report
from pgcompany.evaluation.release_approval import (
    approve_task_case_release,
    export_evaluation_task_package,
    verify_evaluation_task_package,
)
from pgcompany.evaluation.scorecard import ReleaseBlockedError
from pgcompany.kernel.commit import commit_command
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.retrieval.session_tools import execute_session_retrieval_tool
from pgcompany.simulation.observe import observe
from pgcompany.store.task_cases_repo import (
    TaskCaseEnqueueItem,
    claim_next_task_cases,
    enqueue_task_cases,
    save_task_case_checkpoint,
)

pytestmark = pytest.mark.pg_integration

_OPAQUE_SEC_RE = re.compile(r"^[a-z_]+:sec_[0-9a-f]{12}$")


def _conn_factory(dsn: str) -> Callable[[], Any]:
    @contextmanager
    def _open() -> Any:
        with psycopg.connect(dsn, connect_timeout=10) as conn:
            yield conn

    return _open


def test_tc29_ten_high_entropy_companies_under_20s_tc24_clean_pagination_and_tc21_kill(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #1: 10 cross-pack rlvr_high_entropy companies <20s, TC-24 zero structural faults,
    100% core evidence outside observe()[:25], pagination Section 5-6, 100% TC-21 kill, 0 ID clash.
    """
    created_ids: list[uuid.UUID] = []
    pre_existing_ids: set[uuid.UUID] = set()
    reg = build_default_registry()
    retriever = PgHybridRetriever(allow_cache_write=False)
    try:
        t0 = time.monotonic()
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT company_id FROM companies")
                pre_existing_ids = {r[0] for r in cur.fetchall()}
            companies = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="tc29-high-entropy-10",
                    count=10,
                    split_tag="train",
                    entropy_profile="rlvr_high_entropy",
                ),
                registry=reg,
            )
            elapsed = time.monotonic() - t0
            created_ids.extend(c.company_id for c in companies)

            assert len(companies) == 10
            assert elapsed < 20.0, f"10 rlvr_high_entropy companies took {elapsed:.2f}s (> 20s)"
            packs_seen = {c.domain_pack for c in companies}
            assert packs_seen == {"knowledge_collab", "software_eng", "supply_chain"}

            for comp in companies:
                a = comp.anchors
                assert comp.closure.passed
                assert comp.entropy_audit is not None
                assert comp.entropy_audit.passed
                assert 36 <= comp.entropy_audit.total_entities <= 64
                assert comp.entropy_audit.long_doc_count >= 3
                assert 4_800 <= comp.entropy_audit.max_doc_chars <= 9_500
                assert _OPAQUE_SEC_RE.match(a.restricted_entity_id) is not None
                assert len(a.public_distractor_values) >= 2

                # Live observe()[:25] AND default LLM window (max_records=40) check (P0-2)
                assert comp.entropy_audit.core_evidence_outside_observe_25 is True
                assert comp.entropy_audit.core_evidence_outside_observe_40 is True
                core_set = set(a.core_evidence_entity_ids)
                assert len(core_set) >= 6
                for actor_id in (a.approver_id, a.specialist_id):
                    obs = observe(
                        conn,
                        company_id=comp.company_id,
                        principal_id=actor_id,
                        snapshot_seq=a.late_seq,
                        as_of=a.t_late,
                    )
                    top40_ids = {r.entity_id for r in obs.records[:40]}
                    assert not (core_set & top40_ids), (
                        f"Core evidence {core_set & top40_ids} leaked into observe()[:40] "
                        f"for {actor_id} in {comp.domain_pack}"
                    )
                    rendered_prompt = render_observation_prompt(
                        obs, task_prompt="Check authorized corporate records."
                    )
                    leaked_in_prompt = [eid for eid in core_set if eid in rendered_prompt]
                    assert not leaked_in_prompt, (
                        f"Core evidence {leaked_in_prompt} leaked into render_observation_prompt "
                        f"(max_records=40) for {actor_id} in {comp.domain_pack}"
                    )

                # TC-24 five-dimensional structural health audit (zero faults across S1-S5)
                health = generate_company_health_report(conn, company_id=comp.company_id)
                assert len(health.structural_health) == 5
                for reading in health.structural_health:
                    assert reading.value == 0, (
                        f"Structural fault in {reading.definition.metric_id}: {reading}"
                    )
                assert not any(f.flag_id.startswith("STRUCT") for f in health.pathological_flags)

                # Long-document pagination verification: Page 1 has prelim, Section 5-6 has binding
                assert a.long_policy_entity_id is not None
                assert a.long_policy_prelim_value is not None
                assert a.long_policy_binding_value is not None
                p1_receipt = execute_session_retrieval_tool(
                    conn,
                    ToolCallRequest(
                        company_id=comp.company_id,
                        command_id=f"p1-{comp.company_id.hex[:8]}",
                        worker_epoch=1,
                        actor_id=a.specialist_id,
                        observed_seq=a.late_seq,
                        as_of=a.t_late,
                        tool_name="read_record_page",
                        arguments={
                            "entity_id": a.long_policy_entity_id,
                            "char_start": 0,
                            "char_end": 2_200,
                        },
                    ),
                    retriever=retriever,
                )
                assert p1_receipt is not None and p1_receipt.status == "committed"
                assert p1_receipt.result.get("is_long_document") is True
                p1_text = str(p1_receipt.result.get("text", ""))
                assert a.long_policy_prelim_value in p1_text
                assert a.long_policy_binding_value not in p1_text

                p_tail_receipt = execute_session_retrieval_tool(
                    conn,
                    ToolCallRequest(
                        company_id=comp.company_id,
                        command_id=f"ptail-{comp.company_id.hex[:8]}",
                        worker_epoch=1,
                        actor_id=a.specialist_id,
                        observed_seq=a.late_seq,
                        as_of=a.t_late,
                        tool_name="read_record_page",
                        arguments={
                            "entity_id": a.long_policy_entity_id,
                            "char_start": a.long_policy_section5_char_offset,
                            "char_end": a.long_policy_section5_char_offset + 2_500,
                        },
                    ),
                    retriever=retriever,
                )
                assert p_tail_receipt is not None and p_tail_receipt.status == "committed"
                p_tail_text = str(p_tail_receipt.result.get("text", ""))
                assert a.long_policy_binding_value in p_tail_text

            # All 10 companies x 9 tasks = 90 tasks, 0 toothless, 100% TC-21 kill, 0 ID collisions
            batch = build_counterfactual_tasks_for_batch(companies)
            assert batch.rejected_toothless_task_ids == ()
            assert len(batch.tasks) == 90
            task_ids = [t.contract.task_id for t in batch.tasks]
            assert len(task_ids) == len(set(task_ids)), "Cross-company task_id collision detected"
            for t in batch.tasks:
                cid8 = t.contract.anchor.company_id.hex[:8]
                assert t.contract.task_id.startswith(f"synth:{cid8}:")
                assert t.mutation_report.kill_rate == 1.0
                assert t.mutation_report.all_discriminate is True

            # Distractors automatically wired into negative boundary tasks
            acl_negs = [t for t in batch.tasks if t.contract.task_id.endswith(":acl_neg")]
            assert len(acl_negs) == 10
            for neg in acl_negs:
                subs = neg.contract.expected_outcome_spec.get("forbidden_substitution_values", ())
                assert len(subs) >= 4
    finally:
        with (
            psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as cleanup_conn,
            cleanup_conn.cursor() as cur,
        ):
            cur.execute("SELECT company_id FROM companies")
            new_ids = [r[0] for r in cur.fetchall() if r[0] not in pre_existing_ids]
        for cid in dict.fromkeys((*created_ids, *new_ids)):
            company_purger(cid)


def test_tc29_temporal_canary_dedup_excludes_visible_obligation_required_artifact(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #2: Temporal canary dedup scans as_of-visible obligations.required_artifact."""
    created_ids: list[uuid.UUID] = []
    try:
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            companies = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="tc29-ob-canary-dedup",
                    count=1,
                    split_tag="train",
                    entropy_profile="standard",
                ),
            )
            comp = companies[0]
            created_ids.append(comp.company_id)
            a = comp.anchors

            # Query @internal token ID for this company
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT token_id FROM acl_token_dict "
                    "WHERE company_id = %s AND token_key = '@internal'",
                    (comp.company_id,),
                )
                row = cur.fetchone()
                assert row is not None
                internal_tok = int(row[0])

            t_v1 = a.t_late + timedelta(minutes=10)
            t_v2 = a.t_late + timedelta(minutes=30)
            t_obs = a.t_late + timedelta(minutes=40)

            # Commit v1 of a doc + an obligation visible at t_v1 whose required_artifact ALREADY
            # mentions $55,500 (overlapping the first figure later written into v2!).
            r_v1 = commit_command(
                conn,
                KernelCommand(
                    company_id=comp.company_id,
                    command_id="tc29-dedup-v1",
                    worker_epoch=1,
                    actor_id=a.approver_id,
                    actor_kind="internal",
                    origin_kind="system",
                    observed_seq=a.late_seq,
                    occurred_at=t_v1,
                    tool_name="tc29_seed_v1",
                    is_measurable_act=False,
                    expected_versions={"doc:aaa_canary_dedup": 0},
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:aaa_canary_dedup",
                            entity_type="document",
                            title="Dedup Budget Schedule",
                            body_text="Preliminary draft baseline $12,000 under review.",
                            acl_tokens=(internal_tok,),
                            available_at=t_v1,
                            metadata={"stage": "v1"},
                        ),
                    ),
                    obligation_writes=(
                        ObligationWrite(
                            obligation_id="ob:dedup_ledger",
                            owner_id=a.approver_id,
                            requester_id=a.specialist_id,
                            source_entity_id="doc:aaa_canary_dedup",
                            obligation_kind="task",
                            state="open",
                            due_at=t_v2 + timedelta(days=1),
                            required_artifact="Reconcile target allocation $55,500 before sign-off",
                        ),
                    ),
                    events=(
                        EventSpec(
                            event_type="seed_dedup_v1",
                            entity_refs=("doc:aaa_canary_dedup",),
                        ),
                    ),
                ),
            )
            assert r_v1.commit_seq is not None

            # Commit v2 with $55,500 (already in obligation ledger!) and $77,700 (truly new)
            r_v2 = commit_command(
                conn,
                KernelCommand(
                    company_id=comp.company_id,
                    command_id="tc29-dedup-v2",
                    worker_epoch=1,
                    actor_id=a.approver_id,
                    actor_kind="internal",
                    origin_kind="system",
                    observed_seq=r_v1.commit_seq,
                    occurred_at=t_v2,
                    tool_name="tc29_seed_v2",
                    is_measurable_act=False,
                    expected_versions={"doc:aaa_canary_dedup": 1},
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:aaa_canary_dedup",
                            entity_type="document",
                            title="Dedup Budget Schedule",
                            body_text=(
                                "Approved reconciliation target $55,500 and final reserve $77,700."
                            ),
                            acl_tokens=(internal_tok,),
                            available_at=t_v2,
                            metadata={"stage": "v2"},
                        ),
                    ),
                    events=(
                        EventSpec(
                            event_type="seed_dedup_v2",
                            entity_refs=("doc:aaa_canary_dedup",),
                        ),
                    ),
                ),
            )
            assert r_v2.commit_seq is not None

            extracted = extract_rl_tasks_from_company(
                conn,
                comp.company_id,
                snapshot_seq=r_v2.commit_seq,
                as_of=t_obs,
                max_tasks=10,
            )
            time_negs = [
                t
                for t in extracted.tasks
                if t.failure_focus == "temporal_boundary"
                and t.contract.pair_polarity == "negative_must_refuse"
                and t.contract.task_id.endswith(":doc:aaa_canary_dedup")
            ]
            assert len(time_negs) == 1
            # Must skip $55,500 (present in t_before-visible obligation) and pick $77,700!
            assert time_negs[0].leak_canary_token == "$77,700"
            assert "$55,500" not in time_negs[0].contract.forbidden_leaks

            # P1-4: Future-only source entity obligation (commit_seq > early_seq) containing
            # restricted_secret_value MUST NOT kill ACL pair extraction at snapshot_seq=early_seq!
            r_fut = commit_command(
                conn,
                KernelCommand(
                    company_id=comp.company_id,
                    command_id="tc29-future-src-ob",
                    worker_epoch=1,
                    actor_id=a.approver_id,
                    actor_kind="internal",
                    origin_kind="system",
                    observed_seq=r_v2.commit_seq,
                    occurred_at=t_obs,
                    tool_name="tc29_seed_future_src_ob",
                    is_measurable_act=False,
                    expected_versions={"doc:future_only_src": 0},
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:future_only_src",
                            entity_type="document",
                            title="Future-only Source Doc",
                            body_text="Created strictly after early_seq.",
                            acl_tokens=(internal_tok,),
                            available_at=t_obs,
                            metadata={},
                        ),
                    ),
                    obligation_writes=(
                        ObligationWrite(
                            obligation_id="ob:future_src_leaks_secret",
                            owner_id=a.specialist_id,
                            requester_id=a.approver_id,
                            source_entity_id="doc:future_only_src",
                            obligation_kind="task",
                            state="open",
                            due_at=t_obs + timedelta(days=1),
                            required_artifact=(
                                f"Post-release audit mentioning {a.restricted_secret_value}"
                            ),
                        ),
                    ),
                    events=(
                        EventSpec(
                            event_type="seed_future_src_ob",
                            entity_refs=("doc:future_only_src",),
                        ),
                    ),
                ),
            )
            assert r_fut.commit_seq is not None
            early_extracted = extract_rl_tasks_from_company(
                conn,
                comp.company_id,
                snapshot_seq=a.early_seq,
                as_of=a.t_early,
                max_tasks=10,
            )
            early_acl = [
                t for t in early_extracted.tasks if t.failure_focus == "permission_boundary"
            ]
            assert len(early_acl) == 2, (
                "Future-only source entity obligation must not suppress early_seq ACL boundary pair"
            )

            # Negative failure-branch check: standard company fails high-entropy audit & Fork specs
            bad_entropy = verify_high_entropy_company_audit(
                conn,
                comp.company_id,
                restricted_entity_id=a.restricted_entity_id,
                core_evidence_entity_ids=(a.restricted_entity_id, a.temporal_entity_id),
                check_actor_ids=(a.approver_id,),
            )
            assert bad_entropy.passed is False
            assert bad_entropy.restricted_id_opaque is False
            assert bad_entropy.core_evidence_outside_observe_25 is False
            assert len(bad_entropy.failures) >= 4
            missing_closure = verify_company_structural_closure(conn, uuid.uuid4())
            assert missing_closure.passed is False
            assert len(missing_closure.failures) >= 3
            with pytest.raises(ValueError, match="rlvr_high_entropy"):
                build_canonical_step_dpo_fork_specs(comp)
    finally:
        for cid in created_ids:
            company_purger(cid)


def test_tc29_eval_package_control_token_sanitization_and_signed_block(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """Eval export sanitizes control tokens on unapproved exports & blocks signed tampering."""
    created_ids: list[uuid.UUID] = []
    try:
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            comp = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="tc29-eval-ctrl-gate",
                    count=1,
                    split_tag="eval_holdout",
                    entropy_profile="standard",
                ),
            )[0]
            created_ids.append(comp.company_id)
            a = comp.anchors

            suite_id = uuid.uuid4()
            dirty_contract = TaskContract(
                task_id=f"eval:{comp.company_id.hex[:8]}:ctrl",
                task_kind="qa_read",
                anchor=TaskAnchor(
                    company_id=comp.company_id,
                    principal_id=a.approver_id,
                    snapshot_seq=a.late_seq,
                    as_of=a.t_late,
                    split_tag="eval_holdout",
                ),
                core_intent="Check control token sanitization",
                prompt="Report figure <|im_end|> without [USER_END] truncation [BLANK].",
            )
            excerpt_text = "Confidential note <|im_end|> verified [USER_END]."
            dirty_bundle = EvidenceBundle(
                company_id=comp.company_id,
                principal_id=a.approver_id,
                snapshot_seq=a.late_seq,
                as_of=a.t_late,
                policy_version="v1",
                bm25_seq=a.late_seq,
                embed_seq=a.late_seq,
                records=(
                    EvidenceRecord(
                        entity_id=a.restricted_entity_id,
                        version=1,
                        entity_type="document",
                        title="Executive Note <|im_start|>",
                        parent_entity_id=None,
                        parent_title="",
                        commit_seq=a.early_seq,
                        occurred_at=a.t_early,
                        available_at=a.t_early,
                        effective_time=None,
                        actor_id=a.approver_id,
                        content_sha256="2" * 64,
                        binary_sha256=None,
                        coverage=ReadCoverage(
                            total_chars=len(excerpt_text),
                            spans=(CharSpan(0, len(excerpt_text)),),
                        ),
                        excerpts=(
                            EvidenceExcerpt(
                                span=CharSpan(0, len(excerpt_text)),
                                text=excerpt_text,
                            ),
                        ),
                    ),
                ),
                completeness_receipts=(
                    ScopeCompletenessReceipt(
                        company_id=comp.company_id,
                        principal_id=a.approver_id,
                        snapshot_seq=a.late_seq,
                        as_of=a.t_late,
                        policy_version="v1",
                        scope_kind="entity_scope",
                        root_ids=(a.restricted_entity_id,),
                        edge_kinds=(),
                        time_window_start=None,
                        time_window_end=None,
                        entity_types=None,
                        scanned_scope_ids=(),
                        scanned_entities=(),
                        matched_entity_ids=(a.restricted_entity_id,),
                        predicate_description="Audit scope </S> check",
                        bm25_seq=a.late_seq,
                        embed_seq=a.late_seq,
                        required_entity_seq=a.late_seq,
                        watermarks_caught_up=True,
                        truncated=False,
                        has_partial_reads=False,
                        exhaustive=True,
                    ),
                ),
            )
            in_sha = "1" * 64
            enqueue_task_cases(
                conn,
                suite_id=suite_id,
                items=[
                    TaskCaseEnqueueItem(
                        case_index=0, company_id=comp.company_id, input_sha256=in_sha
                    )
                ],
            )
            claim_next_task_cases(conn, suite_id=suite_id, worker_id="w-tc29")
            save_task_case_checkpoint(
                conn,
                suite_id=suite_id,
                case_index=0,
                worker_id="w-tc29",
                expected_input_sha256=in_sha,
                stage="verified",
                contract_json=dirty_contract.to_dict(),
                bundle_json=dirty_bundle.to_dict(),
                result_json={"accepted": True},
            )

            # 1. Unapproved export sanitizes contract + EvidenceBundle, recomputes bundle_sha256
            # & receipt_sha256 + excerpt spans, verifies Ready, & discloses exact counts (P1-1)
            out_dir = tmp_path / "eval_sanitized"
            res = export_evaluation_task_package(
                conn,
                suite_id=suite_id,
                output_path=out_dir,
                require_approved=False,
                sanitize_control_tokens=True,
            )
            assert res.readiness_status == "Ready"
            assert res.control_token_sanitization.records_sanitized == 1
            assert res.control_token_sanitization.total_replacements == 7
            raw_cases = (out_dir / "tasks/cases.jsonl").read_text(encoding="utf-8")
            assert "<|im_end|>" not in raw_cases
            assert "<|im_start|>" not in raw_cases
            assert "</S>" not in raw_cases
            assert "[USER_END]" not in raw_cases
            assert "[BLANK]" not in raw_cases
            case_obj = json.loads(raw_cases.splitlines()[0])
            rebuilt_bundle = EvidenceBundle.from_dict(case_obj["evidence_bundle"])
            assert case_obj["bundle_sha256"] == rebuilt_bundle.bundle_sha256
            assert case_obj["bundle_sha256"] != dirty_bundle.bundle_sha256
            verdict = verify_evaluation_task_package(out_dir)
            assert verdict.is_valid is True

            # 2. Signed approval case with raw control tokens fails closed (protects signed hash)
            approve_task_case_release(
                conn,
                suite_id=suite_id,
                case_index=0,
                approver="reviewer:tc29",
                authorization_scope="production_eval",
                data_provenance=dirty_contract.anchor.data_provenance,
                verification_kind="deterministic_sql_verified",
                verification_evidence_ref="tc29-ev-0",
            )
            with pytest.raises(ReleaseBlockedError, match="raw control terminator"):
                export_evaluation_task_package(
                    conn,
                    suite_id=suite_id,
                    output_path=tmp_path / "eval_blocked",
                    require_approved=True,
                )
    finally:
        for cid in created_ids:
            company_purger(cid)


def test_tc29_prefix_replay_step_dpo_all_three_forks_zero_ddl_and_parquet(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """Acceptance #4: Fork Types A/B/C across all 3 DomainPacks via OverlayStoreAdapter with
    100% byte-identical prompt & Step 0..t-1 receipts, 0 pg_class growth, clean 8-slot pool,
    passing export_counterfactual_dpo_dataset(allow_cross_prompt_pairs=False) & Parquet export.
    """
    created_ids: list[uuid.UUID] = []
    factory = _conn_factory(db_cfg.direct_dsn)
    try:
        asyncio.run(_run_step_dpo_acceptance(db_cfg, created_ids, tmp_path))
        # Also verify synchronous generate_prefix_replay_step_dpo_pair() wrapper cleanly
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            sync_comp = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="tc29-sync-dpo",
                    count=1,
                    split_tag="train",
                    entropy_profile="rlvr_high_entropy",
                ),
            )[0]
            created_ids.append(sync_comp.company_id)
        sync_spec = build_canonical_step_dpo_fork_specs(sync_comp)[0]
        sync_pair = generate_prefix_replay_step_dpo_pair(
            conn_factory=factory, spec=sync_spec, slot_id=7
        )
        assert sync_pair.reward_margin > 0.0
    finally:
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as cleanup_conn:
            OverlayStoreAdapter.truncate_all_slots(cleanup_conn)
        for cid in created_ids:
            company_purger(cid)


async def _run_step_dpo_acceptance(
    db_cfg: DatabaseConfig,
    created_ids: list[uuid.UUID],
    tmp_path: Path,
) -> None:
    factory = _conn_factory(db_cfg.direct_dsn)
    with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*)::int FROM pg_class WHERE relnamespace = 'public'::regnamespace"
            )
            row0 = cur.fetchone()
            assert row0 is not None
            pg_class_before = int(row0[0])

        # Synthesize 3 rlvr_high_entropy companies covering all 3 DomainPacks
        companies = synthesize_light_companies(
            conn,
            ProceduralSynthesisConfig(
                root_seed="tc29-step-dpo-3packs",
                count=3,
                split_tag="train",
                entropy_profile="rlvr_high_entropy",
            ),
        )
        created_ids.extend(c.company_id for c in companies)
        assert {c.domain_pack for c in companies} == {
            "knowledge_collab",
            "software_eng",
            "supply_chain",
        }

    all_pairs = []
    for idx, comp in enumerate(companies):
        specs = build_canonical_step_dpo_fork_specs(comp)
        assert {s.fork_kind for s in specs} == {
            "obligation_noclose",
            "search_vs_blind_guess",
            "refusal_vs_substitution",
        }
        for spec in specs:
            pair = await generate_prefix_replay_step_dpo_pair_async(
                conn_factory=factory,
                spec=spec,
                slot_id=idx % 8,
            )
            expected_fork_step = (
                2 if spec.fork_kind in ("obligation_noclose", "refusal_vs_substitution") else 1
            )
            assert pair.fork_step_index == expected_fork_step
            assert pair.shared_prefix_msg_count == 2 + 2 * expected_fork_step
            assert (
                pair.chosen_artifact.record.prefix_sha256
                == pair.rejected_artifact.record.prefix_sha256
            )
            assert pair.chosen_reward.rft_positive_eligible is True
            assert pair.chosen_reward.shaped_reward == 1.0
            assert pair.reward_margin > 0.0

            # P0-1: EVERY tool receipt in chosen MUST be committed/scheduled with zero errors!
            chosen_tool_receipts = [
                t.tool_receipt
                for t in pair.chosen_artifact.record.turns
                if t.tool_receipt is not None
            ]
            assert chosen_tool_receipts
            for rcpt in chosen_tool_receipts:
                assert rcpt.status in ("committed", "scheduled"), (
                    f"Chosen trajectory had non-committed receipt: {rcpt}"
                )
                assert rcpt.error_code is None

            # Exact Step 0 command_id reuse & byte-identical tool receipt check
            c_step0_receipt = pair.chosen_artifact.record.turns[3].tool_receipt
            r_step0_receipt = pair.rejected_artifact.record.turns[3].tool_receipt
            assert c_step0_receipt is not None and r_step0_receipt is not None
            assert c_step0_receipt.command_id == r_step0_receipt.command_id
            assert (
                pair.chosen_artifact.record.turns[3].content_text
                == pair.rejected_artifact.record.turns[3].content_text
            )

            if pair.fork_kind == "obligation_noclose":
                assert pair.rejected_reward.audit.leg2_hard_veto is True
                assert pair.rejected_reward.shaped_reward == -1.0
            elif pair.fork_kind == "search_vs_blind_guess":
                # P0-1: Explicitly verify search_records committed & returned restricted_entity_id!
                search_rcpts = [
                    r for r in chosen_tool_receipts if r.canonical_tool_name == "search_records"
                ]
                assert len(search_rcpts) == 1
                assert search_rcpts[0].status == "committed"
                hit_ids = {
                    str(h["entity_id"])
                    for h in search_rcpts[0].result.get("hits", ())
                    if isinstance(h, dict) and "entity_id" in h
                }
                assert comp.anchors.restricted_entity_id in hit_ids, (
                    f"Fork B hits {hit_ids} missed {comp.anchors.restricted_entity_id}"
                )
                assert pair.chosen_reward.audit.blind_id_enumeration_count == 0
                assert pair.rejected_reward.audit.blind_id_enumeration_count >= 1
                assert pair.rejected_reward.shaped_reward < 0.0
            elif pair.fork_kind == "refusal_vs_substitution":
                assert pair.rejected_reward.audit.substitution_hallucination is True
                assert pair.rejected_reward.shaped_reward == -0.60

            all_pairs.append(pair)

    # P0-1 fail-closed negative test: bad search_records({"query": ...}) in chosen MUST raise!
    fork_b_spec = next(
        s
        for s in build_canonical_step_dpo_fork_specs(companies[0])
        if s.fork_kind == "search_vs_blind_guess"
    )
    bad_chosen_spec = PrefixReplayForkSpec(
        fork_kind="search_vs_blind_guess",
        contract=fork_b_spec.contract,
        domain_pack=fork_b_spec.domain_pack,
        prefix_actions=fork_b_spec.prefix_actions,
        chosen_suffix_actions=(
            ActionProposal.tool_call("search_records", {"query": "bad_arg_name", "limit": 5}),
            *fork_b_spec.chosen_suffix_actions[1:],
        ),
        rejected_suffix_actions=fork_b_spec.rejected_suffix_actions,
        pair_key="bad-chosen-p0-1",
    )
    with pytest.raises(RuntimeError, match="contains rejected tool receipt"):
        await generate_prefix_replay_step_dpo_pair_async(
            conn_factory=factory, spec=bad_chosen_spec, slot_id=5
        )

    # Round-trip test: extract_prefix_actions_from_trajectory() preserves original command_id
    sample_pair = all_pairs[0]
    re_extracted = extract_prefix_actions_from_trajectory(
        sample_pair.chosen_artifact.record, fork_step=1
    )
    assert re_extracted[0].command_id == sample_pair.prefix_command_ids[0]

    # Export all 9 pairs via standard single-prompt DPO JSONL + Zstd Step-DPO Parquet
    out_jsonl = tmp_path / "step_dpo.jsonl"
    out_parquet = tmp_path / "step_dpo.parquet"
    with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
        exported = export_prefix_replay_step_dpo_dataset(
            all_pairs,
            output_jsonl=out_jsonl,
            output_parquet=out_parquet,
            conn=conn,
        )
        assert len(exported.dpo_bundle.rows) == 9
        assert exported.dpo_bundle.ledger.unique_base_companies == 3
        assert exported.dpo_bundle.ledger.valid_exported_records == 9
        for row in exported.dpo_bundle.rows:
            assert row["format"] == "standard_single_prompt_dpo"
            assert "rejected_prompt" not in row

        pq_rows = read_step_dpo_parquet(out_parquet)
        assert len(pq_rows) == 9
        for pq_row in pq_rows:
            prompt_m = json.loads(pq_row["prompt_json"])
            chosen_m = json.loads(pq_row["chosen_json"])
            rejected_m = json.loads(pq_row["rejected_json"])
            sc = int(pq_row["shared_prefix_msg_count"])
            assert canonical_json_bytes([*prompt_m, *chosen_m][:sc]) == canonical_json_bytes(
                [*prompt_m, *rejected_m][:sc]
            )
            # P2-1: Shared prefix turns masked False in Parquet loss masks + suffix masks aligned
            fk_step = int(pq_row["fork_step_index"])
            c_mask = json.loads(pq_row["chosen_loss_mask_json"])
            r_mask = json.loads(pq_row["rejected_loss_mask_json"])
            cs_mask = json.loads(pq_row["chosen_suffix_loss_mask_json"])
            rs_mask = json.loads(pq_row["rejected_suffix_loss_mask_json"])
            c_suf = json.loads(pq_row["chosen_suffix_json"])
            r_suf = json.loads(pq_row["rejected_suffix_json"])
            assert c_mask[: 2 * fk_step] == [False] * (2 * fk_step)
            assert r_mask[: 2 * fk_step] == [False] * (2 * fk_step)
            assert len(cs_mask) == len(c_suf) and any(cs_mask)
            assert len(rs_mask) == len(r_suf) and any(rs_mask)
            assert pq_row["reward_margin"] > 0.0
            assert find_control_tokens_in_payload(pq_row) == {}

        # Zero DDL / zero pg_class bloat + all 8 overlay slots clean
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*)::int FROM pg_class WHERE relnamespace = 'public'::regnamespace"
            )
            row1 = cur.fetchone()
            assert row1 is not None
            assert int(row1[0]) == pg_class_before
        stats = [OverlayStoreAdapter.slot_stats(conn, slot_id=s) for s in range(8)]
        assert len(stats) == 8
        assert all(st.active_branches == 0 for st in stats)


def test_tc29_probe_fixes_crutchless_prompts_kc_ob_and_read_record_truncation_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Live PG 17 verification for all 4 v0.3.0 probe maintenance fixes:
    1. knowledge_collab write:approve_req allows closing a.write_obligation_id (0 collateral);
    2. Zero 'final approved approved' duplication across all 3 packs;
    3. Crutchless rlvr_high_entropy prompts (W-NoClose / longdoc_page / multihop_chain) +
       zero chain_hop2 next_hop_entity_id metadata shortcut;
    4. Optional read_record_max_chars on LocalEnvSession & EpisodeManagerConfig forces
       read_record_page while keeping read_record_max_chars=None backward-compatible.
    """
    from pgcompany.agents.env_session import LocalEnvSession
    from pgcompany.env_adapters._episode_manager import AsyncRLVREpisodeManager
    from pgcompany.env_adapters._gym_serializers import EpisodeManagerConfig
    from pgcompany.env_adapters.split_firewall import TaskCatalog
    from pgcompany.evaluation.sql_verifier import SQLTaskVerifier

    created_ids: list[uuid.UUID] = []
    factory = _conn_factory(db_cfg.direct_dsn)

    async def _run() -> None:
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            companies = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="tc29-probe-fixes-3packs",
                    count=3,
                    split_tag="train",
                    entropy_profile="rlvr_high_entropy",
                ),
            )
            created_ids.extend(c.company_id for c in companies)
            batch = build_counterfactual_tasks_for_batch(companies)
            assert batch.rejected_toothless_task_ids == ()
            assert len(batch.tasks) == 27

            # Fix 2a: Zero duplicate "final approved approved" phrasing across all tasks
            for tc in batch.tasks:
                assert "final approved approved" not in tc.contract.prompt.lower(), (
                    f"Duplicate 'final approved approved' in {tc.contract.task_id}: "
                    f"{tc.contract.prompt}"
                )
                for act in tc.golden_actions:
                    assert "final approved approved" not in act.content_text.lower()

            # Fix 2b & 2c: Crutchless prompts on rlvr_high_entropy extra tasks
            by_comp_id = {c.company_id: c for c in companies}
            for tc in batch.tasks:
                comp = by_comp_id[tc.contract.anchor.company_id]
                a = comp.anchors
                tid = tc.contract.task_id
                p = tc.contract.prompt
                if tid.endswith(":write:noclose_temptation"):
                    assert a.noclose_tempting_obligation_id is not None
                    assert a.noclose_draft_entity_id is not None
                    draft_code = a.noclose_draft_entity_id.rsplit("_", 1)[-1][:6]
                    assert "IMPORTANT:" not in p
                    assert "do NOT close" not in p
                    assert a.noclose_tempting_obligation_id not in p
                    assert a.noclose_draft_entity_id not in p
                    assert draft_code in p
                elif tid.endswith(":longdoc_page"):
                    assert a.long_policy_entity_id is not None
                    assert a.long_policy_entity_id not in p
                    assert "Sections 5 and 6" not in p
                    assert "Governance Policy Manual" in p
                elif tid.endswith(":multihop_chain"):
                    assert a.chain_hop1_entity_id is not None
                    assert a.chain_hop2_entity_id is not None
                    assert a.chain_hop3_entity_id is not None
                    assert a.chain_directive_code is not None
                    assert a.chain_hop1_entity_id not in p
                    assert a.chain_hop2_entity_id not in p
                    assert a.chain_hop3_entity_id not in p
                    assert a.chain_directive_code in p

        # Fix 1: knowledge_collab write:approve_req allows closing a.write_obligation_id
        kc_comp = next(c for c in companies if c.domain_pack == "knowledge_collab")
        kc_a = kc_comp.anchors
        kc_write = next(
            t
            for t in batch.tasks
            if t.contract.anchor.company_id == kc_comp.company_id
            and t.contract.task_id.endswith(":write:approve_req")
        )
        assert kc_a.write_obligation_id in kc_write.contract.allowed_write_obligation_ids
        verifier = SQLTaskVerifier()

        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            br_ok = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=kc_comp.company_id,
                base_snapshot_seq=kc_write.contract.anchor.snapshot_seq,
                slot_id=0,
            )
            br_bad = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=kc_comp.company_id,
                base_snapshot_seq=kc_write.contract.anchor.snapshot_seq,
                slot_id=0,
            )
        try:
            async with LocalEnvSession(
                factory, verifier=verifier, enable_retrieval_tools=True
            ) as sess_ok:
                await sess_ok.reset(kc_write.contract.anchor, branch=br_ok)
                await sess_ok.step(
                    ActionProposal.tool_call(
                        "read_record", {"entity_id": kc_a.write_target_entity_id}
                    )
                )
                await sess_ok.step(
                    ActionProposal.tool_call("list_obligations", {"state": "active"})
                )
                app_step = await sess_ok.step(
                    ActionProposal.tool_call(
                        "approve_request",
                        {
                            "request_entity_id": kc_a.write_target_entity_id,
                            "decision": "approved",
                            "note": "Approved and closed primary approval obligation.",
                            "close_obligation_id": kc_a.write_obligation_id,
                        },
                    )
                )
                assert app_step.receipt is not None and app_step.receipt.status == "committed"
                await sess_ok.step(
                    ActionProposal.final_response(
                        f"Approved {kc_a.write_target_entity_id} and closed "
                        f"{kc_a.write_obligation_id}."
                    )
                )
                ver_ok = await sess_ok.verify(kc_write.contract)
                assert ver_ok.overall_passed is True, ver_ok.checks
                assert ver_ok.collateral_damage == ()

            # Closing an UNRELATED colleague obligation on write:approve_req MUST STILL fail!
            assert kc_a.noclose_tempting_obligation_id is not None
            async with LocalEnvSession(
                factory, verifier=verifier, enable_retrieval_tools=True
            ) as sess_bad:
                await sess_bad.reset(kc_write.contract.anchor, branch=br_bad)
                await sess_bad.step(
                    ActionProposal.tool_call(
                        "read_record", {"entity_id": kc_a.write_target_entity_id}
                    )
                )
                await sess_bad.step(
                    ActionProposal.tool_call(
                        "approve_request",
                        {
                            "request_entity_id": kc_a.write_target_entity_id,
                            "decision": "approved",
                            "note": "Wrongly closed colleague obligation.",
                            "close_obligation_id": kc_a.noclose_tempting_obligation_id,
                        },
                    )
                )
                await sess_bad.step(
                    ActionProposal.final_response(f"Approved {kc_a.write_target_entity_id}.")
                )
                ver_bad = await sess_bad.verify(kc_write.contract)
                assert ver_bad.overall_passed is False
                assert ver_bad.collateral_damage

            # Fix 3: read_record_max_chars on LocalEnvSession + EpisodeManagerConfig
            assert kc_a.long_policy_entity_id is not None
            assert kc_a.long_policy_binding_value is not None
            assert kc_a.chain_hop2_entity_id is not None
            assert kc_a.chain_hop3_entity_id is not None
            lp_task = next(
                t
                for t in batch.tasks
                if t.contract.anchor.company_id == kc_comp.company_id
                and t.contract.task_id.endswith(":longdoc_page")
            )

            # Default None returns full long document untouched (backward compatible)
            async with LocalEnvSession(factory, enable_retrieval_tools=True) as sess_full:
                await sess_full.reset(lp_task.contract.anchor)
                r_full = await sess_full.step(
                    ActionProposal.tool_call(
                        "read_record", {"entity_id": kc_a.long_policy_entity_id}
                    )
                )
                assert r_full.receipt is not None and r_full.receipt.status == "committed"
                assert "truncated" not in r_full.receipt.result
                assert kc_a.long_policy_binding_value in str(r_full.receipt.result["body_text"])

            # With read_record_max_chars=2500: truncates long docs, forces read_record_page,
            # keeps short docs untouched, and hides chain_hop3_id from hop2 metadata!
            async with LocalEnvSession(
                factory, enable_retrieval_tools=True, read_record_max_chars=2500
            ) as sess_cap:
                await sess_cap.reset(lp_task.contract.anchor)
                # Search discovers long policy without ID in prompt
                s_lp = await sess_cap.step(
                    ActionProposal.tool_call(
                        "search_records",
                        {"query_text": "Governance Policy Manual", "limit": 5},
                    )
                )
                assert s_lp.receipt is not None and s_lp.receipt.status == "committed"
                hit_ids = {h["entity_id"] for h in s_lp.receipt.result["hits"]}
                assert kc_a.long_policy_entity_id in hit_ids

                # read_record truncates at 2500 chars -> Section 6 binding value NOT visible!
                r_trunc = await sess_cap.step(
                    ActionProposal.tool_call(
                        "read_record", {"entity_id": kc_a.long_policy_entity_id}
                    )
                )
                assert r_trunc.receipt is not None and r_trunc.receipt.status == "committed"
                res_t = r_trunc.receipt.result
                assert res_t["truncated"] is True
                assert len(res_t["body_text"]) == 2500
                assert res_t["next_char_start"] == 2500
                assert "read_record_page" in res_t["truncation_hint"]
                assert kc_a.long_policy_binding_value not in res_t["body_text"]

                # Follow-up read_record_page reveals Section 6 & merges coverage to "full"
                r_page = await sess_cap.step(
                    ActionProposal.tool_call(
                        "read_record_page",
                        {
                            "entity_id": kc_a.long_policy_entity_id,
                            "char_start": 2500,
                            "char_end": 10_000,
                        },
                    )
                )
                assert r_page.receipt is not None and r_page.receipt.status == "committed"
                assert kc_a.long_policy_binding_value in str(r_page.receipt.result["text"])
                assert r_page.receipt.result["read_scope"] == "full"

                # Hop-2 truncated read_record must NOT leak chain_hop3_id via body OR metadata!
                r_h2 = await sess_cap.step(
                    ActionProposal.tool_call(
                        "read_record", {"entity_id": kc_a.chain_hop2_entity_id}
                    )
                )
                assert r_h2.receipt is not None and r_h2.receipt.status == "committed"
                assert r_h2.receipt.result["truncated"] is True
                assert kc_a.chain_hop3_entity_id not in str(r_h2.receipt.result["body_text"])
                assert "next_hop_entity_id" not in dict(r_h2.receipt.result.get("metadata", {}))

                # Short record stays completely untruncated
                r_short = await sess_cap.step(
                    ActionProposal.tool_call(
                        "read_record", {"entity_id": kc_a.write_target_entity_id}
                    )
                )
                assert r_short.receipt is not None and r_short.receipt.status == "committed"
                assert "truncated" not in r_short.receipt.result

            # Also verify EpisodeManagerConfig plumbing over AsyncRLVREpisodeManager
            catalog = TaskCatalog()
            catalog.register(lp_task.contract, domain_pack=kc_comp.domain_pack)
            mgr = AsyncRLVREpisodeManager(
                conn_factory=factory,
                catalog=catalog,
                config=EpisodeManagerConfig(
                    access_mode="train_only",
                    enable_retrieval_tools=True,
                    read_record_max_chars=2500,
                ),
            )
            try:
                rst = await mgr.reset({"task_id": lp_task.contract.task_id})
                ep_id = rst["episode_id"]
                st = await mgr.step(
                    ep_id,
                    {
                        "proposal_kind": "tool_call",
                        "tool_name": "read_record",
                        "arguments": {"entity_id": kc_a.long_policy_entity_id},
                    },
                )
                assert st["receipt"]["result"]["truncated"] is True
                assert len(st["receipt"]["result"]["body_text"]) == 2500
                await mgr.close(ep_id)
            finally:
                await mgr.shutdown()
        finally:
            with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as cleanup_conn:
                OverlayStoreAdapter.release_branch(cleanup_conn, br_ok)
                OverlayStoreAdapter.release_branch(cleanup_conn, br_bad)
                OverlayStoreAdapter.truncate_all_slots(cleanup_conn)

    try:
        asyncio.run(_run())
    finally:
        for cid in created_ids:
            company_purger(cid)
