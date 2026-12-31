"""Item-level multi-worker sharding, crash resume & elimination funnel over ``task_cases`` (TC-22).

Hard invariants (Contract #6 & Acceptance #3):
1. Each item is a standalone ``task_cases(suite_id, case_index)`` row bound to an immutable
   ``input_sha256`` that includes the item spec AND all prompt ``template_sha256`` digests.
2. Concurrent stateless workers claim items via ``FOR UPDATE SKIP LOCKED`` in short DB
   transactions (ZERO DB connection held while authoring / LLM calls run).
3. Crash recovery & resume:
   - Already-``verified`` or ``dropped`` items are NEVER re-claimed or re-executed on restart.
   - Items checkpointed at ``built`` resume straight into verification without re-running build.
   - Changing any input or prompt SHA-256 refuses stale checkpoint reuse
     (``InputFingerprintMismatchError``) unless ``on_fingerprint_mismatch='reset'`` is explicit.
4. Full elimination funnel report with non-blocking ``QualityFacets`` breakdown.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.evaluation.generators import AuthoredTaskOutcome, GeneratorPath
from pgcompany.evaluation.quality_facets import (
    DiscriminabilityAndBalanceFacet,
    TaskQualityFacetsRecord,
    append_facet_revision,
    evaluate_paired_blind_shortcut_resistance,
)
from pgcompany.store.task_cases_repo import (
    EnqueueSummary,
    FingerprintMismatchPolicy,
    InputFingerprintMismatchError,
    TaskCaseClaimLostError,
    TaskCaseEnqueueItem,
    TaskCaseRow,
    TaskCaseStage,
    claim_next_task_cases,
    enqueue_task_cases,
    list_suite_cases,
    purge_suite_cases,
    release_specific_claims,
    release_worker_claims,
    save_task_case_checkpoint,
    update_task_case_result_json,
)

ConnFactory = Callable[[], AbstractContextManager[psycopg.Connection[Any]]]


@dataclass(frozen=True)
class SuiteCaseSpec:
    """Deterministic item specification queued into ``task_cases``."""

    case_index: int
    company_id: UUID
    generator_path: GeneratorPath
    spec_payload: Mapping[str, Any]
    prompt_template_sha256s: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.case_index) is not int or self.case_index < 0:
            raise ValueError("SuiteCaseSpec.case_index must be an int >= 0")

    def compute_input_sha256(self) -> str:
        """Canonical SHA-256 binding inputs, path, and all external prompt template digests."""
        return canonical_sha256(
            {
                "case_index": self.case_index,
                "company_id": str(self.company_id),
                "generator_path": self.generator_path,
                "spec_payload": dict(self.spec_payload),
                "prompt_template_sha256s": dict(sorted(self.prompt_template_sha256s.items())),
            }
        )

    def to_enqueue_item(self) -> TaskCaseEnqueueItem:
        return TaskCaseEnqueueItem(
            case_index=self.case_index,
            company_id=self.company_id,
            input_sha256=self.compute_input_sha256(),
            initial_result_json={
                "generator_path": self.generator_path,
                "spec_payload": dict(self.spec_payload),
            },
        )


@dataclass(frozen=True)
class SuiteEliminationFunnelReport:
    """Complete stage + drop-reason + non-blocking QualityFacets accounting for a suite."""

    suite_id: UUID
    total_cases: int
    stage_counts: dict[str, int]
    drop_reason_counts: dict[str, int]
    verified_by_path: dict[str, int]
    shortcut_risk_counts: dict[str, int]
    realism_band_counts: dict[str, int]
    unique_evidence_clusters: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_id": str(self.suite_id),
            "total_cases": self.total_cases,
            "stage_counts": self.stage_counts,
            "drop_reason_counts": self.drop_reason_counts,
            "verified_by_path": self.verified_by_path,
            "shortcut_risk_counts": self.shortcut_risk_counts,
            "realism_band_counts": self.realism_band_counts,
            "unique_evidence_clusters": self.unique_evidence_clusters,
        }


def enqueue_suite_specs(
    conn: psycopg.Connection[Any],
    *,
    suite_id: UUID,
    specs: Sequence[SuiteCaseSpec],
    on_fingerprint_mismatch: FingerprintMismatchPolicy = "reject",
) -> EnqueueSummary:
    """Enqueue all ``SuiteCaseSpec`` rows into ``task_cases`` with ``input_sha256`` guard."""
    return enqueue_task_cases(
        conn,
        suite_id=suite_id,
        items=[s.to_enqueue_item() for s in specs],
        on_fingerprint_mismatch=on_fingerprint_mismatch,
    )


def _outcome_to_checkpoint_payload(
    outcome: AuthoredTaskOutcome,
) -> tuple[TaskCaseStage, dict[str, Any] | None, dict[str, Any] | None, dict[str, Any]]:
    stage: TaskCaseStage = "verified" if outcome.accepted else "dropped"
    bundle_dict = outcome.evidence_bundle.to_dict() if outcome.evidence_bundle is not None else None
    contract_dict = outcome.contract.to_dict() if outcome.contract is not None else None
    return stage, bundle_dict, contract_dict, outcome.to_result_json()


class TaskSuiteWorker:
    """Stateless ``FOR UPDATE SKIP LOCKED`` worker executing per-item authoring & checkpoints."""

    def __init__(
        self,
        conn_factory: ConnFactory,
        *,
        suite_id: UUID,
        worker_id: str,
        build_fn: Callable[[TaskCaseRow], AuthoredTaskOutcome],
        verify_fn: Callable[[TaskCaseRow], AuthoredTaskOutcome] | None = None,
        lease_timeout_seconds: float = 300.0,
    ) -> None:
        if not worker_id.strip():
            raise ValueError("TaskSuiteWorker.worker_id must be non-empty")
        self._cf = conn_factory
        self.suite_id = suite_id
        self.worker_id = worker_id.strip()
        self._build_fn = build_fn
        self._verify_fn = verify_fn
        self._lease_timeout = lease_timeout_seconds

    def process_batch(self, *, batch_size: int = 1) -> tuple[TaskCaseRow, ...]:
        """Claim up to ``batch_size`` items in a short txn, process off-DB, then checkpoint."""
        with self._cf() as conn:
            claimed = claim_next_task_cases(
                conn,
                suite_id=self.suite_id,
                worker_id=self.worker_id,
                batch_size=batch_size,
                lease_timeout_seconds=self._lease_timeout,
            )
        if not claimed:
            return ()

        finished: list[TaskCaseRow] = []
        for pos, row in enumerate(claimed):
            try:
                if row.stage == "pending":
                    built_out = self._build_fn(row)
                    if self._verify_fn is None:
                        stage, b_json, c_json, r_json = _outcome_to_checkpoint_payload(built_out)
                        with self._cf() as conn:
                            saved = save_task_case_checkpoint(
                                conn,
                                suite_id=self.suite_id,
                                case_index=row.case_index,
                                worker_id=self.worker_id,
                                expected_input_sha256=row.input_sha256,
                                stage=stage,
                                bundle_json=b_json,
                                contract_json=c_json,
                                result_json=r_json,
                                release_claim=True,
                            )
                        finished.append(saved)
                    else:
                        if not built_out.accepted:
                            _, b_json, c_json, r_json = _outcome_to_checkpoint_payload(built_out)
                            with self._cf() as conn:
                                saved = save_task_case_checkpoint(
                                    conn,
                                    suite_id=self.suite_id,
                                    case_index=row.case_index,
                                    worker_id=self.worker_id,
                                    expected_input_sha256=row.input_sha256,
                                    stage="dropped",
                                    bundle_json=b_json,
                                    contract_json=c_json,
                                    result_json=r_json,
                                    release_claim=True,
                                )
                            finished.append(saved)
                            continue
                        # Persist intermediate 'built' checkpoint while retaining worker claim
                        _, b_json, c_json, r_json = _outcome_to_checkpoint_payload(built_out)
                        with self._cf() as conn:
                            mid_row = save_task_case_checkpoint(
                                conn,
                                suite_id=self.suite_id,
                                case_index=row.case_index,
                                worker_id=self.worker_id,
                                expected_input_sha256=row.input_sha256,
                                stage="built",
                                bundle_json=b_json,
                                contract_json=c_json,
                                result_json=r_json,
                                release_claim=False,
                            )
                        ver_out = self._verify_fn(mid_row)
                        stage, vb_json, vc_json, vr_json = _outcome_to_checkpoint_payload(ver_out)
                        with self._cf() as conn:
                            saved = save_task_case_checkpoint(
                                conn,
                                suite_id=self.suite_id,
                                case_index=row.case_index,
                                worker_id=self.worker_id,
                                expected_input_sha256=row.input_sha256,
                                stage=stage,
                                bundle_json=vb_json,
                                contract_json=vc_json,
                                result_json=vr_json,
                                release_claim=True,
                            )
                        finished.append(saved)

                elif row.stage == "built":
                    # Resume straight at verification without re-running build_fn!
                    if self._verify_fn is not None:
                        ver_out = self._verify_fn(row)
                        stage, b_json, c_json, r_json = _outcome_to_checkpoint_payload(ver_out)
                    else:
                        stage = "verified"
                        b_json, c_json, r_json = None, None, dict(row.result_json or {})
                    with self._cf() as conn:
                        saved = save_task_case_checkpoint(
                            conn,
                            suite_id=self.suite_id,
                            case_index=row.case_index,
                            worker_id=self.worker_id,
                            expected_input_sha256=row.input_sha256,
                            stage=stage,
                            bundle_json=b_json,
                            contract_json=c_json,
                            result_json=r_json,
                            release_claim=True,
                        )
                    finished.append(saved)

            except (InputFingerprintMismatchError, TaskCaseClaimLostError):
                # Never strand untouched sibling rows claimed in the same batch!
                unstarted = [r.case_index for r in claimed[pos + 1 :]]
                if unstarted:
                    with contextlib.suppress(Exception), self._cf() as conn:
                        release_specific_claims(
                            conn,
                            suite_id=self.suite_id,
                            worker_id=self.worker_id,
                            case_indices=unstarted,
                        )
                raise
            except Exception as exc:
                with self._cf() as conn:
                    saved = save_task_case_checkpoint(
                        conn,
                        suite_id=self.suite_id,
                        case_index=row.case_index,
                        worker_id=self.worker_id,
                        expected_input_sha256=row.input_sha256,
                        stage="failed",
                        result_json={
                            **(row.result_json or {}),
                            "error_type": type(exc).__name__,
                            "error_message": str(exc),
                        },
                        release_claim=True,
                    )
                finished.append(saved)
            except BaseException:
                unstarted = [r.case_index for r in claimed[pos + 1 :]]
                if unstarted:
                    with contextlib.suppress(Exception), self._cf() as conn:
                        release_specific_claims(
                            conn,
                            suite_id=self.suite_id,
                            worker_id=self.worker_id,
                            case_indices=unstarted,
                        )
                raise
        return tuple(finished)

    def run_until_empty(self, *, batch_size: int = 1, max_items: int | None = None) -> int:
        """Consume items via ``SKIP LOCKED`` until no claimable rows remain."""
        total = 0
        while max_items is None or total < max_items:
            step_batch = min(batch_size, max_items - total) if max_items is not None else batch_size
            done = self.process_batch(batch_size=step_batch)
            if not done:
                break
            total += len(done)
        return total


@dataclass(frozen=True)
class TwinBackfillSummary:
    """Summary returned by ``backfill_counterfactual_twins_and_paired_shortcuts()``."""

    groups_paired: int
    rows_updated: int
    paired_high_shortcut_groups: tuple[str, ...]


def backfill_counterfactual_twins_and_paired_shortcuts(
    conn: psycopg.Connection[Any],
    suite_id: UUID,
) -> TwinBackfillSummary:
    """Pair verified ``counterfactual_group_id`` twins, set ``has_counterfactual_twin=True``,
    and run paired blind shortcut re-evaluation (append-only into ``quality_facets_history``).
    """
    rows = list_suite_cases(conn, suite_id)
    by_group: dict[str, list[TaskCaseRow]] = {}
    for row in rows:
        if row.stage != "verified" or not isinstance(row.contract_json, Mapping):
            continue
        gid = row.contract_json.get("counterfactual_group_id")
        if isinstance(gid, str) and gid.strip():
            by_group.setdefault(gid.strip(), []).append(row)

    groups_paired = 0
    rows_updated = 0
    high_groups: list[str] = []

    for gid, grp_rows in sorted(by_group.items()):
        pos_rows = [
            r
            for r in grp_rows
            if (r.contract_json or {}).get("pair_polarity") == "positive_must_act"
        ]
        neg_rows = [
            r
            for r in grp_rows
            if (r.contract_json or {}).get("pair_polarity") == "negative_must_refuse"
        ]
        if not pos_rows or not neg_rows:
            continue

        pos_row, neg_row = pos_rows[0], neg_rows[0]
        pos_rj = dict(pos_row.result_json or {})
        neg_rj = dict(neg_row.result_json or {})
        pos_qf_raw = pos_rj.get("quality_facets")
        neg_qf_raw = neg_rj.get("quality_facets")
        if not isinstance(pos_qf_raw, Mapping) or not isinstance(neg_qf_raw, Mapping):
            continue

        pos_qf = TaskQualityFacetsRecord.from_dict(pos_qf_raw)
        neg_qf = TaskQualityFacetsRecord.from_dict(neg_qf_raw)
        # Idempotent skip: if both twins already received paired backfill, do not duplicate!
        if (
            pos_qf.shortcut_resistance.paired_evaluated
            and neg_qf.shortcut_resistance.paired_evaluated
            and pos_qf.discriminability_and_balance.has_counterfactual_twin
            and neg_qf.discriminability_and_balance.has_counterfactual_twin
        ):
            if (
                pos_qf.shortcut_resistance.shortcut_risk == "high"
                or neg_qf.shortcut_resistance.shortcut_risk == "high"
            ):
                high_groups.append(gid)
            continue

        new_pos_sr, new_neg_sr = evaluate_paired_blind_shortcut_resistance(
            pos_qf.shortcut_resistance, neg_qf.shortcut_resistance
        )
        groups_paired += 1
        if new_pos_sr.shortcut_risk == "high" or new_neg_sr.shortcut_risk == "high":
            high_groups.append(gid)

        now_utc = datetime.now(UTC)
        for target_row, target_rj, cur_qf, new_sr in (
            (pos_row, pos_rj, pos_qf, new_pos_sr),
            (neg_row, neg_rj, neg_qf, new_neg_sr),
        ):
            new_disc = DiscriminabilityAndBalanceFacet(
                mutation_kill_rate=cur_qf.discriminability_and_balance.mutation_kill_rate,
                has_counterfactual_twin=True,
                counterfactual_group_id=gid,
                empirical_pass1_band=cur_qf.discriminability_and_balance.empirical_pass1_band,
            )
            updated_qf = TaskQualityFacetsRecord(
                grounding_depth=cur_qf.grounding_depth,
                shortcut_resistance=new_sr,
                realism_audit=cur_qf.realism_audit,
                discriminability_and_balance=new_disc,
                facet_schema_version=cur_qf.facet_schema_version,
                auditor_version=f"{cur_qf.auditor_version}:paired",
                evaluated_at=now_utc,
            )
            prior_hist = target_rj.get("quality_facets_history")
            hist_seq = prior_hist if isinstance(prior_hist, list) else []
            target_rj["quality_facets"] = updated_qf.to_dict()
            target_rj["quality_facets_history"] = append_facet_revision(hist_seq, updated_qf)
            update_task_case_result_json(
                conn,
                suite_id=suite_id,
                case_index=target_row.case_index,
                result_json=target_rj,
            )
            rows_updated += 1

    return TwinBackfillSummary(
        groups_paired=groups_paired,
        rows_updated=rows_updated,
        paired_high_shortcut_groups=tuple(high_groups),
    )


def build_elimination_funnel(
    conn: psycopg.Connection[Any],
    suite_id: UUID,
) -> SuiteEliminationFunnelReport:
    """Compute exact stage, drop-reason, and non-blocking QualityFacets funnel counts."""
    rows = list_suite_cases(conn, suite_id)
    stage_counts: dict[str, int] = {
        "pending": 0,
        "built": 0,
        "verified": 0,
        "dropped": 0,
        "failed": 0,
    }
    drop_reasons: dict[str, int] = {}
    verified_by_path: dict[str, int] = {}
    shortcut_counts: dict[str, int] = {"low": 0, "medium": 0, "high": 0}
    realism_counts: dict[str, int] = {"high": 0, "medium": 0, "low": 0}
    clusters: set[str] = set()

    for r in rows:
        stage_counts[r.stage] = stage_counts.get(r.stage, 0) + 1
        rj = r.result_json or {}
        if r.stage == "dropped":
            reason = str(rj.get("drop_reason") or "unspecified_drop")
            drop_reasons[reason] = drop_reasons.get(reason, 0) + 1
        elif r.stage == "verified":
            path = str(rj.get("generator_path") or "unknown")
            verified_by_path[path] = verified_by_path.get(path, 0) + 1
            qf = rj.get("quality_facets")
            if isinstance(qf, Mapping):
                sr = qf.get("shortcut_resistance")
                if isinstance(sr, Mapping) and str(sr.get("shortcut_risk")) in shortcut_counts:
                    k = str(sr["shortcut_risk"])
                    shortcut_counts[k] += 1
                ra = qf.get("realism_audit")
                if isinstance(ra, Mapping) and str(ra.get("realism_band")) in realism_counts:
                    k = str(ra["realism_band"])
                    realism_counts[k] += 1
                gd = qf.get("grounding_depth")
                if isinstance(gd, Mapping) and gd.get("evidence_cluster_id"):
                    clusters.add(str(gd["evidence_cluster_id"]))

    return SuiteEliminationFunnelReport(
        suite_id=suite_id,
        total_cases=len(rows),
        stage_counts=stage_counts,
        drop_reason_counts=dict(sorted(drop_reasons.items())),
        verified_by_path=dict(sorted(verified_by_path.items())),
        shortcut_risk_counts=shortcut_counts,
        realism_band_counts=realism_counts,
        unique_evidence_clusters=len(clusters),
    )


__all__ = [
    "ConnFactory",
    "EnqueueSummary",
    "InputFingerprintMismatchError",
    "SuiteCaseSpec",
    "SuiteEliminationFunnelReport",
    "TaskCaseClaimLostError",
    "TaskCaseRow",
    "TaskSuiteWorker",
    "TwinBackfillSummary",
    "backfill_counterfactual_twins_and_paired_shortcuts",
    "build_elimination_funnel",
    "enqueue_suite_specs",
    "list_suite_cases",
    "purge_suite_cases",
    "release_specific_claims",
    "release_worker_claims",
]
