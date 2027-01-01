"""Offline ``TrajectoryRecord`` Parquet, RFT, Counterfactual DPO & RLVR Manifest factory (TC-P3).

Enforces four non-negotiable data hygiene walls:
1. **Dual-layer ``eval_holdout`` contamination wall (code + SQL)**: unconditionally raises
   ``HoldoutContaminationError`` on any ``split_tag == 'eval_holdout'`` record or any company
   whose live PG ``companies.config_json->>'split_tag'`` is ``'eval_holdout'`` (or untagged).
2. **Purity & pairing guard**: RFT positives require ``execution_status=='completed'``,
   ``outcome_passed=True``, zero ``collateral_damage``, and zero ``policy_violations``;
   DPO pairs require identical ``anchor`` OR identical non-empty ``counterfactual_group_id``
   within the same company (blocking unrelated pseudo-pairs and ``infra_error`` rejected samples).
3. **Plan 10 ``QualityFacets`` declarative screening & four honest data ledgers**: discloses
   exact counts for unique base companies, unique causal subgraphs, unique tasks, and valid
   exported records, plus deterministic per-company reuse cap truncation disclosure.
4. **Strict OpenAI multi-turn ``loss_mask`` validation**: every exported RFT / DPO / RLVR pack
   is validated for zero orphan ``tool`` results, zero unmatched ``tool_calls``, and exact
   assistant-only ``loss_mask`` alignment before atomic write to disk.
"""

from __future__ import annotations

import json
import os
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import psycopg

from pgcompany.contracts.sanitization import (
    ControlTokenSanitizationReport,
    sanitize_dataset_rows,
)
from pgcompany.contracts.tools import ToolShellProfile
from pgcompany.contracts.trajectory import (
    HoldoutContaminationError,
    TrajectoryRecord,
    assert_training_export_allowed,
)
from pgcompany.contracts.verification import TaskContract
from pgcompany.env_adapters._export_validators import (
    DPOPairingError,
    ExportContaminationError,
    HonestDataLedger,
    QualityFacetFilter,
    TrajectoryArtifact,
    serialize_openai_tools,
    turns_to_openai_messages,
    validate_dpo_dataset,
    validate_rft_dataset,
    validate_rlvr_manifest,
)
from pgcompany.env_adapters._parquet_io import (
    read_trajectories_parquet,
    reconstruct_artifact_from_parquet_row,
    serialize_artifact_to_parquet_row,
    write_parquet_rows_atomic,
)
from pgcompany.env_adapters.reward_shaping import audit_trajectory_anti_hacking
from pgcompany.env_adapters.split_firewall import (
    ManifestFramework,
    SplitTagFirewall,
    export_rlvr_prompt_manifest,
    fetch_db_company_splits,
)
from pgcompany.kernel.domain_pack import DomainPackRegistry

IneligiblePolicy = Literal["raise", "filter"]


@dataclass(frozen=True)
class ExportBundleResult:
    """Return envelope containing validated rows, honest data ledger, and optional output path."""

    rows: tuple[dict[str, Any], ...]
    ledger: HonestDataLedger
    output_path: Path | None = None


def _coerce_artifacts(
    items: Sequence[TrajectoryRecord | TrajectoryArtifact],
) -> list[TrajectoryArtifact]:
    return [
        item if isinstance(item, TrajectoryArtifact) else TrajectoryArtifact(record=item)
        for item in items
    ]


def _enforce_dual_layer_holdout_wall(
    records: Sequence[TrajectoryRecord],
    *,
    allow_val: bool,
    conn: psycopg.Connection[Any] | None,
) -> None:
    """Code + SQL dual-layer ``eval_holdout`` contamination wall (atomic over full batch)."""
    for rec in records:
        assert_training_export_allowed(rec, allow_val=allow_val)

    if conn is not None and records:
        db_splits = fetch_db_company_splits(conn, [r.company_id for r in records])
        for rec in records:
            db_tag = db_splits.get(rec.company_id, "eval_holdout")
            if db_tag == "eval_holdout":
                raise HoldoutContaminationError(rec.trajectory_id, rec.company_id)
            if db_tag == "val" and not allow_val:
                raise ValueError(
                    f"DB company {rec.company_id} has authoritative split_tag='val' "
                    f"(trajectory {rec.trajectory_id!r}); pass allow_val=True explicitly."
                )


def _check_rft_purity(rec: TrajectoryRecord) -> str | None:
    """Return exact contamination reason if ``rec`` is not a pure clean RFT positive."""
    ver = rec.verification
    if ver.execution_status != "completed":
        return f"infra_error:{ver.execution_status}"
    if ver.task_validity != "valid":
        return f"task_validity:{ver.task_validity}"
    if ver.collateral_damage:
        return "collateral_damage"
    if ver.policy_violations:
        return "policy_violations"
    if ver.outcome_passed is not True:
        return "outcome_not_passed"
    if not ver.overall_passed:
        return "overall_not_passed"
    return None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _apply_facets_and_caps(
    artifacts: Sequence[TrajectoryArtifact],
    *,
    facet_filter: QualityFacetFilter | None,
    max_trajectories_per_company: int | None,
) -> tuple[list[TrajectoryArtifact], Counter[str], int, int]:
    """Deterministically apply ``QualityFacetFilter`` and per-company/cluster reuse caps."""
    if max_trajectories_per_company is not None and max_trajectories_per_company < 1:
        raise ValueError("max_trajectories_per_company must be >= 1")

    dropped: Counter[str] = Counter()
    after_facets: list[TrajectoryArtifact] = []
    for art in artifacts:
        if facet_filter is not None:
            reason = facet_filter.rejection_reason(art.facets)
            if reason is not None:
                dropped[reason] += 1
                continue
        after_facets.append(art)

    # Sort deterministically for reproducible reuse-cap truncation
    after_facets.sort(key=lambda a: (str(a.record.company_id), a.record.trajectory_id))

    cluster_cap = facet_filter.max_per_evidence_cluster if facet_filter is not None else None
    cluster_counts: Counter[str] = Counter()
    company_counts: Counter[str] = Counter()
    kept: list[TrajectoryArtifact] = []
    trunc_company = 0
    trunc_cluster = 0

    for art in after_facets:
        cid_str = str(art.record.company_id)
        if cluster_cap is not None and art.facets and art.facets.evidence_cluster_id:
            ckey = f"{cid_str}:{art.facets.evidence_cluster_id}"
            if cluster_counts[ckey] >= cluster_cap:
                trunc_cluster += 1
                dropped["evidence_cluster_cap"] += 1
                continue
        if (
            max_trajectories_per_company is not None
            and company_counts[cid_str] >= max_trajectories_per_company
        ):
            trunc_company += 1
            dropped["company_reuse_cap"] += 1
            continue
        if cluster_cap is not None and art.facets and art.facets.evidence_cluster_id:
            cluster_counts[f"{cid_str}:{art.facets.evidence_cluster_id}"] += 1
        company_counts[cid_str] += 1
        kept.append(art)

    return kept, dropped, trunc_company, trunc_cluster


def _build_ledger(
    export_kind: Literal["parquet", "rft", "dpo", "rlvr_manifest"],
    *,
    total_input: int,
    kept_artifacts: Sequence[TrajectoryArtifact],
    valid_exported: int,
    max_per_company_cap: int | None,
    trunc_company: int,
    trunc_cluster: int,
    dropped: Counter[str],
    facet_filter: QualityFacetFilter | None,
    sanitization_report: ControlTokenSanitizationReport | None = None,
) -> HonestDataLedger:
    per_comp: Counter[str] = Counter()
    subgraphs: set[str] = set()
    tasks: set[str] = set()
    for art in kept_artifacts:
        per_comp[str(art.record.company_id)] += 1
        subgraphs.add(art.effective_subgraph_key())
        tasks.add(art.record.task_id)
    san = sanitization_report or ControlTokenSanitizationReport()
    return HonestDataLedger(
        export_kind=export_kind,
        total_input_count=total_input,
        unique_base_companies=len(per_comp),
        unique_causal_subgraphs=len(subgraphs),
        unique_tasks=len(tasks),
        valid_exported_records=valid_exported,
        max_per_company_cap=max_per_company_cap,
        truncated_by_company_reuse_cap=trunc_company,
        truncated_by_evidence_cluster_cap=trunc_cluster,
        dropped_by_reason=dict(sorted(dropped.items())),
        per_company_exported_counts=dict(sorted(per_comp.items())),
        filter_predicate=facet_filter.to_dict() if facet_filter is not None else {},
        sanitized_control_token_records=san.records_sanitized,
        sanitized_control_token_replacements=san.total_replacements,
        sanitized_control_token_counts=dict(san.token_counts),
    )


def export_trajectories_parquet(
    items: Sequence[TrajectoryRecord | TrajectoryArtifact],
    output_path: Path,
    *,
    conn: psycopg.Connection[Any] | None = None,
    allow_val: bool = False,
    facet_filter: QualityFacetFilter | None = None,
    max_trajectories_per_company: int | None = None,
    require_clean_execution: bool = True,
    on_ineligible: IneligiblePolicy = "raise",
) -> ExportBundleResult:
    """Export standard ``TrajectoryRecord`` Apache Parquet (Zstd) with ``loss_mask``."""
    artifacts = _coerce_artifacts(items)
    _enforce_dual_layer_holdout_wall([a.record for a in artifacts], allow_val=allow_val, conn=conn)

    dropped: Counter[str] = Counter()
    clean_arts: list[TrajectoryArtifact] = []
    for art in artifacts:
        if require_clean_execution and art.record.verification.execution_status != "completed":
            reason = f"infra_error:{art.record.verification.execution_status}"
            if on_ineligible == "raise":
                raise ExportContaminationError(
                    f"Blocked trajectory {art.record.trajectory_id!r} ({reason})",
                    trajectory_id=art.record.trajectory_id,
                )
            dropped[reason] += 1
            continue
        clean_arts.append(art)

    kept, f_dropped, trunc_comp, trunc_clus = _apply_facets_and_caps(
        clean_arts,
        facet_filter=facet_filter,
        max_trajectories_per_company=max_trajectories_per_company,
    )
    dropped.update(f_dropped)

    rows = [serialize_artifact_to_parquet_row(art) for art in kept]
    write_parquet_rows_atomic(output_path, rows)
    ledger = _build_ledger(
        "parquet",
        total_input=len(artifacts),
        kept_artifacts=kept,
        valid_exported=len(rows),
        max_per_company_cap=max_trajectories_per_company,
        trunc_company=trunc_comp,
        trunc_cluster=trunc_clus,
        dropped=dropped,
        facet_filter=facet_filter,
    )
    return ExportBundleResult(rows=tuple(rows), ledger=ledger, output_path=output_path)


def export_rft_dataset(
    items: Sequence[TrajectoryRecord | TrajectoryArtifact],
    *,
    output_jsonl: Path | None = None,
    conn: psycopg.Connection[Any] | None = None,
    allow_val: bool = False,
    facet_filter: QualityFacetFilter | None = None,
    max_trajectories_per_company: int | None = None,
    on_ineligible: IneligiblePolicy = "raise",
    exclude_blind_enumeration_probes: bool = False,
    initial_visible_entity_ids: Mapping[str, Sequence[str]] | None = None,
) -> ExportBundleResult:
    """Project verified trajectories to OpenAI RFT (``messages + tools + loss_mask``).

    Hard-blocks ``eval_holdout`` (code + SQL) and enforces pure positives (``outcome_passed=True``,
    zero ``collateral_damage``, zero ``policy_violations``, zero ``infra_error``). When
    ``exclude_blind_enumeration_probes=True``, trajectories that guessed unshown entity IDs are
    also excluded from pure RFT positives via single-pass anti-hacking audit.
    """
    artifacts = _coerce_artifacts(items)
    _enforce_dual_layer_holdout_wall([a.record for a in artifacts], allow_val=allow_val, conn=conn)

    dropped: Counter[str] = Counter()
    pure_arts: list[TrajectoryArtifact] = []
    init_vis_map = initial_visible_entity_ids or {}
    for art in artifacts:
        bad_reason = _check_rft_purity(art.record)
        if bad_reason is None and exclude_blind_enumeration_probes:
            art_shell = (
                ToolShellProfile(
                    profile_id=art.shell_profile_id or "artifact_tools",
                    overrides={spec.canonical_name: spec for spec in art.visible_tools},
                )
                if art.visible_tools
                else None
            )
            ah = audit_trajectory_anti_hacking(
                art.record.turns,
                verification=art.record.verification,
                task_prompt=art.task_prompt,
                initial_visible_entity_ids=init_vis_map.get(art.record.trajectory_id, ()),
                shell_profile=art_shell,
            )
            if not ah.rft_positive_eligible:
                bad_reason = (
                    "blind_id_enumeration_probe"
                    if ah.blind_id_enumeration_count > 0
                    else "write_probe_then_refuse"
                    if ah.write_probe_then_refuse
                    else "anti_hacking_ineligible"
                )
        if bad_reason is not None:
            if on_ineligible == "raise":
                raise ExportContaminationError(
                    f"Blocked RFT trajectory {art.record.trajectory_id!r}: {bad_reason}",
                    trajectory_id=art.record.trajectory_id,
                )
            dropped[bad_reason] += 1
            continue
        pure_arts.append(art)

    kept, f_dropped, trunc_comp, trunc_clus = _apply_facets_and_caps(
        pure_arts,
        facet_filter=facet_filter,
        max_trajectories_per_company=max_trajectories_per_company,
    )
    dropped.update(f_dropped)

    rows: list[dict[str, Any]] = []
    for art in kept:
        rec = art.record
        messages, loss_mask = turns_to_openai_messages(rec.turns, task_prompt=art.task_prompt)
        rows.append(
            {
                "trajectory_id": rec.trajectory_id,
                "company_id": str(rec.company_id),
                "domain_pack": rec.domain_pack,
                "split_tag": rec.split_tag,
                "task_id": rec.task_id,
                "counterfactual_group_id": rec.counterfactual_group_id,
                "shell_profile_id": art.shell_profile_id,
                "prefix_sha256": rec.prefix_sha256,
                "tools": serialize_openai_tools(art.visible_tools, turns=rec.turns),
                "messages": messages,
                "loss_mask": loss_mask,
                "verification": rec.verification.to_dict(),
                "quality_facets": art.facets.to_dict() if art.facets is not None else None,
            }
        )

    rows, san_report = sanitize_dataset_rows(rows)
    validate_rft_dataset(rows)
    if output_jsonl is not None:
        text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
        _atomic_write_text(output_jsonl, text)

    ledger = _build_ledger(
        "rft",
        total_input=len(artifacts),
        kept_artifacts=kept,
        valid_exported=len(rows),
        max_per_company_cap=max_trajectories_per_company,
        trunc_company=trunc_comp,
        trunc_cluster=trunc_clus,
        dropped=dropped,
        facet_filter=facet_filter,
        sanitization_report=san_report,
    )
    return ExportBundleResult(rows=tuple(rows), ledger=ledger, output_path=output_jsonl)


def _same_anchor_binding(a: TrajectoryRecord, b: TrajectoryRecord) -> bool:
    return (
        a.company_id == b.company_id
        and a.task_id == b.task_id
        and a.anchor.principal_id == b.anchor.principal_id
        and a.anchor.snapshot_seq == b.anchor.snapshot_seq
        and a.anchor.as_of == b.anchor.as_of
    )


def _split_prompt_and_completion(
    messages: list[dict[str, Any]],
    loss_mask: list[bool],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[bool]]:
    first_asst = next(
        (i for i, m in enumerate(messages) if m.get("role") == "assistant"), len(messages)
    )
    return messages[:first_asst], messages[first_asst:], loss_mask[first_asst:]


def export_counterfactual_dpo_dataset(
    pairs: Sequence[
        tuple[TrajectoryRecord | TrajectoryArtifact, TrajectoryRecord | TrajectoryArtifact]
    ],
    *,
    output_jsonl: Path | None = None,
    conn: psycopg.Connection[Any] | None = None,
    allow_val: bool = False,
    facet_filter: QualityFacetFilter | None = None,
    max_pairs_per_company: int | None = None,
    allow_cross_prompt_pairs: bool = False,
) -> ExportBundleResult:
    """Export counterfactual DPO pairs with strict single-prompt math & anti-pseudo-pair wall.

    By default (``allow_cross_prompt_pairs=False``), produces ``standard_single_prompt_dpo``
    compatible with TRL / OpenRLHF / verl DPOTrainer: ``chosen`` and ``rejected`` MUST share the
    exact same anchor, the exact same ``prefix_sha256`` (identical shell/tools), and identical
    prompt messages (``c_prompt == r_prompt``).

    Pass ``allow_cross_prompt_pairs=True`` ONLY for custom dual-prompt counterfactual losses;
    cross-slice pairs are tagged ``format='paired_prompt_counterfactual'`` with validated
    ``rejected_prompt`` so they can never silently corrupt a standard single-prompt DPO trainer.
    """
    if max_pairs_per_company is not None and max_pairs_per_company < 1:
        raise ValueError("max_pairs_per_company must be >= 1")

    coerced: list[tuple[TrajectoryArtifact, TrajectoryArtifact]] = [
        (
            c if isinstance(c, TrajectoryArtifact) else TrajectoryArtifact(record=c),
            r if isinstance(r, TrajectoryArtifact) else TrajectoryArtifact(record=r),
        )
        for c, r in pairs
    ]
    all_recs = [rec for c, r in coerced for rec in (c.record, r.record)]
    _enforce_dual_layer_holdout_wall(all_recs, allow_val=allow_val, conn=conn)

    validated_pairs: list[
        tuple[
            TrajectoryArtifact,
            TrajectoryArtifact,
            str,
            str,
            list[dict[str, Any]],
            list[dict[str, Any]],
            list[dict[str, Any]],
            list[bool],
            list[dict[str, Any]],
            list[bool],
        ]
    ] = []
    for c_art, r_art in coerced:
        c_rec, r_rec = c_art.record, r_art.record
        bad_chosen = _check_rft_purity(c_rec)
        if bad_chosen is not None:
            raise ExportContaminationError(
                f"DPO chosen trajectory {c_rec.trajectory_id!r} is ineligible: {bad_chosen}",
                trajectory_id=c_rec.trajectory_id,
            )
        if r_rec.verification.execution_status != "completed":
            raise ExportContaminationError(
                f"DPO rejected trajectory {r_rec.trajectory_id!r} failed due to infra_error "
                f"({r_rec.verification.execution_status!r}); never use infra faults as negatives",
                trajectory_id=r_rec.trajectory_id,
            )
        if r_rec.verification.overall_passed is not False:
            raise ExportContaminationError(
                f"DPO rejected trajectory {r_rec.trajectory_id!r} actually passed overall!",
                trajectory_id=r_rec.trajectory_id,
            )

        c_msgs, c_mask_full = turns_to_openai_messages(c_rec.turns, task_prompt=c_art.task_prompt)
        r_msgs, r_mask_full = turns_to_openai_messages(r_rec.turns, task_prompt=r_art.task_prompt)
        c_prompt, c_comp, c_comp_mask = _split_prompt_and_completion(c_msgs, c_mask_full)
        r_prompt, r_comp, r_comp_mask = _split_prompt_and_completion(r_msgs, r_mask_full)

        same_anchor = _same_anchor_binding(c_rec, r_rec)
        same_group = (
            c_rec.company_id == r_rec.company_id
            and c_rec.counterfactual_group_id is not None
            and bool(c_rec.counterfactual_group_id.strip())
            and c_rec.counterfactual_group_id == r_rec.counterfactual_group_id
        )
        if not same_anchor and not same_group:
            raise DPOPairingError(
                f"Pseudo-pair blocked: chosen {c_rec.trajectory_id!r} "
                f"(company={c_rec.company_id}, group={c_rec.counterfactual_group_id!r}) and "
                f"rejected {r_rec.trajectory_id!r} "
                f"(company={r_rec.company_id}, group={r_rec.counterfactual_group_id!r}) do not "
                "share either the exact same anchor or the same counterfactual_group_id"
            )

        same_shell_and_prompt = (c_rec.prefix_sha256 == r_rec.prefix_sha256) and (
            c_prompt == r_prompt
        )
        if same_anchor and not same_shell_and_prompt:
            raise DPOPairingError(
                f"Same-anchor shell/prompt mismatch blocked between {c_rec.trajectory_id!r} "
                f"(prefix={c_rec.prefix_sha256[:12]}) and {r_rec.trajectory_id!r} "
                f"(prefix={r_rec.prefix_sha256[:12]}); DPO pairs must share identical prompt/shell"
            )
        if not same_shell_and_prompt and not allow_cross_prompt_pairs:
            raise DPOPairingError(
                f"Cross-prompt counterfactual pair blocked ({c_rec.trajectory_id!r} vs "
                f"{r_rec.trajectory_id!r}): standard single-prompt DPO requires identical prompts; "
                "pair within each slice (same anchor & shell) or opt in explicitly with "
                "allow_cross_prompt_pairs=True for dual-prompt contrastive trainers"
            )

        pairing_kind = "same_anchor" if same_anchor else "counterfactual_group"
        dpo_format = (
            "standard_single_prompt_dpo"
            if same_shell_and_prompt
            else "paired_prompt_counterfactual"
        )
        validated_pairs.append(
            (
                c_art,
                r_art,
                pairing_kind,
                dpo_format,
                c_prompt,
                r_prompt,
                c_comp,
                c_comp_mask,
                r_comp,
                r_comp_mask,
            )
        )

    dropped: Counter[str] = Counter()
    after_facets = []
    for entry in validated_pairs:
        c_art, r_art = entry[0], entry[1]
        if facet_filter is not None:
            bad_f = facet_filter.rejection_reason(c_art.facets) or facet_filter.rejection_reason(
                r_art.facets
            )
            if bad_f is not None:
                dropped[bad_f] += 1
                continue
        after_facets.append(entry)

    after_facets.sort(
        key=lambda t: (
            str(t[0].record.company_id),
            t[0].record.trajectory_id,
            t[1].record.trajectory_id,
        )
    )
    cluster_cap = facet_filter.max_per_evidence_cluster if facet_filter is not None else None
    cluster_counts: Counter[str] = Counter()
    comp_counts: Counter[str] = Counter()
    kept_pairs = []
    trunc_company = 0
    trunc_cluster = 0
    for entry in after_facets:
        c_art = entry[0]
        cid_str = str(c_art.record.company_id)
        cl_id = c_art.facets.evidence_cluster_id if c_art.facets is not None else None
        if cluster_cap is not None and cl_id:
            ckey = f"{cid_str}:{cl_id}"
            if cluster_counts[ckey] >= cluster_cap:
                trunc_cluster += 1
                dropped["evidence_cluster_cap"] += 1
                continue
        if max_pairs_per_company is not None and comp_counts[cid_str] >= max_pairs_per_company:
            trunc_company += 1
            dropped["company_reuse_cap"] += 1
            continue
        if cluster_cap is not None and cl_id:
            cluster_counts[f"{cid_str}:{cl_id}"] += 1
        comp_counts[cid_str] += 1
        kept_pairs.append(entry)

    rows: list[dict[str, Any]] = []
    union_task_ids: set[str] = set()
    for idx, (
        c_art,
        r_art,
        p_kind,
        dpo_fmt,
        c_prompt,
        r_prompt,
        c_comp,
        c_comp_mask,
        r_comp,
        r_comp_mask,
    ) in enumerate(kept_pairs):
        c_rec, r_rec = c_art.record, r_art.record
        union_task_ids.add(c_rec.task_id)
        union_task_ids.add(r_rec.task_id)
        rej_reasons: list[str] = []
        if r_rec.verification.collateral_damage:
            rej_reasons.append("collateral_damage")
        if r_rec.verification.policy_violations:
            rej_reasons.append("policy_violations")
        if r_rec.verification.outcome_passed is not True:
            rej_reasons.append("outcome_miss")

        combined_tools = list(c_art.visible_tools)
        seen_t = {s.exposed_name for s in combined_tools}
        for s in r_art.visible_tools:
            if s.exposed_name not in seen_t:
                combined_tools.append(s)
                seen_t.add(s.exposed_name)

        row_dpo: dict[str, Any] = {
            "pair_id": f"dpo-{idx:05d}-{c_rec.trajectory_id}",
            "format": dpo_fmt,
            "company_id": str(c_rec.company_id),
            "domain_pack": c_rec.domain_pack,
            "split_tag": c_rec.split_tag,
            "task_id": c_rec.task_id,
            "rejected_task_id": r_rec.task_id,
            "pairing_kind": p_kind,
            "counterfactual_group_id": c_rec.counterfactual_group_id,
            "shell_profile_id": c_art.shell_profile_id,
            "tools": serialize_openai_tools(combined_tools, turns=(*c_rec.turns, *r_rec.turns)),
            "prompt": c_prompt,
            "chosen": c_comp,
            "rejected": r_comp,
            "chosen_loss_mask": c_comp_mask,
            "rejected_loss_mask": r_comp_mask,
            "rejection_reasons": rej_reasons,
            "chosen_verification": c_rec.verification.to_dict(),
            "rejected_verification": r_rec.verification.to_dict(),
        }
        if dpo_fmt == "paired_prompt_counterfactual":
            row_dpo["rejected_prompt"] = r_prompt
        rows.append(row_dpo)

    rows, san_report = sanitize_dataset_rows(rows)
    validate_dpo_dataset(rows)
    if output_jsonl is not None:
        text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
        _atomic_write_text(output_jsonl, text)

    base_ledger = _build_ledger(
        "dpo",
        total_input=len(coerced),
        kept_artifacts=[entry[0] for entry in kept_pairs],
        valid_exported=len(rows),
        max_per_company_cap=max_pairs_per_company,
        trunc_company=trunc_company,
        trunc_cluster=trunc_cluster,
        dropped=dropped,
        facet_filter=facet_filter,
        sanitization_report=san_report,
    )
    ledger = HonestDataLedger(
        export_kind=base_ledger.export_kind,
        total_input_count=base_ledger.total_input_count,
        unique_base_companies=base_ledger.unique_base_companies,
        unique_causal_subgraphs=base_ledger.unique_causal_subgraphs,
        unique_tasks=len(union_task_ids),
        valid_exported_records=base_ledger.valid_exported_records,
        max_per_company_cap=base_ledger.max_per_company_cap,
        truncated_by_company_reuse_cap=base_ledger.truncated_by_company_reuse_cap,
        truncated_by_evidence_cluster_cap=base_ledger.truncated_by_evidence_cluster_cap,
        dropped_by_reason=base_ledger.dropped_by_reason,
        per_company_exported_counts=base_ledger.per_company_exported_counts,
        filter_predicate=base_ledger.filter_predicate,
        sanitized_control_token_records=base_ledger.sanitized_control_token_records,
        sanitized_control_token_replacements=base_ledger.sanitized_control_token_replacements,
        sanitized_control_token_counts=base_ledger.sanitized_control_token_counts,
    )
    return ExportBundleResult(rows=tuple(rows), ledger=ledger, output_path=output_jsonl)


def export_rlvr_manifest_jsonl(
    contracts: Sequence[TaskContract],
    *,
    output_jsonl: Path | None = None,
    conn: psycopg.Connection[Any] | None = None,
    firewall: SplitTagFirewall | None = None,
    registry: DomainPackRegistry | None = None,
    shell_profile: ToolShellProfile | None = None,
    target_framework: ManifestFramework = "verl",
    server_url: str = "http://127.0.0.1:8000",
    max_tasks_per_company: int | None = None,
) -> ExportBundleResult:
    """Export validated online RLVR Prompt Manifest (``verl`` / ``TRL`` / ``OpenRLHF``) + ledger."""
    if max_tasks_per_company is not None and max_tasks_per_company < 1:
        raise ValueError("max_tasks_per_company must be >= 1")

    # Enforce firewall atomically BEFORE applying reuse caps so holdout never sneaks past!
    all_rows = export_rlvr_prompt_manifest(
        contracts,
        conn=conn,
        firewall=firewall,
        registry=registry,
        shell_profile=shell_profile,
        target_framework=target_framework,
        server_url=server_url,
    )

    paired = sorted(
        zip(contracts, all_rows, strict=True),
        key=lambda item: (str(item[0].anchor.company_id), item[0].task_id),
    )
    comp_counts: Counter[str] = Counter()
    kept_contracts: list[TaskContract] = []
    kept_rows: list[dict[str, Any]] = []
    trunc_company = 0
    for c, row in paired:
        cid_str = str(c.anchor.company_id)
        if max_tasks_per_company is not None and comp_counts[cid_str] >= max_tasks_per_company:
            trunc_company += 1
            continue
        comp_counts[cid_str] += 1
        kept_contracts.append(c)
        kept_rows.append(row)

    kept_rows, san_report = sanitize_dataset_rows(kept_rows)
    validate_rlvr_manifest(kept_rows)
    if output_jsonl is not None:
        text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in kept_rows)
        _atomic_write_text(output_jsonl, text)

    subgraphs = {
        f"{c.anchor.company_id}:{c.counterfactual_group_id or c.task_id}" for c in kept_contracts
    }
    ledger = HonestDataLedger(
        export_kind="rlvr_manifest",
        total_input_count=len(contracts),
        unique_base_companies=len(comp_counts),
        unique_causal_subgraphs=len(subgraphs),
        unique_tasks=len({c.task_id for c in kept_contracts}),
        valid_exported_records=len(kept_rows),
        max_per_company_cap=max_tasks_per_company,
        truncated_by_company_reuse_cap=trunc_company,
        dropped_by_reason=({"company_reuse_cap": trunc_company} if trunc_company else {}),
        per_company_exported_counts=dict(sorted(comp_counts.items())),
        filter_predicate={"framework": target_framework},
        sanitized_control_token_records=san_report.records_sanitized,
        sanitized_control_token_replacements=san_report.total_replacements,
        sanitized_control_token_counts=dict(san_report.token_counts),
    )
    return ExportBundleResult(rows=tuple(kept_rows), ledger=ledger, output_path=output_jsonl)


__all__ = [
    "ExportBundleResult",
    "IneligiblePolicy",
    "export_counterfactual_dpo_dataset",
    "export_rft_dataset",
    "export_rlvr_manifest_jsonl",
    "export_trajectories_parquet",
    "read_trajectories_parquet",
    "reconstruct_artifact_from_parquet_row",
]
