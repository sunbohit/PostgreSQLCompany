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
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import psycopg
import pyarrow as pa
import pyarrow.parquet as pq

from pgcompany.contracts.hashing import canonical_json_bytes
from pgcompany.contracts.tools import ToolShellProfile, ToolShellSpec
from pgcompany.contracts.trajectory import (
    HoldoutContaminationError,
    TrajectoryRecord,
    TurnRecord,
    assert_training_export_allowed,
)
from pgcompany.contracts.verification import TaskContract
from pgcompany.env_adapters._export_validators import (
    DPOPairingError,
    ExportContaminationError,
    HonestDataLedger,
    QualityFacetFilter,
    TrajectoryArtifact,
    validate_dpo_dataset,
    validate_rft_dataset,
    validate_rlvr_manifest,
)
from pgcompany.env_adapters.split_firewall import (
    ManifestFramework,
    SplitTagFirewall,
    export_rlvr_prompt_manifest,
    fetch_db_company_splits,
)
from pgcompany.kernel.domain_pack import DomainPackRegistry

IneligiblePolicy = Literal["raise", "filter"]

_PARQUET_SCHEMA = pa.schema(
    [
        ("trajectory_id", pa.string()),
        ("company_id", pa.string()),
        ("domain_pack", pa.string()),
        ("split_tag", pa.string()),
        ("data_provenance", pa.string()),
        ("task_id", pa.string()),
        ("counterfactual_group_id", pa.string()),
        ("causal_subgraph_id", pa.string()),
        ("shell_profile_id", pa.string()),
        ("prefix_sha256", pa.string()),
        ("task_prompt", pa.string()),
        ("anchor_json", pa.string()),
        ("turns_json", pa.string()),
        ("producers", pa.list_(pa.string())),
        ("loss_mask", pa.list_(pa.bool_())),
        ("verification_json", pa.string()),
        ("quality_facets_json", pa.string()),
        ("outcome_passed", pa.bool_()),
        ("outcome_score", pa.float64()),
        ("overall_passed", pa.bool_()),
        ("collateral_damage_count", pa.int32()),
        ("policy_violation_count", pa.int32()),
    ]
)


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


def _turns_to_openai_messages(
    turns: Sequence[TurnRecord],
    *,
    task_prompt: str = "",
) -> tuple[list[dict[str, Any]], list[bool]]:
    """Convert ``TurnRecord`` sequence into OpenAI ``messages`` + exact ``loss_mask``."""
    messages: list[dict[str, Any]] = []
    loss_mask: list[bool] = []
    call_seq = 0
    pending_call_id: str | None = None
    injected_prompt = False

    for turn in turns:
        if turn.producer == "system_prompt":
            messages.append({"role": "system", "content": turn.content_text})
            loss_mask.append(False)
            continue

        if turn.producer == "env_returned" and turn.role == "user":
            content = turn.content_text
            if task_prompt.strip() and not injected_prompt and task_prompt.strip() not in content:
                content = f"{task_prompt.strip()}\n\n{content}"
                injected_prompt = True
            messages.append({"role": "user", "content": content})
            loss_mask.append(False)
            continue

        if turn.producer == "agent_generated":
            if turn.tool_name is not None:
                call_seq += 1
                call_id = f"call_{call_seq:04d}"
                pending_call_id = call_id
                if turn.tool_arguments is not None:
                    args_json = canonical_json_bytes(turn.tool_arguments).decode("utf-8")
                else:
                    args_json = turn.content_text if turn.content_text.strip() else "{}"
                messages.append(
                    {
                        "role": "assistant",
                        "content": turn.content_text,
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": turn.tool_name,
                                    "arguments": args_json,
                                },
                            }
                        ],
                    }
                )
            else:
                messages.append({"role": "assistant", "content": turn.content_text})
            loss_mask.append(True)
            continue

        if turn.producer == "env_returned" and turn.role == "tool":
            # Pair with immediately preceding assistant tool_call (leave None if orphan so
            # strict validator catches it loudly instead of hiding misalignment!)
            msg_tool: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": pending_call_id or "",
                "name": turn.tool_name or "",
                "content": turn.content_text,
            }
            pending_call_id = None
            messages.append(msg_tool)
            loss_mask.append(False)
            continue

    return messages, loss_mask


def _serialize_openai_tools(tools: Sequence[ToolShellSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.exposed_name,
                "description": t.description,
                "parameters": t.parameters_schema,
            },
        }
        for t in tools
    ]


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


def _atomic_write_parquet(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{uuid.uuid4().hex[:8]}")
    try:
        pq.write_table(table, tmp, compression="zstd")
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
) -> HonestDataLedger:
    per_comp: Counter[str] = Counter()
    subgraphs: set[str] = set()
    tasks: set[str] = set()
    for art in kept_artifacts:
        per_comp[str(art.record.company_id)] += 1
        subgraphs.add(art.effective_subgraph_key())
        tasks.add(art.record.task_id)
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

    rows: list[dict[str, Any]] = []
    for art in kept:
        rec = art.record
        ver = rec.verification
        turns_payload = [
            {
                "turn_index": t.turn_index,
                "producer": t.producer,
                "role": t.role,
                "content_text": t.content_text,
                "tool_name": t.tool_name,
                "tool_arguments": t.tool_arguments,
                "tool_status": t.tool_receipt.status if t.tool_receipt else None,
                "tool_error_code": t.tool_receipt.error_code if t.tool_receipt else None,
                "tool_result": dict(t.tool_receipt.result) if t.tool_receipt else None,
                "token_ids": list(t.token_ids) if t.token_ids is not None else None,
                "logprobs": list(t.logprobs) if t.logprobs is not None else None,
            }
            for t in rec.turns
        ]
        rows.append(
            {
                "trajectory_id": rec.trajectory_id,
                "company_id": str(rec.company_id),
                "domain_pack": rec.domain_pack,
                "split_tag": rec.split_tag,
                "data_provenance": rec.data_provenance,
                "task_id": rec.task_id,
                "counterfactual_group_id": rec.counterfactual_group_id,
                "causal_subgraph_id": art.causal_subgraph_id,
                "shell_profile_id": art.shell_profile_id,
                "prefix_sha256": rec.prefix_sha256,
                "task_prompt": art.task_prompt,
                "anchor_json": json.dumps(rec.anchor.to_dict(), sort_keys=True),
                "turns_json": json.dumps(turns_payload, ensure_ascii=False, sort_keys=True),
                "producers": [t.producer for t in rec.turns],
                "loss_mask": [t.producer == "agent_generated" for t in rec.turns],
                "verification_json": json.dumps(ver.to_dict(), sort_keys=True),
                "quality_facets_json": (
                    json.dumps(art.facets.to_dict(), sort_keys=True)
                    if art.facets is not None
                    else None
                ),
                "outcome_passed": ver.outcome_passed,
                "outcome_score": ver.outcome_score,
                "overall_passed": ver.overall_passed,
                "collateral_damage_count": len(ver.collateral_damage),
                "policy_violation_count": len(ver.policy_violations),
            }
        )

    table = pa.Table.from_pylist(rows, schema=_PARQUET_SCHEMA)
    _atomic_write_parquet(output_path, table)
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


def read_trajectories_parquet(path: Path) -> list[dict[str, Any]]:
    """Read back an exported ``TrajectoryRecord`` Apache Parquet file as Python dicts."""
    table = pq.read_table(path)
    return [dict(r) for r in table.to_pylist()]


def export_rft_dataset(
    items: Sequence[TrajectoryRecord | TrajectoryArtifact],
    *,
    output_jsonl: Path | None = None,
    conn: psycopg.Connection[Any] | None = None,
    allow_val: bool = False,
    facet_filter: QualityFacetFilter | None = None,
    max_trajectories_per_company: int | None = None,
    on_ineligible: IneligiblePolicy = "raise",
) -> ExportBundleResult:
    """Project verified trajectories to OpenAI RFT (``messages + tools + loss_mask``).

    Hard-blocks ``eval_holdout`` (code + SQL) and enforces pure positives (``outcome_passed=True``,
    zero ``collateral_damage``, zero ``policy_violations``, zero ``infra_error``).
    """
    artifacts = _coerce_artifacts(items)
    _enforce_dual_layer_holdout_wall([a.record for a in artifacts], allow_val=allow_val, conn=conn)

    dropped: Counter[str] = Counter()
    pure_arts: list[TrajectoryArtifact] = []
    for art in artifacts:
        bad_reason = _check_rft_purity(art.record)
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
        messages, loss_mask = _turns_to_openai_messages(rec.turns, task_prompt=art.task_prompt)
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
                "tools": _serialize_openai_tools(art.visible_tools),
                "messages": messages,
                "loss_mask": loss_mask,
                "verification": rec.verification.to_dict(),
                "quality_facets": art.facets.to_dict() if art.facets is not None else None,
            }
        )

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
) -> ExportBundleResult:
    """Export counterfactual DPO (``prompt / chosen / rejected``) pairs with anti-pseudo-pair wall.

    Every ``(chosen, rejected)`` pair MUST:
    - Pass dual-layer ``eval_holdout`` wall (code + SQL);
    - Share either the exact same ``anchor`` OR the exact same non-empty
      ``counterfactual_group_id`` within the same ``company_id`` (else ``DPOPairingError``);
    - Have ``chosen`` cleanly passed (zero collateral/policy/infra issues) and ``rejected``
      cleanly completed & failed (``execution_status == 'completed'``, never ``infra_error``).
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

    validated_pairs: list[tuple[TrajectoryArtifact, TrajectoryArtifact, str]] = []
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

        if _same_anchor_binding(c_rec, r_rec):
            pairing_kind = "same_anchor"
        elif (
            c_rec.company_id == r_rec.company_id
            and c_rec.counterfactual_group_id is not None
            and c_rec.counterfactual_group_id.strip()
            and c_rec.counterfactual_group_id == r_rec.counterfactual_group_id
        ):
            pairing_kind = "counterfactual_group"
        else:
            raise DPOPairingError(
                f"Pseudo-pair blocked: chosen {c_rec.trajectory_id!r} "
                f"(company={c_rec.company_id}, group={c_rec.counterfactual_group_id!r}) and "
                f"rejected {r_rec.trajectory_id!r} "
                f"(company={r_rec.company_id}, group={r_rec.counterfactual_group_id!r}) do not "
                "share either the exact same anchor or the same counterfactual_group_id"
            )
        validated_pairs.append((c_art, r_art, pairing_kind))

    dropped: Counter[str] = Counter()
    after_facets: list[tuple[TrajectoryArtifact, TrajectoryArtifact, str]] = []
    for c_art, r_art, p_kind in validated_pairs:
        if facet_filter is not None:
            bad_f = facet_filter.rejection_reason(c_art.facets) or facet_filter.rejection_reason(
                r_art.facets
            )
            if bad_f is not None:
                dropped[bad_f] += 1
                continue
        after_facets.append((c_art, r_art, p_kind))

    after_facets.sort(
        key=lambda t: (
            str(t[0].record.company_id),
            t[0].record.trajectory_id,
            t[1].record.trajectory_id,
        )
    )
    comp_counts: Counter[str] = Counter()
    kept_pairs: list[tuple[TrajectoryArtifact, TrajectoryArtifact, str]] = []
    trunc_company = 0
    for item in after_facets:
        cid_str = str(item[0].record.company_id)
        if max_pairs_per_company is not None and comp_counts[cid_str] >= max_pairs_per_company:
            trunc_company += 1
            dropped["company_reuse_cap"] += 1
            continue
        comp_counts[cid_str] += 1
        kept_pairs.append(item)

    rows: list[dict[str, Any]] = []
    for idx, (c_art, r_art, p_kind) in enumerate(kept_pairs):
        c_rec, r_rec = c_art.record, r_art.record
        c_msgs, c_mask_full = _turns_to_openai_messages(c_rec.turns, task_prompt=c_art.task_prompt)
        r_msgs, r_mask_full = _turns_to_openai_messages(r_rec.turns, task_prompt=r_art.task_prompt)
        c_prompt, c_comp, c_comp_mask = _split_prompt_and_completion(c_msgs, c_mask_full)
        r_prompt, r_comp, r_comp_mask = _split_prompt_and_completion(r_msgs, r_mask_full)

        rej_reasons: list[str] = []
        if r_rec.verification.collateral_damage:
            rej_reasons.append("collateral_damage")
        if r_rec.verification.policy_violations:
            rej_reasons.append("policy_violations")
        if r_rec.verification.outcome_passed is not True:
            rej_reasons.append("outcome_miss")

        row_dpo: dict[str, Any] = {
            "pair_id": f"dpo-{idx:05d}-{c_rec.trajectory_id}",
            "company_id": str(c_rec.company_id),
            "domain_pack": c_rec.domain_pack,
            "split_tag": c_rec.split_tag,
            "task_id": c_rec.task_id,
            "rejected_task_id": r_rec.task_id,
            "pairing_kind": p_kind,
            "counterfactual_group_id": c_rec.counterfactual_group_id,
            "shell_profile_id": c_art.shell_profile_id,
            "tools": _serialize_openai_tools(c_art.visible_tools),
            "prompt": c_prompt,
            "chosen": c_comp,
            "rejected": r_comp,
            "chosen_loss_mask": c_comp_mask,
            "rejected_loss_mask": r_comp_mask,
            "rejection_reasons": rej_reasons,
            "chosen_verification": c_rec.verification.to_dict(),
            "rejected_verification": r_rec.verification.to_dict(),
        }
        if r_prompt != c_prompt:
            row_dpo["rejected_prompt"] = r_prompt
        rows.append(row_dpo)

    validate_dpo_dataset(rows)
    if output_jsonl is not None:
        text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
        _atomic_write_text(output_jsonl, text)

    ledger = _build_ledger(
        "dpo",
        total_input=len(coerced),
        kept_artifacts=[c for c, _r, _k in kept_pairs],
        valid_exported=len(rows),
        max_per_company_cap=max_pairs_per_company,
        trunc_company=trunc_company,
        trunc_cluster=0,
        dropped=dropped,
        facet_filter=facet_filter,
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
]
