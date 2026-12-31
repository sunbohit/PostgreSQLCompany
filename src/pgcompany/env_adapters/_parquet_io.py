"""Lazy-loaded Apache Parquet (Zstd) I/O & lossless ``TrajectoryArtifact`` round-trip (TC-P3).

Isolates the optional ``pyarrow`` dependency behind function-level lazy imports so
``import pgcompany.env_adapters`` works cleanly even in minimal ``pgcompany[core]`` installs
without ``pyarrow`` (only Apache Parquet read/write requires ``pip install 'pgcompany[env]'``).
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from pgcompany.contracts.tools import ToolExecutionReceipt, ToolShellSpec
from pgcompany.contracts.trajectory import InfraErrorInfo, TrajectoryRecord, TurnRecord
from pgcompany.contracts.verification import CheckDetail, TaskAnchor, VerificationResult
from pgcompany.env_adapters._export_validators import QualityFacets, TrajectoryArtifact


def _require_pyarrow() -> tuple[Any, Any]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Apache Parquet trajectory I/O requires optional dependency 'pyarrow'. "
            "Install it with: pip install 'pgcompany[env]'"
        ) from exc
    return pa, pq


def _build_parquet_schema(pa: Any) -> Any:
    return pa.schema(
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
            ("visible_tools_json", pa.string()),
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


def serialize_artifact_to_parquet_row(art: TrajectoryArtifact) -> dict[str, Any]:
    """Serialize one ``TrajectoryArtifact`` into a lossless Parquet row dict."""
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
            "tool_command_id": t.tool_receipt.command_id if t.tool_receipt else None,
            "tool_canonical_name": t.tool_receipt.canonical_tool_name if t.tool_receipt else None,
            "tool_status": t.tool_receipt.status if t.tool_receipt else None,
            "tool_commit_seq": t.tool_receipt.commit_seq if t.tool_receipt else None,
            "tool_error_code": t.tool_receipt.error_code if t.tool_receipt else None,
            "tool_message": t.tool_receipt.message if t.tool_receipt else None,
            "tool_result": dict(t.tool_receipt.result) if t.tool_receipt else None,
            "tool_replayed": t.tool_receipt.replayed if t.tool_receipt else None,
            "infra_error": (
                {
                    "error_type": t.infra_error.error_type,
                    "message": t.infra_error.message,
                    "retryable": t.infra_error.retryable,
                }
                if t.infra_error is not None
                else None
            ),
            "snapshot_seq": t.snapshot_seq,
            "at_sim_time": t.at_sim_time.isoformat() if t.at_sim_time is not None else None,
            "token_ids": list(t.token_ids) if t.token_ids is not None else None,
            "logprobs": list(t.logprobs) if t.logprobs is not None else None,
        }
        for t in rec.turns
    ]
    tools_payload = [
        {
            "canonical_name": s.canonical_name,
            "exposed_name": s.exposed_name,
            "description": s.description,
            "parameters_schema": s.parameters_schema,
            "arg_map": dict(s.arg_map),
        }
        for s in art.visible_tools
    ]
    return {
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
        "visible_tools_json": json.dumps(tools_payload, ensure_ascii=False, sort_keys=True),
        "anchor_json": json.dumps(rec.anchor.to_dict(), sort_keys=True),
        "turns_json": json.dumps(turns_payload, ensure_ascii=False, sort_keys=True),
        "producers": [t.producer for t in rec.turns],
        "loss_mask": [t.producer == "agent_generated" for t in rec.turns],
        "verification_json": json.dumps(ver.to_dict(), sort_keys=True),
        "quality_facets_json": (
            json.dumps(art.facets.to_dict(), sort_keys=True) if art.facets is not None else None
        ),
        "outcome_passed": ver.outcome_passed,
        "outcome_score": ver.outcome_score,
        "overall_passed": ver.overall_passed,
        "collateral_damage_count": len(ver.collateral_damage),
        "policy_violation_count": len(ver.policy_violations),
    }


def write_parquet_rows_atomic(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Atomically write ``rows`` to a Zstd-compressed Apache Parquet file."""
    pa, pq = _require_pyarrow()
    schema = _build_parquet_schema(pa)
    table = pa.Table.from_pylist(list(rows), schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{uuid.uuid4().hex[:8]}")
    try:
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def read_trajectories_parquet(path: Path) -> list[dict[str, Any]]:
    """Read back an exported ``TrajectoryRecord`` Apache Parquet file as Python dicts."""
    _pa, pq = _require_pyarrow()
    table = pq.read_table(path)
    return [dict(r) for r in table.to_pylist()]


def reconstruct_artifact_from_parquet_row(row: Mapping[str, Any]) -> TrajectoryArtifact:
    """Losslessly reconstruct a ``TrajectoryArtifact`` (incl. tools & prompt) from a Parquet row."""
    cid = UUID(str(row["company_id"]))
    anchor = TaskAnchor.from_dict(json.loads(str(row["anchor_json"])))
    raw_ver = json.loads(str(row["verification_json"]))
    ver = VerificationResult(
        task_validity=raw_ver["task_validity"],
        execution_status=raw_ver["execution_status"],
        outcome_passed=raw_ver.get("outcome_passed"),
        outcome_score=raw_ver.get("outcome_score"),
        collateral_damage=tuple(str(x) for x in raw_ver.get("collateral_damage", ())),
        policy_violations=tuple(str(x) for x in raw_ver.get("policy_violations", ())),
        checks=tuple(CheckDetail.from_dict(c) for c in raw_ver.get("checks", ())),
    )
    turns: list[TurnRecord] = []
    for raw_t in json.loads(str(row["turns_json"])):
        receipt: ToolExecutionReceipt | None = None
        if raw_t.get("tool_status") is not None:
            receipt = ToolExecutionReceipt(
                company_id=cid,
                command_id=str(raw_t.get("tool_command_id") or f"rebuilt-{raw_t['turn_index']}"),
                canonical_tool_name=str(
                    raw_t.get("tool_canonical_name") or raw_t.get("tool_name") or "unknown_tool"
                ),
                exposed_tool_name=str(raw_t.get("tool_name") or "unknown_tool"),
                status=raw_t["tool_status"],
                commit_seq=raw_t.get("tool_commit_seq"),
                error_code=raw_t.get("tool_error_code"),
                message=str(raw_t.get("tool_message") or "OK"),
                result=dict(raw_t.get("tool_result") or {}),
                replayed=bool(raw_t.get("tool_replayed", False)),
            )
        raw_inf = raw_t.get("infra_error")
        infra = (
            InfraErrorInfo(
                error_type=str(raw_inf["error_type"]),
                message=str(raw_inf["message"]),
                retryable=bool(raw_inf.get("retryable", True)),
            )
            if isinstance(raw_inf, Mapping)
            else None
        )
        at_sim = (
            datetime.fromisoformat(str(raw_t["at_sim_time"]))
            if raw_t.get("at_sim_time") is not None
            else None
        )
        tids = (
            tuple(int(x) for x in raw_t["token_ids"])
            if raw_t.get("token_ids") is not None
            else None
        )
        lps = (
            tuple(float(x) for x in raw_t["logprobs"])
            if raw_t.get("logprobs") is not None
            else None
        )
        turns.append(
            TurnRecord(
                turn_index=int(raw_t["turn_index"]),
                producer=raw_t["producer"],
                role=raw_t["role"],
                content_text=str(raw_t.get("content_text", "")),
                tool_name=raw_t.get("tool_name"),
                tool_arguments=(
                    dict(raw_t["tool_arguments"])
                    if isinstance(raw_t.get("tool_arguments"), Mapping)
                    else None
                ),
                tool_receipt=receipt,
                infra_error=infra,
                snapshot_seq=raw_t.get("snapshot_seq"),
                at_sim_time=at_sim,
                token_ids=tids,
                logprobs=lps,
            )
        )

    rec = TrajectoryRecord(
        trajectory_id=str(row["trajectory_id"]),
        company_id=cid,
        domain_pack=str(row["domain_pack"]),
        split_tag=row["split_tag"],
        data_provenance=row["data_provenance"],
        task_id=str(row["task_id"]),
        counterfactual_group_id=row.get("counterfactual_group_id"),
        anchor=anchor,
        prefix_sha256=str(row["prefix_sha256"]),
        turns=tuple(turns),
        verification=ver,
    )
    raw_tools = json.loads(str(row.get("visible_tools_json") or "[]"))
    visible_tools = tuple(
        ToolShellSpec(
            canonical_name=str(s["canonical_name"]),
            exposed_name=str(s["exposed_name"]),
            description=str(s["description"]),
            parameters_schema=dict(s["parameters_schema"]),
            arg_map=dict(s.get("arg_map") or {}),
        )
        for s in raw_tools
    )
    raw_facets = row.get("quality_facets_json")
    facets = QualityFacets.from_dict(json.loads(str(raw_facets))) if raw_facets else None
    return TrajectoryArtifact(
        record=rec,
        task_prompt=str(row.get("task_prompt") or ""),
        visible_tools=visible_tools,
        facets=facets,
        causal_subgraph_id=row.get("causal_subgraph_id"),
        shell_profile_id=str(row.get("shell_profile_id") or "default"),
    )


__all__ = [
    "read_trajectories_parquet",
    "reconstruct_artifact_from_parquet_row",
    "serialize_artifact_to_parquet_row",
    "write_parquet_rows_atomic",
]
