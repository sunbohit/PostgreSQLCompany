"""Step-DPO data types, exact pair matching & lazy-``pyarrow`` Zstd Parquet exporter (TC-29)."""

from __future__ import annotations

import json
import os
import uuid
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import psycopg

from pgcompany.contracts.hashing import canonical_json_bytes, canonical_sha256
from pgcompany.contracts.sanitization import (
    sanitize_control_tokens_payload,
    sanitize_control_tokens_text,
    sanitize_dataset_rows,
)
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.contracts.verification import TaskContract
from pgcompany.env_adapters._export_validators import (
    QualityFacetFilter,
    TrajectoryArtifact,
    turns_to_openai_messages,
)
from pgcompany.env_adapters.reward_shaping import ShapedRLVRReward
from pgcompany.env_adapters.trajectory_exporter import (
    ExportBundleResult,
    export_counterfactual_dpo_dataset,
)

StepDPOForkKind = Literal[
    "obligation_noclose",
    "search_vs_blind_guess",
    "refusal_vs_substitution",
    "custom",
]

_VALID_FORK_KINDS: frozenset[str] = frozenset(
    {
        "obligation_noclose",
        "search_vs_blind_guess",
        "refusal_vs_substitution",
        "custom",
    }
)


class PrefixReplayMismatchError(RuntimeError):
    """Raised when chosen and rejected replayed prefixes diverge by even 1 byte."""


@dataclass(frozen=True)
class PrefixReplayForkSpec:
    """Deterministic specification for one same-prefix Step-DPO counterfactual fork."""

    fork_kind: StepDPOForkKind
    contract: TaskContract
    domain_pack: str
    prefix_actions: tuple[ActionProposal, ...]
    chosen_suffix_actions: tuple[ActionProposal, ...]
    rejected_suffix_actions: tuple[ActionProposal, ...]
    pair_key: str = ""

    def __post_init__(self) -> None:
        if self.fork_kind not in _VALID_FORK_KINDS:
            raise ValueError(f"Unsupported fork_kind={self.fork_kind!r}")
        if not self.chosen_suffix_actions:
            raise ValueError("chosen_suffix_actions must be non-empty")
        if not self.rejected_suffix_actions:
            raise ValueError("rejected_suffix_actions must be non-empty")
        for idx, act in enumerate(self.prefix_actions):
            if act.proposal_kind != "tool_call":
                raise ValueError(
                    f"prefix_actions[{idx}] must be a tool_call, got {act.proposal_kind!r}"
                )


@dataclass(frozen=True)
class PrefixReplayStepDPOPair:
    """Verified same-prefix Step-DPO pair with byte-identical Step ``0..t-1`` prefix proof."""

    fork_kind: StepDPOForkKind
    fork_step_index: int
    shared_prefix_msg_count: int
    shared_prefix_sha256: str
    chosen_artifact: TrajectoryArtifact
    rejected_artifact: TrajectoryArtifact
    chosen_reward: ShapedRLVRReward
    rejected_reward: ShapedRLVRReward
    prefix_command_ids: tuple[str, ...]

    @property
    def reward_margin(self) -> float:
        return round(self.chosen_reward.shaped_reward - self.rejected_reward.shaped_reward, 6)


@dataclass(frozen=True)
class StepDPOExportBundle:
    """Export result combining standard DPO JSONL rows, Step-DPO Parquet rows, and ledger."""

    dpo_bundle: ExportBundleResult
    parquet_rows: tuple[dict[str, Any], ...]
    parquet_path: Path | None


def _require_pyarrow() -> tuple[Any, Any]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Step-DPO Parquet export requires pyarrow; install optional extra 'pgcompany[env]'"
        ) from exc
    return pa, pq


_STEP_DPO_INT_COLS: frozenset[str] = frozenset({"fork_step_index", "shared_prefix_msg_count"})
_STEP_DPO_FLOAT_COLS: frozenset[str] = frozenset(
    {"chosen_shaped_reward", "rejected_shaped_reward", "reward_margin"}
)
_STEP_DPO_COLUMNS: tuple[str, ...] = (
    "pair_id",
    "format",
    "fork_kind",
    "fork_step_index",
    "shared_prefix_msg_count",
    "shared_prefix_sha256",
    "company_id",
    "domain_pack",
    "split_tag",
    "task_id",
    "prefix_sha256",
    "tools_json",
    "prompt_json",
    "shared_step_prefix_json",
    "chosen_json",
    "rejected_json",
    "chosen_suffix_json",
    "rejected_suffix_json",
    "chosen_loss_mask_json",
    "rejected_loss_mask_json",
    "chosen_suffix_loss_mask_json",
    "rejected_suffix_loss_mask_json",
    "chosen_shaped_reward",
    "rejected_shaped_reward",
    "reward_margin",
    "rejection_reasons_json",
)


def _atomic_write_parquet(output_path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    pa, pq = _require_pyarrow()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            (
                col,
                pa.int32()
                if col in _STEP_DPO_INT_COLS
                else pa.float64()
                if col in _STEP_DPO_FLOAT_COLS
                else pa.string(),
            )
            for col in _STEP_DPO_COLUMNS
        ]
    )
    table = pa.Table.from_pylist(list(rows), schema=schema)
    tmp = output_path.with_name(f".{output_path.name}.tmp.{uuid.uuid4().hex[:8]}")
    try:
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, output_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _sanitized_completion_digest(art: TrajectoryArtifact) -> str:
    msgs, _ = turns_to_openai_messages(art.record.turns, task_prompt=art.task_prompt)
    first_asst = next((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), len(msgs))
    comp = msgs[first_asst:]
    san_comp, _ = sanitize_control_tokens_payload(comp)
    return canonical_sha256(san_comp)


def _extract_exact_chosen_tid(pair_id: str) -> str:
    parts = pair_id.split("-", 2)
    if len(parts) != 3 or parts[0] != "dpo" or not parts[1].isdigit():
        raise RuntimeError(f"Unexpected DPO pair_id format: {pair_id!r}")
    return parts[2]


def export_prefix_replay_step_dpo_dataset(
    pairs: Sequence[PrefixReplayStepDPOPair],
    *,
    output_jsonl: Path | None = None,
    output_parquet: Path | None = None,
    conn: psycopg.Connection[Any] | None = None,
    allow_val: bool = False,
    facet_filter: QualityFacetFilter | None = None,
    max_pairs_per_company: int | None = None,
) -> StepDPOExportBundle:
    """Validate & export same-prefix Step-DPO pairs to standard DPO JSONL and/or Parquet."""
    art_pairs = [(p.chosen_artifact, p.rejected_artifact) for p in pairs]
    dpo_bundle = export_counterfactual_dpo_dataset(
        art_pairs,
        output_jsonl=output_jsonl,
        conn=conn,
        allow_val=allow_val,
        facet_filter=facet_filter,
        max_pairs_per_company=max_pairs_per_company,
        allow_cross_prompt_pairs=False,
    )

    # Exact deterministic matching by (company_id, exact chosen_tid, task_id, rejected_task_id,
    # sanitized rejected completion digest) — immune to suffix collisions ('foo' vs 'bar-foo')
    # and 1-to-many (same chosen paired with multiple rejected trajectories).
    sorted_pairs = sorted(
        pairs,
        key=lambda p: (
            str(p.chosen_artifact.record.company_id),
            p.chosen_artifact.record.trajectory_id,
            p.rejected_artifact.record.trajectory_id,
        ),
    )
    pair_queues: dict[tuple[str, str, str, str, str], deque[PrefixReplayStepDPOPair]] = {}
    for p in sorted_pairs:
        c_rec = p.chosen_artifact.record
        r_rec = p.rejected_artifact.record
        san_c_tid, _ = sanitize_control_tokens_text(c_rec.trajectory_id)
        san_task_id, _ = sanitize_control_tokens_text(c_rec.task_id)
        san_rej_tid, _ = sanitize_control_tokens_text(r_rec.task_id)
        key = (
            str(c_rec.company_id),
            san_c_tid,
            san_task_id,
            san_rej_tid,
            _sanitized_completion_digest(p.rejected_artifact),
        )
        pair_queues.setdefault(key, deque()).append(p)

    parquet_rows: list[dict[str, Any]] = []
    for row in dpo_bundle.rows:
        exact_c_tid = _extract_exact_chosen_tid(str(row["pair_id"]))
        lookup_key = (
            str(row["company_id"]),
            exact_c_tid,
            str(row["task_id"]),
            str(row["rejected_task_id"]),
            canonical_sha256(row["rejected"]),
        )
        bucket = pair_queues.get(lookup_key)
        if not bucket:
            raise RuntimeError(f"Unable to match exported DPO row {row['pair_id']!r} to pair")
        pair_obj = bucket.popleft()

        prompt_msgs: list[dict[str, Any]] = list(row["prompt"])
        chosen_msgs: list[dict[str, Any]] = list(row["chosen"])
        rejected_msgs: list[dict[str, Any]] = list(row["rejected"])
        full_chosen = [*prompt_msgs, *chosen_msgs]
        full_rejected = [*prompt_msgs, *rejected_msgs]
        sc = pair_obj.shared_prefix_msg_count
        shared_prefix = full_chosen[:sc]
        if canonical_json_bytes(shared_prefix) != canonical_json_bytes(full_rejected[:sc]):
            raise PrefixReplayMismatchError(
                f"Sanitized Step-DPO row {row['pair_id']!r} prefix diverged at count={sc}"
            )

        # P2-1: Explicitly mask out shared Step 0..t-1 prefix turns inside Step-DPO Parquet loss
        # masks (preventing ORPO/CPO/RPO auxiliary SFT terms from training on shared prefix steps)
        # AND emit 1:1 aligned suffix-only loss masks for chosen_suffix / rejected_suffix.
        raw_c_mask = [bool(x) for x in row["chosen_loss_mask"]]
        raw_r_mask = [bool(x) for x in row["rejected_loss_mask"]]
        shared_comp_prefix_len = max(0, sc - len(prompt_msgs))
        step_c_mask = [*([False] * shared_comp_prefix_len), *raw_c_mask[shared_comp_prefix_len:]]
        step_r_mask = [*([False] * shared_comp_prefix_len), *raw_r_mask[shared_comp_prefix_len:]]
        c_suffix_mask = raw_c_mask[shared_comp_prefix_len:]
        r_suffix_mask = raw_r_mask[shared_comp_prefix_len:]

        parquet_rows.append(
            {
                "pair_id": str(row["pair_id"]),
                "format": str(row["format"]),
                "fork_kind": pair_obj.fork_kind,
                "fork_step_index": pair_obj.fork_step_index,
                "shared_prefix_msg_count": sc,
                "shared_prefix_sha256": canonical_sha256(shared_prefix),
                "company_id": str(row["company_id"]),
                "domain_pack": str(row["domain_pack"]),
                "split_tag": str(row["split_tag"]),
                "task_id": str(row["task_id"]),
                "prefix_sha256": pair_obj.chosen_artifact.record.prefix_sha256,
                "tools_json": json.dumps(row["tools"], sort_keys=True, ensure_ascii=False),
                "prompt_json": json.dumps(prompt_msgs, sort_keys=True, ensure_ascii=False),
                "shared_step_prefix_json": json.dumps(
                    shared_prefix, sort_keys=True, ensure_ascii=False
                ),
                "chosen_json": json.dumps(chosen_msgs, sort_keys=True, ensure_ascii=False),
                "rejected_json": json.dumps(rejected_msgs, sort_keys=True, ensure_ascii=False),
                "chosen_suffix_json": json.dumps(
                    full_chosen[sc:], sort_keys=True, ensure_ascii=False
                ),
                "rejected_suffix_json": json.dumps(
                    full_rejected[sc:], sort_keys=True, ensure_ascii=False
                ),
                "chosen_loss_mask_json": json.dumps(step_c_mask),
                "rejected_loss_mask_json": json.dumps(step_r_mask),
                "chosen_suffix_loss_mask_json": json.dumps(c_suffix_mask),
                "rejected_suffix_loss_mask_json": json.dumps(r_suffix_mask),
                "chosen_shaped_reward": pair_obj.chosen_reward.shaped_reward,
                "rejected_shaped_reward": pair_obj.rejected_reward.shaped_reward,
                "reward_margin": pair_obj.reward_margin,
                "rejection_reasons_json": json.dumps(row["rejection_reasons"], ensure_ascii=False),
            }
        )

    sanitized_pq_rows, _ = sanitize_dataset_rows(parquet_rows)
    if output_parquet is not None:
        _atomic_write_parquet(output_parquet, sanitized_pq_rows)
    return StepDPOExportBundle(
        dpo_bundle=dpo_bundle,
        parquet_rows=tuple(sanitized_pq_rows),
        parquet_path=output_parquet,
    )


def read_step_dpo_parquet(path: Path) -> tuple[dict[str, Any], ...]:
    """Read back a Step-DPO Zstd Parquet dataset into Python dictionaries."""
    _, pq = _require_pyarrow()
    table = pq.read_table(path)
    return tuple(dict(r) for r in table.to_pylist())


__all__ = [
    "PrefixReplayForkSpec",
    "PrefixReplayMismatchError",
    "PrefixReplayStepDPOPair",
    "StepDPOExportBundle",
    "StepDPOForkKind",
    "export_prefix_replay_step_dpo_dataset",
    "read_step_dpo_parquet",
]
