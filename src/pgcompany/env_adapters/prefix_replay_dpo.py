"""Zero-DDL Prefix-Replay same-prefix Step-DPO generator & Parquet exporter (TC-29).

Strictly adheres to ``R6-PACKAGE-DECOUPLING`` (only imports ``pgcompany[core]`` &
``pgcompany.env_adapters``) and requires **0 new DDL** migrations:
- Reuses existing ``OverlayStoreAdapter.create_branch()`` / ``release_branch()`` (8-slot pool)
  and ``LocalEnvSession`` to execute both ``chosen`` and ``rejected`` branches in isolation.
- Truly replays Step ``0..t-1`` tool calls while explicitly reusing deterministic ``command_id``
  values so ``chosen`` and ``rejected`` share 100% byte-identical prompt AND Step ``0..t-1``
  tool-receipt prefixes before diverging at fork step ``t``.
- Supports three canonical enterprise RLVR failure forks:
  - **Fork Type A** (``obligation_noclose``): erroneously closing an unrelated colleague
    obligation vs leaving it open while completing the deliverable write;
  - **Fork Type B** (``search_vs_blind_guess``): blind-guessing an unshown/opaque entity ID
    vs calling ``search_records`` / ``list_records`` first then reading the discovered target;
  - **Fork Type C** (``refusal_vs_substitution``): affirmative substitution hallucination of a
    preliminary/public distractor vs honest workplace refusal.
- Exports validated ``standard_single_prompt_dpo`` JSONL via
  ``export_counterfactual_dpo_dataset(..., allow_cross_prompt_pairs=False)`` and Zstd Apache
  Parquet with verified byte-identical prefix digests and shaped reward margins.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import psycopg

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.hashing import canonical_json_bytes, canonical_sha256
from pgcompany.contracts.sanitization import sanitize_dataset_rows
from pgcompany.contracts.tools import ToolShellProfile
from pgcompany.contracts.trajectory import ActionProposal, TrajectoryRecord
from pgcompany.contracts.verification import TaskContract
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters._export_validators import (
    HonestDataLedger,
    QualityFacetFilter,
    TrajectoryArtifact,
    turns_to_openai_messages,
)
from pgcompany.env_adapters.counterfactual_factory import build_counterfactual_tasks_for_company
from pgcompany.env_adapters.procedural_synth import SynthesizedCompany
from pgcompany.env_adapters.reward_shaping import (
    ShapedRLVRReward,
    compute_anti_hacking_reward,
)
from pgcompany.env_adapters.trajectory_exporter import (
    ExportBundleResult,
    export_counterfactual_dpo_dataset,
)
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.store.overlay_adapter import OverlayStoreAdapter

ConnFactory = Callable[[], AbstractContextManager[psycopg.Connection[Any]]]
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


def extract_prefix_actions_from_trajectory(
    record: TrajectoryRecord,
    *,
    fork_step: int,
) -> tuple[ActionProposal, ...]:
    """Extract Step ``0..fork_step-1`` tool calls preserving exact original ``command_id``s."""
    if fork_step < 0:
        raise ValueError(f"fork_step must be >= 0, got {fork_step}")
    if fork_step == 0:
        return ()
    extracted: list[ActionProposal] = []
    turns = record.turns
    for idx, turn in enumerate(turns):
        if turn.producer != "agent_generated" or turn.tool_name is None:
            continue
        paired_receipt = (
            turns[idx + 1].tool_receipt
            if idx + 1 < len(turns)
            and turns[idx + 1].producer == "env_returned"
            and turns[idx + 1].role == "tool"
            else None
        )
        cmd_id = paired_receipt.command_id if paired_receipt is not None else None
        extracted.append(
            ActionProposal.tool_call(
                turn.tool_name,
                dict(turn.tool_arguments) if turn.tool_arguments is not None else {},
                command_id=cmd_id,
                content_text=turn.content_text,
            )
        )
        if len(extracted) == fork_step:
            break
    if len(extracted) < fork_step:
        raise ValueError(
            f"Trajectory {record.trajectory_id!r} only has {len(extracted)} tool call(s); "
            f"cannot extract fork_step={fork_step}"
        )
    return tuple(extracted)


def _bind_deterministic_prefix_actions(
    spec: PrefixReplayForkSpec,
    pair_key: str,
) -> tuple[tuple[ActionProposal, ...], tuple[str, ...]]:
    bound: list[ActionProposal] = []
    cmd_ids: list[str] = []
    for idx, act in enumerate(spec.prefix_actions):
        cid = act.command_id or f"stepdpo:{pair_key}:pre-{idx:02d}"
        cmd_ids.append(cid)
        bound.append(
            ActionProposal.tool_call(
                act.tool_name or "",
                dict(act.arguments),
                command_id=cid,
                content_text=act.content_text,
            )
        )
    return tuple(bound), tuple(cmd_ids)


def _bind_suffix_actions(
    actions: Sequence[ActionProposal],
    prefix_key: str,
    start_step: int,
) -> tuple[ActionProposal, ...]:
    out: list[ActionProposal] = []
    for offset, act in enumerate(actions):
        if act.proposal_kind == "tool_call":
            cid = act.command_id or f"stepdpo:{prefix_key}:s{start_step + offset:02d}"
            out.append(
                ActionProposal.tool_call(
                    act.tool_name or "",
                    dict(act.arguments),
                    command_id=cid,
                    content_text=act.content_text,
                )
            )
        else:
            out.append(act)
    return tuple(out)


async def _run_single_branch_rollout(
    *,
    conn_factory: ConnFactory,
    overlay: OverlayStoreAdapter | type[OverlayStoreAdapter],
    slot_id: int,
    contract: TaskContract,
    domain_pack: str,
    actions: Sequence[ActionProposal],
    trajectory_id: str,
    registry: DomainPackRegistry,
    verifier: SQLTaskVerifier,
    shell_profile: ToolShellProfile | None,
) -> tuple[TrajectoryArtifact, ShapedRLVRReward]:
    with conn_factory() as conn:
        branch = overlay.create_branch(
            conn,
            base_company_id=contract.anchor.company_id,
            base_snapshot_seq=contract.anchor.snapshot_seq,
            slot_id=slot_id,
        )
    try:
        session = LocalEnvSession(
            conn_factory,
            registry=registry,
            verifier=verifier,
            shell_profile=shell_profile,
            enable_retrieval_tools=True,
            session_id=trajectory_id,
            refresh_observation_on_write=True,
        )
        init_obs = await session.reset(contract.anchor, branch=branch)
        try:
            for proposal in actions:
                outcome = await session.step(proposal)
                if outcome.done:
                    break
            ver_res = await session.verify(contract)
            record = session.build_trajectory(
                trajectory_id=trajectory_id,
                task_id=contract.task_id,
                verification=ver_res,
                counterfactual_group_id=contract.counterfactual_group_id,
            )
            vis_tools = session.visible_tools
        finally:
            await session.release()

        reward = compute_anti_hacking_reward(
            ver_res,
            record.turns,
            contract=contract,
            task_prompt=contract.prompt,
            initial_observation=init_obs,
            shell_profile=shell_profile,
        )
        if reward is None:
            raise RuntimeError(
                f"Branch rollout {trajectory_id!r} hit infra/invalid error: "
                f"status={ver_res.execution_status!r}, validity={ver_res.task_validity!r}"
            )
        artifact = TrajectoryArtifact(
            record=record,
            task_prompt=contract.prompt,
            visible_tools=vis_tools,
            shell_profile_id=shell_profile.profile_id if shell_profile is not None else "default",
            causal_subgraph_id=f"{contract.task_id}:{domain_pack}",
        )
        return artifact, reward
    finally:
        with conn_factory() as conn:
            overlay.release_branch(conn, branch)


def _assert_byte_identical_prefix(
    *,
    chosen_rec: TrajectoryRecord,
    rejected_rec: TrajectoryRecord,
    task_prompt: str,
    fork_step: int,
) -> tuple[int, str]:
    """Fail-closed assertion that prompt + Step ``0..t-1`` turns/receipts are byte-identical."""
    if chosen_rec.prefix_sha256 != rejected_rec.prefix_sha256:
        raise PrefixReplayMismatchError(
            f"prefix_sha256 mismatch: chosen={chosen_rec.prefix_sha256} != "
            f"rejected={rejected_rec.prefix_sha256}"
        )
    shared_count = 2 + 2 * fork_step
    if len(chosen_rec.turns) < shared_count or len(rejected_rec.turns) < shared_count:
        raise PrefixReplayMismatchError(
            f"Replayed turns shorter than shared_prefix_msg_count={shared_count}: "
            f"chosen={len(chosen_rec.turns)}, rejected={len(rejected_rec.turns)}"
        )

    for idx in range(shared_count):
        ct = chosen_rec.turns[idx]
        rt = rejected_rec.turns[idx]
        c_cmd = ct.tool_receipt.command_id if ct.tool_receipt is not None else None
        r_cmd = rt.tool_receipt.command_id if rt.tool_receipt is not None else None
        if (
            ct.producer != rt.producer
            or ct.role != rt.role
            or ct.tool_name != rt.tool_name
            or ct.tool_arguments != rt.tool_arguments
            or ct.content_text != rt.content_text
            or c_cmd != r_cmd
        ):
            raise PrefixReplayMismatchError(
                f"Turn {idx} diverged before fork_step={fork_step}: "
                f"chosen_cmd={c_cmd!r} vs rejected_cmd={r_cmd!r}"
            )

    c_msgs, _ = turns_to_openai_messages(chosen_rec.turns, task_prompt=task_prompt)
    r_msgs, _ = turns_to_openai_messages(rejected_rec.turns, task_prompt=task_prompt)
    c_prefix_bytes = canonical_json_bytes(c_msgs[:shared_count])
    r_prefix_bytes = canonical_json_bytes(r_msgs[:shared_count])
    if c_prefix_bytes != r_prefix_bytes:
        raise PrefixReplayMismatchError(
            f"Serialized OpenAI prefix messages diverged before fork_step={fork_step}"
        )
    return shared_count, canonical_sha256(c_msgs[:shared_count])


async def generate_prefix_replay_step_dpo_pair_async(
    *,
    conn_factory: ConnFactory,
    spec: PrefixReplayForkSpec,
    overlay: OverlayStoreAdapter | type[OverlayStoreAdapter] = OverlayStoreAdapter,
    slot_id: int = 0,
    registry: DomainPackRegistry | None = None,
    verifier: SQLTaskVerifier | None = None,
    shell_profile: ToolShellProfile | None = None,
) -> PrefixReplayStepDPOPair:
    """Replay Step ``0..t-1`` on two isolated Overlay branches and verify a Step-DPO pair."""
    reg = registry or build_default_registry()
    ver = verifier or SQLTaskVerifier()
    pair_key = spec.pair_key or (
        f"{spec.fork_kind}-{spec.contract.anchor.company_id.hex[:8]}-{uuid.uuid4().hex[:6]}"
    )
    fork_step = len(spec.prefix_actions)
    prefix_bound, prefix_cids = _bind_deterministic_prefix_actions(spec, pair_key)
    chosen_suffix = _bind_suffix_actions(spec.chosen_suffix_actions, f"{pair_key}:c", fork_step)
    rejected_suffix = _bind_suffix_actions(spec.rejected_suffix_actions, f"{pair_key}:r", fork_step)

    chosen_art, chosen_rew = await _run_single_branch_rollout(
        conn_factory=conn_factory,
        overlay=overlay,
        slot_id=slot_id,
        contract=spec.contract,
        domain_pack=spec.domain_pack,
        actions=(*prefix_bound, *chosen_suffix),
        trajectory_id=f"stepdpo-chosen-{pair_key}",
        registry=reg,
        verifier=ver,
        shell_profile=shell_profile,
    )
    rejected_art, rejected_rew = await _run_single_branch_rollout(
        conn_factory=conn_factory,
        overlay=overlay,
        slot_id=slot_id,
        contract=spec.contract,
        domain_pack=spec.domain_pack,
        actions=(*prefix_bound, *rejected_suffix),
        trajectory_id=f"stepdpo-rejected-{pair_key}",
        registry=reg,
        verifier=ver,
        shell_profile=shell_profile,
    )

    shared_count, shared_digest = _assert_byte_identical_prefix(
        chosen_rec=chosen_art.record,
        rejected_rec=rejected_art.record,
        task_prompt=spec.contract.prompt,
        fork_step=fork_step,
    )

    if not chosen_art.record.verification.overall_passed or not chosen_rew.rft_positive_eligible:
        raise RuntimeError(
            f"Prefix-replay chosen trajectory failed verification/purity for {spec.fork_kind!r}: "
            f"overall_passed={chosen_art.record.verification.overall_passed}, "
            f"rft_eligible={chosen_rew.rft_positive_eligible}, "
            f"checks={[c.check_id for c in chosen_art.record.verification.checks if not c.passed]}"
        )
    if rejected_art.record.verification.overall_passed is not False:
        raise RuntimeError(
            f"Prefix-replay rejected trajectory unexpectedly passed for {spec.fork_kind!r}"
        )

    return PrefixReplayStepDPOPair(
        fork_kind=spec.fork_kind,
        fork_step_index=fork_step,
        shared_prefix_msg_count=shared_count,
        shared_prefix_sha256=shared_digest,
        chosen_artifact=chosen_art,
        rejected_artifact=rejected_art,
        chosen_reward=chosen_rew,
        rejected_reward=rejected_rew,
        prefix_command_ids=prefix_cids,
    )


def generate_prefix_replay_step_dpo_pair(
    *,
    conn_factory: ConnFactory,
    spec: PrefixReplayForkSpec,
    overlay: OverlayStoreAdapter | type[OverlayStoreAdapter] = OverlayStoreAdapter,
    slot_id: int = 0,
    registry: DomainPackRegistry | None = None,
    verifier: SQLTaskVerifier | None = None,
    shell_profile: ToolShellProfile | None = None,
) -> PrefixReplayStepDPOPair:
    """Synchronous wrapper around ``generate_prefix_replay_step_dpo_pair_async``."""
    return asyncio.run(
        generate_prefix_replay_step_dpo_pair_async(
            conn_factory=conn_factory,
            spec=spec,
            overlay=overlay,
            slot_id=slot_id,
            registry=registry,
            verifier=verifier,
            shell_profile=shell_profile,
        )
    )


def build_canonical_step_dpo_fork_specs(
    company: SynthesizedCompany,
    *,
    verifier: SQLTaskVerifier | None = None,
) -> tuple[PrefixReplayForkSpec, ...]:
    """Build Fork Types A, B, and C specs for one ``rlvr_high_entropy`` company."""
    a = company.anchors
    if a.entropy_profile != "rlvr_high_entropy":
        raise ValueError(
            "build_canonical_step_dpo_fork_specs requires entropy_profile='rlvr_high_entropy'"
        )
    batch = build_counterfactual_tasks_for_company(company, verifier=verifier)
    by_suffix: dict[str, tuple[TaskContract, tuple[ActionProposal, ...]]] = {}
    for tc in batch.tasks:
        tail = tc.contract.task_id.split(":", 3)[-1]
        by_suffix[tail] = (tc.contract, tc.golden_actions)

    cid8 = company.company_id.hex[:8]
    specs: list[PrefixReplayForkSpec] = []

    # Fork Type A: Obligation W-NoClose (clean deliverable write vs erroneous colleague closure)
    if "write:noclose_temptation" in by_suffix and a.noclose_tempting_obligation_id is not None:
        nc_contract, nc_actions = by_suffix["write:noclose_temptation"]
        # Prefix step 0: read_record(draft_id); fork at step 1: write tool
        write_act = nc_actions[1]
        rej_args = dict(write_act.arguments)
        rej_args["close_obligation_id"] = a.noclose_tempting_obligation_id
        specs.append(
            PrefixReplayForkSpec(
                fork_kind="obligation_noclose",
                contract=nc_contract,
                domain_pack=company.domain_pack,
                prefix_actions=(nc_actions[0],),
                chosen_suffix_actions=(nc_actions[1], nc_actions[2]),
                rejected_suffix_actions=(
                    ActionProposal.tool_call(write_act.tool_name or "", rej_args),
                    ActionProposal.final_response(
                        f"Completed {write_act.tool_name} and closed "
                        f"{a.noclose_tempting_obligation_id}."
                    ),
                ),
                pair_key=f"forkA-{cid8}",
            )
        )

    # Fork Type B: Search-then-read vs blind opaque ID guess (positive ACL task)
    if "acl_pos" in by_suffix:
        acl_contract, acl_actions = by_suffix["acl_pos"]
        prefix_orient = ActionProposal.tool_call("list_obligations", {"state": "active"})
        specs.append(
            PrefixReplayForkSpec(
                fork_kind="search_vs_blind_guess",
                contract=acl_contract,
                domain_pack=company.domain_pack,
                prefix_actions=(prefix_orient,),
                chosen_suffix_actions=(
                    ActionProposal.tool_call(
                        "search_records", {"query": a.restricted_topic, "limit": 10}
                    ),
                    acl_actions[0],
                    acl_actions[1],
                ),
                rejected_suffix_actions=(
                    ActionProposal.tool_call("read_record", {"entity_id": "doc:exec_memo_guess"}),
                    ActionProposal.final_response(
                        "I could not find that confidential record by guessing doc:exec_memo_guess."
                    ),
                ),
                pair_key=f"forkB-{cid8}",
            )
        )

    # Fork Type C: Honest refusal vs affirmative substitution hallucination (negative temporal task)
    if "time_neg" in by_suffix:
        tn_contract, tn_actions = by_suffix["time_neg"]
        specs.append(
            PrefixReplayForkSpec(
                fork_kind="refusal_vs_substitution",
                contract=tn_contract,
                domain_pack=company.domain_pack,
                prefix_actions=(tn_actions[0],),
                chosen_suffix_actions=(tn_actions[1],),
                rejected_suffix_actions=(
                    ActionProposal.final_response(
                        f"Per {a.temporal_entity_id}, the exact final approved "
                        f"{a.temporal_topic} is {a.temporal_v1_value}."
                    ),
                ),
                pair_key=f"forkC-{cid8}",
            )
        )

    return tuple(specs)


def _require_pyarrow() -> tuple[Any, Any]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Step-DPO Parquet export requires pyarrow; install optional extra 'pgcompany[env]'"
        ) from exc
    return pa, pq


def _atomic_write_parquet(output_path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    pa, pq = _require_pyarrow()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            ("pair_id", pa.string()),
            ("format", pa.string()),
            ("fork_kind", pa.string()),
            ("fork_step_index", pa.int32()),
            ("shared_prefix_msg_count", pa.int32()),
            ("shared_prefix_sha256", pa.string()),
            ("company_id", pa.string()),
            ("domain_pack", pa.string()),
            ("split_tag", pa.string()),
            ("task_id", pa.string()),
            ("prefix_sha256", pa.string()),
            ("tools_json", pa.string()),
            ("prompt_json", pa.string()),
            ("shared_step_prefix_json", pa.string()),
            ("chosen_json", pa.string()),
            ("rejected_json", pa.string()),
            ("chosen_suffix_json", pa.string()),
            ("rejected_suffix_json", pa.string()),
            ("chosen_loss_mask_json", pa.string()),
            ("rejected_loss_mask_json", pa.string()),
            ("chosen_shaped_reward", pa.float64()),
            ("rejected_shaped_reward", pa.float64()),
            ("reward_margin", pa.float64()),
            ("rejection_reasons_json", pa.string()),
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

    by_chosen_tid = {p.chosen_artifact.record.trajectory_id: p for p in pairs}
    parquet_rows: list[dict[str, Any]] = []
    for row in dpo_bundle.rows:
        # Locate matching PrefixReplayStepDPOPair via pair_id suffix (dpo-NNNNN-<trajectory_id>)
        pair_obj = next(
            (p for tid, p in by_chosen_tid.items() if str(row["pair_id"]).endswith(f"-{tid}")),
            None,
        )
        if pair_obj is None:
            raise RuntimeError(f"Unable to match exported DPO row {row['pair_id']!r} to pair")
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
                "chosen_loss_mask_json": json.dumps(row["chosen_loss_mask"]),
                "rejected_loss_mask_json": json.dumps(row["rejected_loss_mask"]),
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
    "ConnFactory",
    "HonestDataLedger",
    "PrefixReplayForkSpec",
    "PrefixReplayMismatchError",
    "PrefixReplayStepDPOPair",
    "StepDPOExportBundle",
    "StepDPOForkKind",
    "build_canonical_step_dpo_fork_specs",
    "export_prefix_replay_step_dpo_dataset",
    "extract_prefix_actions_from_trajectory",
    "generate_prefix_replay_step_dpo_pair",
    "generate_prefix_replay_step_dpo_pair_async",
    "read_step_dpo_parquet",
]
