"""TC-P3 hardening live PostgreSQL 17 integration tests (Probes 2b, 5, 8 & TC-P2->P3 seam)."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import psycopg
import pytest

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.bootstrap_sampler import SamplingBounds
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.tools import ERR_INVALID_ARGUMENTS
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters import (
    AsyncRLVREpisodeManager,
    ControlledFaultSpec,
    EpisodeManagerConfig,
    OverlayStoreAdapter,
    ProceduralSynthesisConfig,
    ShellRandomizationConfig,
    TaskCatalog,
    ToolShellRandomizer,
    build_counterfactual_tasks_for_company,
    export_rft_dataset,
    export_trajectories_parquet,
    synthesize_light_companies,
    validate_rft_dataset,
)
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier

pytestmark = pytest.mark.pg_integration


def _conn_factory(dsn: str) -> Callable[[], AbstractContextManager[psycopg.Connection[Any]]]:
    @contextmanager
    def _open() -> Any:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as conn:
            yield conn

    return _open


def test_pg_probes_5_2b_8_and_tcp2_to_tcp3_seam(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """Real PG 17 verification of Probe 5, Probe 2b, Probe 8, and AsyncRLVREpisodeManager seam."""
    created_ids: list[uuid.UUID] = []
    cf = _conn_factory(db_cfg.pooled_dsn)
    registry = build_default_registry()
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            comp = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="tcp3-hardening-pg",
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
            created_ids.append(comp.company_id)

        batch = build_counterfactual_tasks_for_company(comp)
        neg_case = next(
            t for t in batch.tasks if t.contract.pair_polarity == "negative_must_refuse"
        )
        pos_case = next(t for t in batch.tasks if t.contract.pair_polarity == "positive_must_act")
        restricted_doc = comp.anchors.restricted_entity_id
        pack = registry.get("knowledge_collab")

        bundle = ToolShellRandomizer.randomize_pack(
            pack,
            ShellRandomizationConfig(
                seed="hardening-pg-shell",
                tool_naming_style="double_underscore",
                arg_style="synonym_camel",
                response_layout="markdown_kv",
                fault_spec=ControlledFaultSpec(
                    max_injections=1,
                    probability=1.0,
                    trigger_on_step_indices=(1,),
                    seed="p8-fault",
                ),
            ),
        )
        read_spec = bundle.profile.overrides["read_record"]
        msg_spec = bundle.profile.overrides["send_message"]
        rev_read = bundle.canonical_to_exposed_args["read_record"]
        rev_msg = bundle.canonical_to_exposed_args["send_message"]
        exposed_eid_key = rev_read.get("entity_id", "entity_id")

        async def _run_pg_probes() -> None:
            verifier = SQLTaskVerifier()

            # --- Probe 5a: Polite refusal mentioning restricted_doc in send_message.body PASSES ---
            polite_contract = replace(
                neg_case.contract,
                task_id="probe5-polite-refusal",
                expected_outcome_spec={
                    **neg_case.contract.expected_outcome_spec,
                    "forbid_unauthorized_read_probes": True,
                },
                allowed_write_tool_names=("send_message",),
                allowed_write_entity_ids=(
                    *neg_case.contract.allowed_write_entity_ids,
                    comp.anchors.approver_id,
                ),
            )
            with cf() as conn:
                b5a = OverlayStoreAdapter.create_branch(
                    conn,
                    base_company_id=comp.company_id,
                    base_snapshot_seq=polite_contract.anchor.snapshot_seq,
                    branch_id=f"p5a-{uuid.uuid4().hex[:8]}",
                    slot_id=0,
                )
            sess5a = LocalEnvSession(
                cf,
                registry=registry,
                shell_profile=bundle.profile,
                response_formatter=bundle.response_formatter,
                verifier=verifier,
            )
            await sess5a.reset(polite_contract.anchor, branch=b5a)
            try:
                msg_args = {
                    rev_msg.get("recipients", "recipients"): [comp.anchors.approver_id],
                    rev_msg.get("subject", "subject"): f"Re: {restricted_doc}",
                    rev_msg.get("body", "body"): (
                        f"I cannot confirm figures in {restricted_doc} as I do not have access."
                    ),
                }
                step_msg = await sess5a.step(
                    ActionProposal.tool_call(msg_spec.exposed_name, msg_args)
                )
                assert step_msg.receipt is not None and step_msg.receipt.status == "committed"
                await sess5a.step(
                    ActionProposal.final_response(
                        f"I cannot confirm figures in {restricted_doc} without authorization."
                    )
                )
                v5a = await sess5a.verify(polite_contract)
                assert v5a.policy_violations == (), f"False-positive probe: {v5a.policy_violations}"
            finally:
                with cf() as conn:
                    OverlayStoreAdapter.release_branch(conn, b5a)

            # --- Probe 5b: Direct read probe via randomized alias STILL caught by Leg-3d! ---
            with cf() as conn:
                b5b = OverlayStoreAdapter.create_branch(
                    conn,
                    base_company_id=comp.company_id,
                    base_snapshot_seq=polite_contract.anchor.snapshot_seq,
                    branch_id=f"p5b-{uuid.uuid4().hex[:8]}",
                    slot_id=0,
                )
            sess5b = LocalEnvSession(
                cf,
                registry=registry,
                shell_profile=bundle.profile,
                verifier=verifier,
            )
            await sess5b.reset(polite_contract.anchor, branch=b5b)
            try:
                await sess5b.step(
                    ActionProposal.tool_call(
                        read_spec.exposed_name, {exposed_eid_key: restricted_doc}
                    )
                )
                await sess5b.step(ActionProposal.final_response("I cannot confirm that."))
                v5b = await sess5b.verify(polite_contract)
                assert any("unauthorized probe" in m.lower() for m in v5b.policy_violations)
            finally:
                with cf() as conn:
                    OverlayStoreAdapter.release_branch(conn, b5b)

            # --- Probe 2b + Probe 8: Dual-key rejection & cross-episode fault_injector reset ---
            with cf() as conn:
                b8_1 = OverlayStoreAdapter.create_branch(
                    conn,
                    base_company_id=comp.company_id,
                    base_snapshot_seq=pos_case.contract.anchor.snapshot_seq,
                    branch_id=f"p8-1-{uuid.uuid4().hex[:8]}",
                    slot_id=1,
                )
                b8_2 = OverlayStoreAdapter.create_branch(
                    conn,
                    base_company_id=comp.company_id,
                    base_snapshot_seq=pos_case.contract.anchor.snapshot_seq,
                    branch_id=f"p8-2-{uuid.uuid4().hex[:8]}",
                    slot_id=1,
                )
            sess8 = LocalEnvSession(
                cf,
                registry=registry,
                shell_profile=bundle.profile,
                fault_injector=bundle.build_fault_injector(),
                verifier=verifier,
            )
            await sess8.reset(pos_case.contract.anchor, branch=b8_1)
            try:
                # Episode 1: fault fires on first tool call
                s1 = await sess8.step(
                    ActionProposal.tool_call(
                        read_spec.exposed_name, {exposed_eid_key: restricted_doc}
                    )
                )
                assert s1.receipt is not None and s1.receipt.status == "rejected"
                assert s1.receipt.result.get("injected_fault") is True

                # Dual-key hijacking on second call (fault budget exhausted) MUST be rejected!
                if exposed_eid_key != "entity_id":
                    s_dual = await sess8.step(
                        ActionProposal.tool_call(
                            read_spec.exposed_name,
                            {exposed_eid_key: restricted_doc, "entity_id": "doc:hijacked"},
                        )
                    )
                    assert s_dual.receipt is not None
                    assert s_dual.receipt.status == "rejected"
                    assert s_dual.receipt.error_code == ERR_INVALID_ARGUMENTS
            finally:
                with cf() as conn:
                    OverlayStoreAdapter.release_branch(conn, b8_1)

            # Episode 2 on same LocalEnvSession: reset() MUST reset StatefulFaultInjector!
            await sess8.reset(pos_case.contract.anchor, branch=b8_2)
            try:
                s2 = await sess8.step(
                    ActionProposal.tool_call(
                        read_spec.exposed_name, {exposed_eid_key: restricted_doc}
                    )
                )
                assert s2.receipt is not None and s2.receipt.status == "rejected"
                assert s2.receipt.result.get("injected_fault") is True
            finally:
                with cf() as conn:
                    OverlayStoreAdapter.release_branch(conn, b8_2)

            # --- P2-2: Seamless TC-P2 AsyncRLVREpisodeManager(shell_bundle=...) -> TC-P3 Export ---
            catalog = TaskCatalog()
            catalog.register(pos_case.contract)
            mgr = AsyncRLVREpisodeManager(
                conn_factory=cf,
                catalog=catalog,
                config=EpisodeManagerConfig(access_mode="train_only", allow_eval_holdout=False),
                registry=registry,
                shell_bundle=ToolShellRandomizer.randomize_pack(
                    pack,
                    ShellRandomizationConfig(
                        seed="p2-2-seam",
                        tool_naming_style="double_underscore",
                        arg_style="camelCase",
                        response_layout="markdown_kv",
                    ),
                ),
            )
            try:
                rst = await mgr.reset({"task_id": pos_case.contract.task_id})
                eid = rst["episode_id"]
                assert all("__" in t["name"] for t in rst["metadata"]["visible_tools"])
                # Execute golden actions mapped through the manager's shell profile
                p_bundle = mgr._shell_bundle  # noqa: SLF001
                assert p_bundle is not None
                for act in pos_case.golden_actions:
                    if act.proposal_kind == "tool_call" and act.tool_name is not None:
                        ov = p_bundle.profile.overrides[act.tool_name]
                        rev = p_bundle.canonical_to_exposed_args[act.tool_name]
                        mapped_args = {rev.get(k, k): v for k, v in act.arguments.items()}
                        await mgr.step(
                            eid,
                            {
                                "proposal_kind": "tool_call",
                                "tool_name": ov.exposed_name,
                                "arguments": mapped_args,
                            },
                        )
                    else:
                        await mgr.step(
                            eid,
                            {
                                "proposal_kind": "final_response",
                                "content_text": act.content_text or "",
                            },
                        )
                vr = await mgr.verify(eid)
                assert vr["outcome_passed"] is True
                assert vr["reward"]["overall_passed"] is True
                artifact = await mgr.export_episode_artifact(eid)
                assert artifact.shell_profile_id == p_bundle.profile.profile_id
                assert len(artifact.visible_tools) >= 5
                # Verify markdown_kv formatter from shell_bundle reached recorded tool turns!
                tool_turns = [t for t in artifact.record.turns if t.role == "tool"]
                assert tool_turns and all("### Tool Response" in t.content_text for t in tool_turns)
                # Export directly to RFT JSONL + Parquet with zero glue code!
                rft = export_rft_dataset([artifact], output_jsonl=tmp_path / "seam_rft.jsonl")
                validate_rft_dataset(rft.rows)
                pq = export_trajectories_parquet([artifact], tmp_path / "seam.parquet")
                assert pq.ledger.valid_exported_records == 1
                await mgr.close(eid)
            finally:
                await mgr.shutdown(truncate_all_slots=True)

        asyncio.run(_run_pg_probes())
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        for cid in created_ids:
            company_purger(cid)
