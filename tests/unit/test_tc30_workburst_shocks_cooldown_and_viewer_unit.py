"""Unit tests for TC-30: Work-Burst pricing, cooldown, 5 shock contracts, templates & R11."""

from __future__ import annotations

import ast
import asyncio
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest

from pgcompany.contracts.llm import LLMRequest, LLMResponse, LLMToolCall, LLMUsage
from pgcompany.contracts.observation import (
    ObservationEnvelope,
    ObservedObligation,
    ObservedRecord,
)
from pgcompany.contracts.shocks import (
    DEPARTED_ACTOR_EVAL_POLICY,
    ActorDepartureShockSpec,
    BusinessShockSchedule,
    ExternalCallbackConfig,
    ExternalReversalShockSpec,
    GroupRevocationShockSpec,
    MemoryDistillationConfig,
    QuotaTighteningShockSpec,
    RichArtifactShockSpec,
    WorkBurstConfig,
)
from pgcompany.contracts.simulation import (
    PHASE_DECISION,
    BarrierDecisionContext,
    SimEvent,
)
from pgcompany.contracts.tools import ActorIdentity, ToolExecutionReceipt, ToolShellSpec
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.simulation._barrier_deciders import (
    _CREATION_TOOLS_FOR_COOLDOWN,
    LLMBarrierDecider,
    build_adjacent_action_cooldown_hint,
    parse_structured_wait_marker,
)
from pgcompany.simulation._rich_artifacts import render_rich_artifact_body
from pgcompany.simulation._work_burst import (
    compute_barrier_workload_delta_minutes,
    compute_workload_delta_minutes,
    count_proposal_words,
)
from pgcompany.simulation.rng import NamedRNGRegistry
from pgcompany.simulation.shocks import _find_reporting_cycle_in_map

_T0 = datetime(2026, 10, 12, 10, 0, tzinfo=UTC)


def _mk_resp(
    text: str,
    tool_calls: tuple[LLMToolCall, ...] = (),
) -> LLMResponse:
    return LLMResponse(
        text=text,
        tool_calls=tool_calls,
        stop_reason="tool_use" if tool_calls else "end_turn",
        requested_model="stub-model",
        served_model="stub-model",
        provider_id="stub",
        profile_id="stub_prof",
        dialect="openai_chat",
        latency_ms=1.0,
        usage=LLMUsage(input_tokens=10, output_tokens=5),
    )


class _ScriptedLLMProvider:
    """Deterministic in-memory ``LLMProvider`` recording every request."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.requests: list[LLMRequest] = []

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self._responses:
            raise RuntimeError("No scripted LLMResponse left")
        return self._responses.pop(0)

    async def aclose(self) -> None:
        return None


def _make_ctx(
    cid: uuid.UUID,
    *,
    dedup: str,
    actor_id: str = "actor:emp_01",
    obligations: tuple[ObservedObligation, ...] = (),
    records: tuple[ObservedRecord, ...] = (),
    read_runner: Any = None,
) -> BarrierDecisionContext:
    actor = ActorIdentity(
        company_id=cid,
        actor_id=actor_id,
        actor_kind="internal",
        display_name="Alice Chen",
        role_title="Staff Engineer",
        timezone="UTC",
        profile={"role_brief": "Ship reliable code and review colleague PRs."},
        is_active=True,
    )
    tools = (
        ToolShellSpec(
            canonical_name="read_record",
            exposed_name="read_record",
            description="Read record",
            parameters_schema={
                "type": "object",
                "properties": {"entity_id": {"type": "string"}},
                "required": ["entity_id"],
            },
        ),
        ToolShellSpec(
            canonical_name="create_issue",
            exposed_name="create_issue",
            description="Create issue",
            parameters_schema={
                "type": "object",
                "properties": {"title": {"type": "string"}, "body": {"type": "string"}},
                "required": ["title", "body"],
            },
        ),
        ToolShellSpec(
            canonical_name="send_message",
            exposed_name="send_message",
            description="Send message",
            parameters_schema={
                "type": "object",
                "properties": {"body": {"type": "string"}},
                "required": ["body"],
            },
        ),
    )
    ev = SimEvent(
        company_id=cid,
        scheduled_time=_T0,
        phase=PHASE_DECISION,
        reserved_seq=1,
        event_kind="routine_check",
        actor_id=actor_id,
        dedup_token=dedup,
        payload={"summary": "Check open sprint work"},
        status="in_flight",
    )
    obs = ObservationEnvelope(
        company_id=cid,
        principal_id=actor_id,
        snapshot_seq=5,
        as_of=_T0,
        policy_version="v1",
        records=records,
    )
    return BarrierDecisionContext(
        company_id=cid,
        barrier_time=_T0,
        snapshot_seq=5,
        event=ev,
        actor_id=actor_id,
        observation=obs,
        active_obligations=obligations,
        active_reservations=(),
        activation_prompt="Review your active items and decide next action.",
        prompt_sha256="a" * 64,
        actor=actor,
        visible_tools=tools,
        read_only_tool_names=frozenset({"read_record"}),
        read_tool_runner=read_runner,
    )


def test_tc30_contracts_validation_and_departed_eval_policy() -> None:
    assert DEPARTED_ACTOR_EVAL_POLICY.allow_active_write_session_for_inactive_actor is False
    assert len(DEPARTED_ACTOR_EVAL_POLICY.supported_evaluation_modes) == 2

    with pytest.raises(ValueError, match="max_bursts_per_actor_per_day"):
        WorkBurstConfig(max_bursts_per_actor_per_day=0)
    with pytest.raises(ValueError, match="max_delta_minutes"):
        WorkBurstConfig(min_delta_minutes=20, max_delta_minutes=10)
    with pytest.raises(ValueError, match="words_per_minute"):
        WorkBurstConfig(words_per_minute=0.0)
    with pytest.raises(ValueError, match="max_delay_minutes"):
        ExternalCallbackConfig(min_delay_minutes=240, max_delay_minutes=120)
    with pytest.raises(ValueError, match="max_memories_per_barrier_per_actor"):
        MemoryDistillationConfig(max_memories_per_barrier_per_actor=0)

    naive = datetime(2026, 10, 12, 10, 0)
    with pytest.raises(ValueError, match="timezone-aware"):
        ActorDepartureShockSpec(shock_id="d1", scheduled_time=naive, actor_id="actor:a")
    with pytest.raises(ValueError, match="cannot equal departed actor_id"):
        ActorDepartureShockSpec(
            shock_id="d1",
            scheduled_time=_T0,
            actor_id="actor:a",
            reassign_subordinates_to="actor:a",
        )
    with pytest.raises(ValueError, match="remove_actor_ids or tighten_entity_ids"):
        GroupRevocationShockSpec(
            shock_id="g1", scheduled_time=_T0, group_id="space:exec", remove_actor_ids=()
        )
    with pytest.raises(ValueError, match="follow_up_delay_minutes"):
        ExternalReversalShockSpec(
            shock_id="e1",
            scheduled_time=_T0,
            external_actor_id="actor:ext",
            target_entity_id="doc:1",
            title="Rev",
            revised_body_text="Updated",
            follow_up_delay_minutes=0,
        )
    with pytest.raises(ValueError, match="template_kind"):
        RichArtifactShockSpec(
            shock_id="r1",
            scheduled_time=_T0,
            author_actor_id="actor:a",
            entity_id="doc:r1",
            entity_type="document",
            template_kind=cast(Any, "unknown_tpl"),
            title="T",
            topic="Topic",
        )

    dup_dep = ActorDepartureShockSpec(shock_id="dup", scheduled_time=_T0, actor_id="actor:a")
    dup_qt = QuotaTighteningShockSpec(
        shock_id="dup",
        scheduled_time=_T0,
        author_actor_id="actor:b",
        target_entity_id="doc:budget",
        title="Budget Cut",
        revised_body_text="Tightened budget to $25,000.",
    )
    with pytest.raises(ValueError, match="Duplicate shock_id"):
        BusinessShockSchedule(departures=(dup_dep,), quota_tightenings=(dup_qt,))


def test_tc30_workload_minute_pricing_and_4_tier_wait_reason() -> None:
    cfg = WorkBurstConfig(
        min_delta_minutes=5,
        max_delta_minutes=45,
        base_overhead_minutes=6.0,
        words_per_minute=30.0,
        jitter_max_minutes=3.0,
    )
    cid = uuid.uuid4()
    rng1 = NamedRNGRegistry(root_seed="tc30-unit", company_id=cid)
    rng2 = NamedRNGRegistry(root_seed="tc30-unit", company_id=cid)

    short_args = {"body": "Approved and noted."}
    long_args = {"body": " ".join(["governance"] * 1_200)}
    assert count_proposal_words(short_args) == 3
    assert count_proposal_words(long_args) == 1_200

    d_short_1 = compute_workload_delta_minutes(
        "send_message", short_args, config=cfg, rng_stream=rng1.stream("work_burst", "a:1")
    )
    d_short_2 = compute_workload_delta_minutes(
        "send_message", short_args, config=cfg, rng_stream=rng2.stream("work_burst", "a:1")
    )
    assert d_short_1 == d_short_2
    assert 5 <= d_short_1 <= 12

    d_long = compute_workload_delta_minutes(
        "publish_document", long_args, config=cfg, rng_stream=rng1.stream("work_burst", "a:2")
    )
    assert d_long == 45  # clamped at max_delta_minutes (never superhuman 5-min long-doc burst!)
    assert d_long > d_short_1

    # 4-tier principled WAIT exit codes
    assert parse_structured_wait_marker("WAIT:waiting_dependency — blocked") == "waiting_dependency"
    assert parse_structured_wait_marker("WAIT:need_clarification — unclear") == "need_clarification"
    assert (
        parse_structured_wait_marker("WAIT:window_exhausted — shift ending") == "window_exhausted"
    )
    assert parse_structured_wait_marker("WAIT:no_actionable_work — clear") == "no_actionable_work"
    assert ActionProposal.wait("window_exhausted", content_text="End of shift").wait_reason == (
        "window_exhausted"
    )


def test_tc30_rich_artifact_templates_all_three_packs() -> None:
    pol_body, pol_meta = render_rich_artifact_body(
        RichArtifactShockSpec(
            shock_id="s-pol",
            scheduled_time=_T0,
            author_actor_id="actor:emp_00",
            entity_id="doc:policy_fy26",
            entity_type="document",
            template_kind="policy_manual_long",
            title="Enterprise Procurement & Treasury Policy Manual",
            topic="quarterly treasury controls",
            extra_params={"prelim_cap_usd": "$38,000", "binding_cap_usd": "$74,500"},
        )
    )
    assert 5_000 <= len(pol_body) <= 10_000
    assert "Appendix A" in pol_body and "Appendix B" in pol_body
    assert "$74,500" in pol_body
    assert pol_meta["char_length"] == len(pol_body)

    q_body, q_meta = render_rich_artifact_body(
        RichArtifactShockSpec(
            shock_id="s-quote",
            scheduled_time=_T0,
            author_actor_id="actor:ext_00",
            entity_id="quote:rich_01",
            entity_type="vendor_quote",
            template_kind="sku_tax_quote",
            title="Multi-SKU Actuator Quotation",
            topic="Q4 precision parts",
            extra_params={"rfq_id": "rfq:parts_01", "tax_rate": 0.08, "freight_usd": 1200.0},
        )
    )
    assert "SKU-ACT-401" in q_body and "Binding Grand Total" in q_body
    assert q_meta["quoted_amount_usd"] > 30_000.0
    assert q_meta["line_item_count"] == 3

    pr_body, pr_meta = render_rich_artifact_body(
        RichArtifactShockSpec(
            shock_id="s-pr",
            scheduled_time=_T0,
            author_actor_id="actor:emp_01",
            entity_id="pr:rich_01",
            entity_type="pull_request",
            template_kind="pr_unified_diff_testlog",
            title="Fix Retry-After=0 Cooldown Bypass",
            topic="HTTP 429 resilience",
        )
    )
    assert "```diff" in pr_body and "--- a/" in pr_body and "FAILED " in pr_body
    assert pr_meta["status"] == "open" and len(pr_meta["head_sha"]) == 12


def test_tc30_decider_write_cap_phase2_reads_and_adjacent_cooldown_hint() -> None:
    cid = uuid.uuid4()
    open_ob = ObservedObligation(
        obligation_id="ob:review_pr_01",
        owner_id="actor:emp_01",
        requester_id="actor:emp_00",
        source_entity_id="pr:pending_01",
        obligation_kind="task",
        state="open",
        due_at=_T0,
        required_artifact="Review pr:pending_01",
        witness_commit_seq=None,
    )
    open_pr_rec = ObservedRecord(
        entity_id="pr:pending_01",
        version=1,
        entity_type="pull_request",
        title="Urgent Hotfix PR",
        body_text="Please review",
        summary_snippet="Please review",
        parent_entity_id=None,
        parent_title="",
        occurred_at=_T0,
        available_at=_T0,
        effective_time=None,
        commit_seq=3,
        actor_id="actor:emp_02",
        binary_sha256=None,
        metadata={"status": "open"},
    )

    def _read_runner(tname: str, args: dict[str, Any]) -> ToolExecutionReceipt:
        return ToolExecutionReceipt(
            company_id=cid,
            command_id="rd-1",
            canonical_tool_name=tname,
            exposed_tool_name=tname,
            status="committed",
            commit_seq=5,
            error_code=None,
            message="ok",
            result={
                "entity_id": str(args.get("entity_id", "pr:pending_01")),
                "version": 1,
                "title": "Hotfix",
            },
        )

    # Turn 1: Phase-2 read -> 4 write calls (capped to max_write_proposals_per_barrier=2)
    # Turn 2: 2nd consecutive create_issue
    # Turn 3: Must see [COOLDOWN NOTE] in dynamic tail while keeping all tools unlocked!
    provider = _ScriptedLLMProvider(
        [
            _mk_resp(
                "Reading PR first.",
                (
                    LLMToolCall(
                        call_id="c_rd",
                        name="read_record",
                        arguments={"entity_id": "pr:pending_01"},
                        raw_arguments_json='{"entity_id":"pr:pending_01"}',
                    ),
                ),
            ),
            _mk_resp(
                "Creating issues.",
                (
                    LLMToolCall("c1", "create_issue", {"title": "A", "body": "a"}, "{}"),
                    LLMToolCall("c2", "send_message", {"body": "b"}, "{}"),
                    LLMToolCall("c3", "create_issue", {"title": "C", "body": "c"}, "{}"),
                    LLMToolCall("c4", "send_message", {"body": "d"}, "{}"),
                ),
            ),
            _mk_resp(
                "Creating second issue.",
                (LLMToolCall("c5", "create_issue", {"title": "E", "body": "e"}, "{}"),),
            ),
            _mk_resp("WAIT:window_exhausted — shift ending soon."),
        ]
    )
    decider = LLMBarrierDecider(
        provider,
        max_read_rounds=2,
        max_write_proposals_per_barrier=2,
    )

    async def _run() -> None:
        ctx1 = _make_ctx(
            cid,
            dedup="d1",
            obligations=(open_ob,),
            records=(open_pr_rec,),
            read_runner=_read_runner,
        )
        bp1 = await decider.propose(ctx1)
        assert len(bp1.proposals) == 2  # capped from 4 down to 2!
        assert bp1.phase2_read_entities == (("pr:pending_01", 1, "Hotfix"),)
        decider.on_barrier_committed(
            event=ctx1.event,
            records=(),
            receipts=(
                ToolExecutionReceipt(
                    company_id=cid,
                    command_id="b1:0",
                    canonical_tool_name="create_issue",
                    exposed_tool_name="create_issue",
                    status="committed",
                    commit_seq=6,
                    error_code=None,
                    message="ok",
                    result={"entity_id": "issue:1"},
                ),
                ToolExecutionReceipt(
                    company_id=cid,
                    command_id="b1:1",
                    canonical_tool_name="send_message",
                    exposed_tool_name="send_message",
                    status="committed",
                    commit_seq=7,
                    error_code=None,
                    message="ok",
                    result={"entity_id": "msg:1"},
                ),
            ),
        )
        # Only 1 consecutive create_issue so far -> NO cooldown note on Turn 2
        ctx2 = _make_ctx(cid, dedup="d2", obligations=(open_ob,), records=(open_pr_rec,))
        bp2 = await decider.propose(ctx2)
        assert len(bp2.proposals) == 1
        turn2_user = "\n".join(m.content for m in provider.requests[2].messages if m.role == "user")
        assert "[COOLDOWN NOTE]" not in turn2_user

        # Revert then re-propose to confirm rollback never corrupts cooldown tracker
        decider.on_barrier_reverted((ctx2.event,))
        provider._responses.insert(
            0,
            _mk_resp(
                "Creating second issue retry.",
                (LLMToolCall("c5r", "create_issue", {"title": "E", "body": "e"}, "{}"),),
            ),
        )
        await decider.propose(ctx2)
        decider.on_barrier_committed(
            event=ctx2.event,
            records=(),
            receipts=(
                ToolExecutionReceipt(
                    company_id=cid,
                    command_id="b2:0",
                    canonical_tool_name="create_issue",
                    exposed_tool_name="create_issue",
                    status="committed",
                    commit_seq=8,
                    error_code=None,
                    message="ok",
                    result={"entity_id": "issue:2"},
                ),
            ),
        )

        # Turn 3: 2 consecutive create_issue + open obligation/PR -> [COOLDOWN NOTE] in tail!
        ctx3 = _make_ctx(cid, dedup="d3", obligations=(open_ob,), records=(open_pr_rec,))
        bp3 = await decider.propose(ctx3)
        assert bp3.proposals[0].proposal_kind == "wait"
        assert bp3.proposals[0].wait_reason == "window_exhausted"
        turn3_req = provider.requests[-1]
        turn3_user = "\n".join(m.content for m in turn3_req.messages if m.role == "user")
        assert "[COOLDOWN NOTE]" in turn3_user
        assert "ob:review_pr_01" in turn3_user
        assert "pr:pending_01" in turn3_user
        # Never locks tool_choice / keeps all visible tools available
        assert len(turn3_req.tools) == 3

        # Direct helper check: no pending items -> returns None
        ctx_clear = _make_ctx(cid, dedup="d4", obligations=(), records=())
        assert (
            build_adjacent_action_cooldown_hint(["create_issue", "create_issue"], ctx_clear) is None
        )

    asyncio.run(_run())


def test_tc30_static_guards_story_viewer_under_500l_r11_and_no_sleep_random() -> None:
    root = Path(__file__).resolve().parents[2]
    viewer_path = root / "src" / "pgcompany" / "operations" / "story_viewer.py"
    viewer_lines = len(viewer_path.read_text(encoding="utf-8").splitlines())
    assert viewer_lines < 500, f"story_viewer.py exceeded <500L hard cap: {viewer_lines} lines"

    for rel in ("src/pgcompany/simulation/scheduler.py", "src/pgcompany/simulation/_work_burst.py"):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "random", f"{rel} must not import random"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "random", f"{rel} must not import from random"
            elif isinstance(node, ast.Attribute):
                assert node.attr != "sleep", f"{rel} must never call .sleep()"

    # Clean subprocess proof: importing operations.story_viewer loads ZERO evaluation/task_cases
    code = (
        "import sys\n"
        "import pgcompany.operations.story_viewer as sv\n"
        "bad_pfx = ('pgcompany.evaluation', 'pgcompany.store.task_cases_repo',\n"
        "           'pgcompany.store.verify_queries')\n"
        "bad = [m for m in sys.modules if m.startswith(bad_pfx)]\n"
        "assert not bad, f'R11 violation: {bad}'\n"
        "assert hasattr(sv, 'export_company_story_html')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"R11 subprocess failed:\n{proc.stderr}"


def test_tc30_story_viewer_helpers_and_validation_branches(tmp_path: Path) -> None:
    from pgcompany.operations.story_viewer import (
        _load_rollout_failures,
        _select_compare_pair,
        export_company_story_html,
    )

    assert _select_compare_pair(
        [
            {"actor_id": "actor:a", "actor_kind": "internal", "is_active": True},
            {"actor_id": "actor:b", "actor_kind": "internal", "is_active": True},
        ],
        None,
    ) == ("actor:a", "actor:b")
    assert _select_compare_pair(
        [
            {"actor_id": "actor:a", "actor_kind": "internal", "is_active": True},
            {"actor_id": "actor:ext", "actor_kind": "external", "is_active": True},
        ],
        None,
    ) == ("actor:a", "actor:ext")
    assert (
        _select_compare_pair(
            [{"actor_id": "actor:a", "actor_kind": "internal", "is_active": True}], None
        )
        is None
    )
    assert _load_rollout_failures(None, max_items=10) == []
    assert _load_rollout_failures(tmp_path / "does_not_exist.jsonl", max_items=10) == []

    roll = tmp_path / "r.jsonl"
    roll.write_text(
        '\n[]\n{"task_id":"t1","verification":{"overall_passed":false}}\n'
        '{"task_id":"t2","verification":{"execution_status":"env_error"}}\n',
        encoding="utf-8",
    )
    fails = _load_rollout_failures(roll, max_items=2)
    assert len(fails) == 2
    assert fails[0]["reasons"] == ["outcome_failed"]
    assert fails[1]["reasons"] == ["exec:env_error"]

    with pytest.raises(ValueError, match="max_events"):
        export_company_story_html(cast(Any, None), company_id=uuid.uuid4(), max_events=0)
    with pytest.raises(ValueError, match="max_entities"):
        export_company_story_html(cast(Any, None), company_id=uuid.uuid4(), max_entities=0)


def test_harden_tc30_p2_1_workload_keys_multiwrite_cooldown_and_cycle_check_unit() -> None:
    """Lock P2-1 real text arg keys, multi-write sum, clean cooldown set & P0-2 cycle detector."""
    cfg = WorkBurstConfig(jitter_max_minutes=0.0)
    six_hundred = " ".join(["deliverable"] * 600)
    for tname, key in (
        ("complete_meeting", "minutes_body"),
        ("submit_vendor_quote", "notes"),
        ("create_release", "notes"),
        ("merge_pull_request", "merge_note"),
        ("publish_meeting_transcript", "transcript_body"),
    ):
        assert count_proposal_words({key: six_hundred}) == 600, f"Missed key {key!r} for {tname}"
        delta = compute_workload_delta_minutes(tname, {key: six_hundred}, config=cfg)
        assert delta >= 25, f"Expected >=25m for 600 words in {tname}.{key}, got {delta}"

    # Multi-write workload sums across ALL committed writes in a barrier (not just [0])
    d_one = compute_barrier_workload_delta_minutes(
        [("send_message", {"body": " ".join(["word"] * 150)})], config=cfg
    )
    d_two = compute_barrier_workload_delta_minutes(
        [
            ("send_message", {"body": " ".join(["word"] * 150)}),
            ("publish_document", {"body": " ".join(["word"] * 300)}),
        ],
        config=cfg,
    )
    assert d_two > d_one

    # Real 3-pack creation tool names (zero phantom create_approval_request)
    assert "create_approval_request" not in _CREATION_TOOLS_FOR_COOLDOWN
    for real_tool in ("open_pull_request", "create_release", "allocate_inventory_lot"):
        assert real_tool in _CREATION_TOOLS_FOR_COOLDOWN

    # Phase-3 read tool receipt MUST NOT reset consecutive creation tool tracking
    cid = uuid.uuid4()
    open_ob = ObservedObligation(
        obligation_id="ob:wait_1",
        owner_id="actor:emp_01",
        requester_id="actor:emp_00",
        source_entity_id="doc:1",
        obligation_kind="task",
        state="open",
        due_at=_T0,
        required_artifact="Handle doc:1",
        witness_commit_seq=None,
    )
    provider = _ScriptedLLMProvider(
        [
            _mk_resp("c1", (LLMToolCall("a1", "create_issue", {"title": "A", "body": "a"}, "{}"),)),
            _mk_resp("rd", (LLMToolCall("a2", "read_record", {"entity_id": "doc:1"}, "{}"),)),
            _mk_resp("c2", (LLMToolCall("a3", "create_issue", {"title": "B", "body": "b"}, "{}"),)),
            _mk_resp("WAIT:no_actionable_work — done"),
        ]
    )
    decider = LLMBarrierDecider(provider, max_read_rounds=0)

    async def _run_read_skip() -> None:
        for idx, (tool_n, eid) in enumerate(
            [("create_issue", "issue:1"), ("read_record", "doc:1"), ("create_issue", "issue:2")],
            start=1,
        ):
            ctx = _make_ctx(cid, dedup=f"rs-{idx}", obligations=(open_ob,))
            await decider.propose(ctx)
            decider.on_barrier_committed(
                event=ctx.event,
                records=(),
                receipts=(
                    ToolExecutionReceipt(
                        company_id=cid,
                        command_id=f"c-{idx}",
                        canonical_tool_name=tool_n,
                        exposed_tool_name=tool_n,
                        status="committed",
                        commit_seq=idx,
                        error_code=None,
                        message="ok",
                        result={"entity_id": eid},
                    ),
                ),
            )
        ctx_final = _make_ctx(cid, dedup="rs-4", obligations=(open_ob,))
        await decider.propose(ctx_final)
        last_user = "\n".join(m.content for m in provider.requests[-1].messages if m.role == "user")
        assert "[COOLDOWN NOTE]" in last_user

    asyncio.run(_run_read_skip())

    # Pre-commit reporting cycle detector
    assert _find_reporting_cycle_in_map({"a": "b", "b": "c"}) is None
    cyc = _find_reporting_cycle_in_map({"emp_02": "emp_03", "emp_03": "emp_02", "emp_00": "root"})
    assert cyc is not None and "emp_02" in cyc and "emp_03" in cyc
