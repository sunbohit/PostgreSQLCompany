"""Pure offline unit tests for ``agents/llm_adapter.py`` state machine & async compaction seam."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest

from pgcompany.agents.compaction import LLMBackedCompactor
from pgcompany.agents.context_builder import HierarchicalContextBuilder
from pgcompany.agents.llm_adapter import (
    LLMDecisionAdapter,
    render_observation_prompt,
)
from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.llm import (
    LLMMessage,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMToolCall,
    LLMUsage,
)
from pgcompany.contracts.observation import (
    ObservationEnvelope,
    ObservedMemory,
    ObservedRecord,
)
from pgcompany.contracts.tools import ActorIdentity, ToolShellSpec
from pgcompany.contracts.trajectory import (
    ActionProposal,
    InfraErrorInfo,
    SessionStateSnapshot,
    StepOutcome,
    TurnRecord,
)
from pgcompany.contracts.verification import (
    StepMode,
    TaskAnchor,
    TaskContract,
    VerificationResult,
)

T0 = datetime(2026, 9, 20, 14, 30, tzinfo=UTC)

_READ_TOOL = ToolShellSpec(
    canonical_name="read_record",
    exposed_name="read_record",
    description="Read an authorized record.",
    parameters_schema={
        "type": "object",
        "properties": {"entity_id": {"type": "string"}},
        "required": ["entity_id"],
        "additionalProperties": False,
    },
)


def _make_obs(
    company_id: UUID,
    *,
    snapshot_seq: int = 12,
    n_records: int = 2,
    with_memory: bool = True,
) -> ObservationEnvelope:
    records = tuple(
        ObservedRecord(
            entity_id=f"doc:plan_{i}",
            version=1 + (i % 2),
            entity_type="document",
            title=f"Plan {i}",
            body_text=f"Full body for doc:plan_{i} v{1 + (i % 2)}.",
            summary_snippet=f"Summary for doc:plan_{i} v{1 + (i % 2)}.",
            parent_entity_id="proj:meridian" if i == 0 else None,
            parent_title="Meridian" if i == 0 else "",
            occurred_at=T0,
            available_at=T0,
            effective_time=T0,
            commit_seq=snapshot_seq,
            actor_id="actor:maya",
            binary_sha256=None,
        )
        for i in range(n_records)
    )
    memories = (
        (
            ObservedMemory(
                memory_id=uuid4(),
                memory_kind="summary",
                content_text="doc:plan_0 review is scheduled for 2026-09-28; budget pending.",
                confidence=0.9,
                observed_seq=snapshot_seq,
                observed_at=T0,
                source_entity_refs=("doc:plan_0",),
            ),
        )
        if with_memory
        else ()
    )
    return ObservationEnvelope(
        company_id=company_id,
        principal_id="actor:maya",
        snapshot_seq=snapshot_seq,
        as_of=T0,
        policy_version="v1",
        records=records,
        memories=memories,
    )


def _make_response(
    *,
    text: str = "",
    tool_calls: tuple[LLMToolCall, ...] = (),
    stop_reason: str = "stop",
    input_tokens: int = 50,
    cached_tokens: int = 20,
    output_tokens: int = 15,
    cost_usd: float = 0.001,
) -> LLMResponse:
    return LLMResponse(
        text=text,
        tool_calls=tool_calls,
        stop_reason=stop_reason,
        requested_model="mock-gpt",
        served_model="mock-gpt",
        provider_id="mock_p",
        profile_id="actor_default",
        dialect="openai_chat",
        latency_ms=12.5,
        usage=LLMUsage(
            input_tokens=input_tokens,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=cost_usd,
        ),
    )


class _ScriptedProvider:
    """In-memory ``LLMProvider`` serving scripted responses and recording all requests."""

    def __init__(self, responses: Sequence[LLMResponse | Exception]) -> None:
        self._items = list(responses)
        self.requests: list[LLMRequest] = []

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self._items:
            raise AssertionError("ScriptedProvider ran out of responses")
        nxt = self._items.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    async def aclose(self) -> None:
        return None


class _FakeEnvSession:
    """Pure offline ``AdapterEnvSession`` (zero PostgreSQL, zero LocalEnvSession coupling)."""

    def __init__(
        self,
        obs: ObservationEnvelope,
        *,
        step_script: Sequence[StepOutcome] = (),
        max_steps: int = 10,
    ) -> None:
        self._obs = obs
        self._anchor = TaskAnchor(
            company_id=obs.company_id,
            principal_id=obs.principal_id,
            snapshot_seq=obs.snapshot_seq,
            as_of=obs.as_of,
        )
        self._step_script = list(step_script)
        self._max_steps = max_steps
        self._done = False
        self._final_response: str | None = None
        self.step_proposals: list[ActionProposal] = []
        self.recorded_infra_errors: list[InfraErrorInfo] = []
        self.recorded_parse_errors: list[tuple[str, str, str]] = []
        self.terminated_reasons: list[tuple[str, str | None]] = []

    @property
    def system_prompt_text(self) -> str:
        return "System prompt for Maya."

    @property
    def prefix_sha256(self) -> str:
        return "deadbeef" * 8

    @property
    def visible_tools(self) -> tuple[ToolShellSpec, ...]:
        return (_READ_TOOL,)

    @property
    def done(self) -> bool:
        return self._done

    async def reset(
        self,
        anchor: TaskAnchor,
        branch: BranchScope | None = None,
        step_mode: StepMode | None = None,
    ) -> ObservationEnvelope:
        self._anchor = anchor
        self._done = False
        self._final_response = None
        return self._obs

    async def step(self, proposal: ActionProposal) -> StepOutcome:
        self.step_proposals.append(proposal)
        if self._step_script:
            out = self._step_script.pop(0)
            if out.done or out.infra_error is not None:
                self._done = True
            return out
        if proposal.proposal_kind == "final_response":
            self._final_response = proposal.content_text
            self._done = True
            return StepOutcome(
                step_index=len(self.step_proposals),
                receipt=None,
                observation=self._obs,
                done=True,
                emitted_turns=(),
            )
        reached_cap = len(self.step_proposals) >= self._max_steps
        if reached_cap:
            self._done = True
        payload = json.dumps({"status": "committed", "tool": proposal.tool_name})
        return StepOutcome(
            step_index=len(self.step_proposals),
            receipt=None,
            observation=self._obs,
            done=reached_cap,
            emitted_turns=(
                TurnRecord(
                    turn_index=len(self.step_proposals),
                    role="tool",
                    producer="env_returned",
                    content_text=payload,
                    tool_name=proposal.tool_name,
                ),
            ),
        )

    async def verify(self, contract: TaskContract) -> VerificationResult:
        raise NotImplementedError

    async def release(self) -> None:
        self._done = True

    def snapshot_state(self) -> SessionStateSnapshot:
        return SessionStateSnapshot(
            session_id="fake-session-1",
            anchor=self._anchor,
            domain_pack="knowledge_collab",
            current_seq=self._obs.snapshot_seq,
            prefix_sha256=self.prefix_sha256,
            turns=(),
            committed_command_ids=(),
            committed_write_tools=(),
            written_entity_ids=(),
            final_response=self._final_response,
            final_wait_reason=None,
            had_infra_error=bool(self.recorded_infra_errors),
            last_infra_error=self.recorded_infra_errors[-1] if self.recorded_infra_errors else None,
        )

    def record_infra_error(self, infra: InfraErrorInfo, /) -> None:
        self.recorded_infra_errors.append(infra)
        self._done = True

    def record_parse_error_turn(
        self,
        *,
        raw_text: str,
        tool_name: str,
        raw_arguments_json: str,
        error_message: str,
        token_ids: tuple[int, ...] | None = None,
        logprobs: tuple[float, ...] | None = None,
    ) -> None:
        self.recorded_parse_errors.append((tool_name, raw_arguments_json, error_message))

    def terminate_episode_without_response(
        self,
        reason: str,
        *,
        stop_reason: str | None = None,
        token_ids: tuple[int, ...] | None = None,
        logprobs: tuple[float, ...] | None = None,
    ) -> None:
        self.terminated_reasons.append((reason, stop_reason))
        self._done = True


def test_render_observation_prompt_truncates_records_and_renders_memories() -> None:
    cid = uuid4()
    obs = _make_obs(cid, n_records=5, with_memory=True)
    rendered = render_observation_prompt(obs, "Summarize Meridian status.", max_records=2)
    assert "(5 total)" in rendered
    assert "3 more records omitted" in rendered
    assert "[in Meridian]" in rendered
    assert "[summary]" in rendered
    assert "Summarize Meridian status." in rendered


def test_adapter_constructor_validation() -> None:
    prov = _ScriptedProvider([])
    with pytest.raises(ValueError, match="max_turns"):
        LLMDecisionAdapter(prov, max_turns=0)
    with pytest.raises(ValueError, match="max_parse_retries"):
        LLMDecisionAdapter(prov, max_parse_retries=-1)


def test_adapter_multi_turn_tool_call_and_total_usage() -> None:
    cid = uuid4()
    anchor = TaskAnchor(company_id=cid, principal_id="actor:maya", snapshot_seq=12, as_of=T0)
    session = _FakeEnvSession(_make_obs(cid))
    prov = _ScriptedProvider(
        [
            _make_response(
                text="Checking doc:plan_0",
                tool_calls=(
                    LLMToolCall(
                        call_id="c1",
                        name="read_record",
                        arguments={"entity_id": "doc:plan_0"},
                        raw_arguments_json='{"entity_id":"doc:plan_0"}',
                    ),
                ),
                stop_reason="tool_calls",
                input_tokens=100,
                cached_tokens=0,
                output_tokens=20,
                cost_usd=0.002,
            ),
            _make_response(
                text="Review date is 2026-09-28; budget pending.",
                input_tokens=140,
                cached_tokens=90,
                output_tokens=30,
                cost_usd=0.003,
            ),
        ]
    )
    adapter = LLMDecisionAdapter(prov, role="actor_main", max_turns=4)
    res = asyncio.run(adapter.run_episode(session, anchor, "Check plan status."))

    assert res.terminated_reason == "final_response"
    assert res.final_response == "Review date is 2026-09-28; budget pending."
    assert res.infra_error is None
    assert len(res.calls) == 2
    assert res.total_usage.input_tokens == 240
    assert res.total_usage.cached_tokens == 90
    assert res.total_usage.output_tokens == 50
    assert res.total_usage.estimated_cost_usd == 0.005
    assert prov.requests[0].company_id == cid


def test_adapter_session_max_steps_skips_sibling_tool_calls() -> None:
    cid = uuid4()
    anchor = TaskAnchor(company_id=cid, principal_id="actor:maya", snapshot_seq=12, as_of=T0)
    session = _FakeEnvSession(_make_obs(cid), max_steps=1)
    prov = _ScriptedProvider(
        [
            _make_response(
                tool_calls=(
                    LLMToolCall("c1", "read_record", {"entity_id": "doc:plan_0"}, "{}"),
                    LLMToolCall("c2", "read_record", {"entity_id": "doc:plan_1"}, "{}"),
                ),
                stop_reason="tool_calls",
            ),
        ]
    )
    adapter = LLMDecisionAdapter(prov, max_turns=4)
    res = asyncio.run(adapter.run_episode(session, anchor, "Read two docs."))

    assert res.terminated_reason == "session_max_steps"
    assert res.infra_error is None
    # Only the 1st tool call hit session.step(); sibling c2 was skipped cleanly
    assert len(session.step_proposals) == 1
    assert len(res.step_outcomes) == 1


def test_adapter_max_turns_and_session_infra_error_and_llm_infra_error() -> None:
    cid = uuid4()
    anchor = TaskAnchor(company_id=cid, principal_id="actor:maya", snapshot_seq=12, as_of=T0)
    tc = LLMToolCall("c1", "read_record", {"entity_id": "doc:plan_0"}, '{"entity_id":"doc:plan_0"}')

    # 1. adapter_max_turns
    s1 = _FakeEnvSession(_make_obs(cid), max_steps=10)
    p1 = _ScriptedProvider(
        [
            _make_response(tool_calls=(tc,), stop_reason="tool_calls"),
            _make_response(tool_calls=(tc,), stop_reason="tool_calls"),
        ]
    )
    res1 = asyncio.run(LLMDecisionAdapter(p1, max_turns=2).run_episode(s1, anchor, "Loop."))
    assert res1.terminated_reason == "adapter_max_turns"
    assert len(res1.calls) == 2

    # 2. session_infra_error aborts mid-batch and skips sibling tool call
    err = InfraErrorInfo(error_type="StaleEpochError", message="epoch fenced", retryable=False)
    s2 = _FakeEnvSession(
        _make_obs(cid),
        step_script=[
            StepOutcome(step_index=1, receipt=None, observation=None, done=True, infra_error=err)
        ],
    )
    p2 = _ScriptedProvider(
        [
            _make_response(
                tool_calls=(
                    tc,
                    LLMToolCall("c2", "read_record", {"entity_id": "doc:plan_1"}, "{}"),
                ),
                stop_reason="tool_calls",
            )
        ]
    )
    res2 = asyncio.run(LLMDecisionAdapter(p2, max_turns=3).run_episode(s2, anchor, "Infra."))
    assert res2.terminated_reason == "session_infra_error"
    assert res2.infra_error == err
    assert len(s2.step_proposals) == 1

    # 3. llm_infra_error records InfraErrorInfo on session
    s3 = _FakeEnvSession(_make_obs(cid))
    p3 = _ScriptedProvider([LLMRateLimitError("429 busy", status_code=429)])
    res3 = asyncio.run(LLMDecisionAdapter(p3, max_turns=3).run_episode(s3, anchor, "429."))
    assert res3.terminated_reason == "llm_infra_error"
    assert res3.infra_error is not None
    assert res3.infra_error.error_type == "LLMRateLimitError"
    assert res3.infra_error.retryable is True
    assert len(s3.recorded_infra_errors) == 1


def test_adapter_output_truncated_and_parse_error_exhausted_with_safe_replay() -> None:
    cid = uuid4()
    anchor = TaskAnchor(company_id=cid, principal_id="actor:maya", snapshot_seq=12, as_of=T0)

    # 1. output_truncated (empty text + incomplete stop reason -> model fail, NOT infra_error)
    s_trunc = _FakeEnvSession(_make_obs(cid))
    p_trunc = _ScriptedProvider(
        [_make_response(text="", stop_reason="incomplete:max_output_tokens")]
    )
    res_trunc = asyncio.run(LLMDecisionAdapter(p_trunc).run_episode(s_trunc, anchor, "Trunc."))
    assert res_trunc.terminated_reason == "output_truncated"
    assert res_trunc.infra_error is None
    assert s_trunc.terminated_reasons == [("output_truncated", "incomplete:max_output_tokens")]

    # 2. parse_error_exhausted with sibling tool call & safe "{}" history replay
    bad_tc = LLMToolCall("bad1", "read_record", None, '{"entity_id":', parse_error="Invalid JSON")
    good_sib = LLMToolCall("ok2", "read_record", {"entity_id": "doc:plan_0"}, "{}")
    s_parse = _FakeEnvSession(_make_obs(cid))
    p_parse = _ScriptedProvider(
        [
            _make_response(tool_calls=(bad_tc, good_sib), stop_reason="tool_calls"),
            _make_response(tool_calls=(bad_tc,), stop_reason="tool_calls"),
        ]
    )
    res_parse = asyncio.run(
        LLMDecisionAdapter(p_parse, max_parse_retries=1).run_episode(s_parse, anchor, "Parse.")
    )
    assert res_parse.terminated_reason == "parse_error_exhausted"
    assert res_parse.infra_error is None
    assert len(res_parse.parse_errors) == 2
    assert len(s_parse.recorded_parse_errors) == 2
    assert s_parse.terminated_reasons == [("parse_error_exhausted", None)]
    # Second request MUST replay valid "{}" JSON for the malformed call + sibling skipped message
    replay_msgs = p_parse.requests[1].messages
    assistant_replay = [m for m in replay_msgs if m.role == "assistant"][0]
    assert assistant_replay.tool_calls[0].raw_arguments_json == "{}"
    tool_replays = [m for m in replay_msgs if m.role == "tool"]
    assert any("sibling tool call" in m.content for m in tool_replays)


def test_adapter_wires_async_context_builder_and_llm_backed_compactor() -> None:
    cid = uuid4()
    obs = _make_obs(cid)
    anchor = TaskAnchor(company_id=cid, principal_id="actor:maya", snapshot_seq=12, as_of=T0)
    session = _FakeEnvSession(obs, max_steps=10)

    # Dedicated provider for LLMBackedCompactor to verify async aassemble() is invoked with cid!
    compactor_provider = _ScriptedProvider(
        [
            _make_response(
                text=(
                    "Summary: doc:plan_0 v1 review is 2026-09-28; budget approval remains pending "
                    "unless client signs off."
                )
            )
        ]
    )
    actor_identity = ActorIdentity(
        company_id=cid,
        actor_id="actor:maya",
        actor_kind="internal",
        display_name="Maya",
        role_title="Lead",
        timezone="UTC",
    )
    builder = HierarchicalContextBuilder(
        actor=actor_identity,
        visible_tools=(_READ_TOOL,),
        max_dialog_chars=260,  # small threshold so Turn 2 triggers async LLMBackedCompactor!
        max_summary_chars=300,
        keep_recent_blocks=1,
        async_compactor=LLMBackedCompactor(compactor_provider),
    )
    static_prefix = builder.static_prefix

    tc1 = LLMToolCall(
        "c1", "read_record", {"entity_id": "doc:plan_0"}, '{"entity_id":"doc:plan_0"}'
    )
    actor_provider = _ScriptedProvider(
        [
            _make_response(
                text="Reading doc:plan_0 v1 (2026-09-28); budget not approved yet. " + ("x" * 180),
                tool_calls=(tc1,),
                stop_reason="tool_calls",
            ),
            _make_response(text="Final answer: review 2026-09-28, budget pending."),
        ]
    )
    adapter = LLMDecisionAdapter(actor_provider, context_builder=builder, max_turns=4)
    res = asyncio.run(
        adapter.run_episode(
            session, anchor, "Check doc:plan_0 review date and whether budget is approved."
        )
    )

    assert res.terminated_reason == "final_response"
    assert len(compactor_provider.requests) == 1, "Expected async LLMBackedCompactor to run!"
    assert compactor_provider.requests[0].company_id == cid
    # Prefix cache key & tools came from HierarchicalContextBuilder.static_prefix
    assert actor_provider.requests[0].prefix_cache_key == static_prefix.sha256
    assert actor_provider.requests[1].prefix_cache_key == static_prefix.sha256

    # Also verify a pure sync-only ContextBuilder (without abuild_turn_context) works cleanly
    class _SyncOnlyBuilder:
        def build_turn_context(
            self,
            *,
            obs: ObservationEnvelope,
            task_prompt: str,
            history: Sequence[LLMMessage],
            turn_number: int,
        ) -> tuple[str | None, tuple[LLMMessage, ...]]:
            return "Sync override prefix", (
                LLMMessage(role="user", content=f"Turn {turn_number}: {task_prompt}"),
            )

    s_sync = _FakeEnvSession(obs)
    p_sync = _ScriptedProvider([_make_response(text="Done via sync builder.")])
    res_sync = asyncio.run(
        LLMDecisionAdapter(p_sync, context_builder=_SyncOnlyBuilder()).run_episode(
            s_sync, anchor, "Sync check."
        )
    )
    assert res_sync.terminated_reason == "final_response"
    assert p_sync.requests[0].system_prefix == "Sync override prefix"
    assert p_sync.requests[0].messages[0].content == "Turn 1: Sync check."
