"""Unified ``EnvSession`` Protocol and single-machine ``LocalEnvSession`` (TC-09 / Plan 04).

Shared entry point for simulation episodes, black-box verification, and Path A RL rollouts
(``R2-AGENTS-NO-STORE``, ``R6-PACKAGE-DECOUPLING``): short-lived connections via ``conn_factory``,
byte-stable ``prefix_sha256``, exact ``producer`` tagging, and strict ``infra_error`` isolation.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any, Protocol

import psycopg

from pgcompany.agents import _session_helpers as _sh
from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.evidence import ReadCoverage, RecordPage
from pgcompany.contracts.kernel import UnsupportedBranchError
from pgcompany.contracts.observation import MemoryRevocationMode, ObservationEnvelope
from pgcompany.contracts.reactive import (
    REACTIVE_COMMAND_ID_PREFIX,
    PreloadedContextTurn,
    ReactiveResponder,
    ReactiveStepContext,
    RecordedReactiveEvent,
    is_reserved_reactive_command_id,
)
from pgcompany.contracts.tools import (
    ActorIdentity,
    ToolCallRequest,
    ToolExecutionReceipt,
    ToolShellProfile,
    ToolShellSpec,
)
from pgcompany.contracts.trajectory import (
    ActionProposal,
    InfraErrorInfo,
    SessionStateSnapshot,
    StepOutcome,
    TrajectoryRecord,
    TurnRecord,
)
from pgcompany.contracts.verification import (
    StepMode,
    TaskAnchor,
    TaskContract,
    VerificationResult,
)
from pgcompany.domains import build_default_registry
from pgcompany.evaluation.contract import DefaultSessionVerifier, SessionVerifier
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.retrieval.session_tools import update_cumulative_read_coverage

ConnFactory = Callable[[], AbstractContextManager[psycopg.Connection[Any]]]


class SessionStateError(RuntimeError):
    """Raised when ``step()`` or ``verify()`` is called on an uninitialized/released session."""


class EnvSession(Protocol):
    """Standard stateless-between-turns session interface shared by sim, eval, and Path A RL."""

    async def reset(
        self,
        anchor: TaskAnchor,
        branch: BranchScope | None = None,
        step_mode: StepMode = "frozen_company",
    ) -> ObservationEnvelope: ...

    async def step(self, proposal: ActionProposal) -> StepOutcome: ...

    async def verify(self, contract: TaskContract) -> VerificationResult: ...

    async def release(self) -> None: ...


class LocalEnvSession:
    """Single-machine ``EnvSession`` supporting ``frozen_company`` & ``reactive_sim`` on PG 17."""

    def __init__(
        self,
        conn_factory: ConnFactory,
        *,
        registry: DomainPackRegistry | None = None,
        shell_profile: ToolShellProfile | None = None,
        memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
        system_instructions: str = _sh.DEFAULT_SYSTEM_INSTRUCTIONS,
        verifier: SessionVerifier | None = None,
        max_steps: int = 32,
        record_shown_receipts: bool = False,
        refresh_observation_on_write: bool = True,
        enable_retrieval_tools: bool = False,
        retriever: PgHybridRetriever | None = None,
        response_formatter: Callable[[ToolExecutionReceipt], str] | None = None,
        fault_injector: (
            Callable[[int, ActionProposal, ToolCallRequest], ToolExecutionReceipt | None] | None
        ) = None,
        session_id: str | None = None,
        wrap_up_hint_threshold: int | None = None,
        reactive_responder: ReactiveResponder | None = None,
        preloaded_context_turns: Sequence[PreloadedContextTurn] = (),
    ) -> None:
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("LocalEnvSession.max_steps must be an integer >= 1")
        if wrap_up_hint_threshold is not None and (
            type(wrap_up_hint_threshold) is not int or wrap_up_hint_threshold < 1
        ):
            raise ValueError("LocalEnvSession.wrap_up_hint_threshold must be an integer >= 1")
        self._conn_factory = conn_factory
        self._registry = registry or build_default_registry()
        self._shell_profile = shell_profile
        self._memory_revocation_mode: MemoryRevocationMode = memory_revocation_mode
        self._system_instructions = system_instructions
        self._verifier: SessionVerifier = verifier or DefaultSessionVerifier()
        self._max_steps = max_steps
        self._wrap_up_hint_threshold = wrap_up_hint_threshold
        self._reactive_responder: ReactiveResponder | None = reactive_responder
        self._preloaded_context_turns: tuple[PreloadedContextTurn, ...] = tuple(
            preloaded_context_turns
        )
        self._step_mode: StepMode = "frozen_company"
        self._record_shown_receipts = record_shown_receipts
        self._refresh_observation_on_write = refresh_observation_on_write
        self._enable_retrieval_tools = enable_retrieval_tools
        self._retriever: PgHybridRetriever | None = retriever
        self._response_formatter = response_formatter
        self._fault_injector = fault_injector
        self._base_session_id: str | None = session_id
        self._episode_index: int = 0
        self._session_id = session_id or f"sess-{uuid.uuid4().hex[:12]}"

        self._active = False
        self._done = False
        self._anchor: TaskAnchor | None = None
        self._branch: BranchScope | None = None
        self._domain_pack: str = ""
        self._actor: ActorIdentity | None = None
        self._visible_tools: tuple[ToolShellSpec, ...] = ()
        self._prefix_sha256: str = ""
        self._current_seq: int = 0
        self._step_count: int = 0
        self._clear_episode_buffers()

    def _clear_episode_buffers(self) -> None:
        self._turns: list[TurnRecord] = []
        self._last_observation: ObservationEnvelope | None = None
        self._committed_command_ids: list[str] = []
        self._committed_write_tools: list[str] = []
        self._written_entity_ids: set[str] = set()
        self._canonical_tool_calls: list[tuple[str, dict[str, Any]]] = []
        self._observed_inline_entity_ids: set[str] = set()
        self._read_coverage: dict[tuple[str, int], ReadCoverage] = {}
        self._reactive_events: list[RecordedReactiveEvent] = []
        self._final_response: str | None = None
        self._final_wait_reason: str | None = None
        self._had_infra_error: bool = False
        self._last_infra_error: InfraErrorInfo | None = None

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def prefix_sha256(self) -> str:
        return self._prefix_sha256

    @property
    def system_prompt_text(self) -> str:
        return self._turns[0].content_text if self._turns else ""

    @property
    def actor(self) -> ActorIdentity | None:
        return self._actor

    @property
    def visible_tools(self) -> tuple[ToolShellSpec, ...]:
        return self._visible_tools

    @property
    def done(self) -> bool:
        return self._done

    @property
    def max_steps(self) -> int:
        return self._max_steps

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def remaining_steps(self) -> int:
        return max(0, self._max_steps - self._step_count)

    def record_infra_error(
        self,
        infra: InfraErrorInfo,
        *,
        tool_name: str | None = None,
    ) -> TurnRecord:
        """Record an out-of-band infrastructure fault (e.g. LLM timeout/rate-limit/budget)."""
        anchor = self._require_active()
        self._had_infra_error = True
        self._last_infra_error = infra
        self._done = True
        err_turn = TurnRecord(
            turn_index=len(self._turns),
            producer="env_returned",
            role="tool",
            content_text=f"Infrastructure error ({infra.error_type}): {infra.message}",
            tool_name=tool_name,
            tool_receipt=None,
            infra_error=infra,
            snapshot_seq=self._current_seq,
            at_sim_time=anchor.as_of,
        )
        self._turns.append(err_turn)
        return err_turn

    def record_parse_error_turn(
        self,
        *,
        raw_text: str,
        tool_name: str,
        raw_arguments_json: str,
        error_message: str,
        token_ids: tuple[int, ...] | None = None,
        logprobs: tuple[float, ...] | None = None,
    ) -> tuple[TurnRecord, TurnRecord]:
        """Faithfully log a model tool-argument JSON parse failure in trajectory turns.

        Model formatting errors never set ``_had_infra_error`` (attributed to model, not env).
        """
        anchor = self._require_active()
        agent_turn, env_turn = _sh.build_parse_error_turns(
            len(self._turns),
            raw_text=raw_text,
            tool_name=tool_name,
            raw_arguments_json=raw_arguments_json,
            error_message=error_message,
            snapshot_seq=self._current_seq,
            at_sim_time=anchor.as_of,
            token_ids=token_ids,
            logprobs=logprobs,
        )
        self._turns.extend((agent_turn, env_turn))
        return agent_turn, env_turn

    def terminate_episode_without_response(
        self,
        reason: str,
        *,
        stop_reason: str | None = None,
        token_ids: tuple[int, ...] | None = None,
        logprobs: tuple[float, ...] | None = None,
    ) -> TurnRecord:
        """Close an episode as a completed model failure (NOT ``env_error``) without fabricating
        a synthetic ``final_response`` (e.g. ``parse_error_exhausted`` or ``output_truncated``).
        """
        anchor = self._require_active()
        emitted = _sh.build_terminate_without_response_turns(
            len(self._turns),
            reason=reason,
            snapshot_seq=self._current_seq,
            at_sim_time=anchor.as_of,
            stop_reason=stop_reason,
            token_ids=token_ids,
            logprobs=logprobs,
        )
        self._turns.extend(emitted)
        self._done = True
        return emitted[-1]

    def merge_read_coverage(self, page: RecordPage) -> ReadCoverage:
        """Merge a returned ``RecordPage`` into this episode's cumulative ``ReadCoverage``."""
        self._require_active()
        return update_cumulative_read_coverage(self._read_coverage, page)

    def record_audited_read_tool_call(
        self,
        *,
        canonical_tool_name: str,
        canonical_arguments: Mapping[str, Any],
        receipt: ToolExecutionReceipt,
        conn: psycopg.Connection[Any] | None = None,
    ) -> tuple[TurnRecord, TurnRecord]:
        """Record an out-of-band read tool call (e.g. ``/read_page`` / ``env_read_page``) into
        session ``turns``, ``canonical_tool_calls`` (Leg-3d), and optional visibility receipts.
        """
        anchor = self._require_active()
        if self._done:
            raise SessionStateError(
                "EnvSession episode has already terminated (done=True); call reset() first"
            )
        args_dict = dict(canonical_arguments)
        self._canonical_tool_calls.append((canonical_tool_name, args_dict))
        if conn is not None:
            _sh.maybe_record_shown_receipt(
                conn,
                enabled=self._record_shown_receipts,
                anchor=anchor,
                receipt=receipt,
                branch=self._branch,
            )
        agent_turn, env_turn = _sh.build_audited_read_turns(
            len(self._turns),
            args_dict=args_dict,
            receipt=receipt,
            snapshot_seq=self._current_seq,
            at_sim_time=anchor.as_of,
            response_formatter=self._response_formatter,
        )
        self._turns.extend((agent_turn, env_turn))
        return agent_turn, env_turn

    @property
    def turns(self) -> tuple[TurnRecord, ...]:
        return tuple(self._turns)

    async def __aenter__(self) -> LocalEnvSession:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.release()

    def _require_active(self) -> TaskAnchor:
        if not self._active or self._anchor is None:
            raise SessionStateError("EnvSession is not active; call reset() first")
        return self._anchor

    async def reset(
        self,
        anchor: TaskAnchor,
        branch: BranchScope | None = None,
        step_mode: StepMode | None = None,
    ) -> ObservationEnvelope:
        effective_mode: StepMode = anchor.step_mode if step_mode is None else step_mode
        if step_mode is not None and anchor.step_mode != step_mode:
            raise ValueError(
                f"anchor.step_mode={anchor.step_mode!r} conflicts with "
                f"reset(..., step_mode={step_mode!r})"
            )
        if effective_mode == "reactive_sim":
            if self._reactive_responder is None:
                raise NotImplementedError(
                    "step_mode='reactive_sim' requires an explicit reactive_responder "
                    "(e.g. ScriptedReactiveResponder or LLMReactiveResponder)."
                )
        elif effective_mode != "frozen_company":
            raise NotImplementedError(f"Unsupported step_mode={effective_mode!r}")
        if (
            branch is not None
            and branch.is_isolated
            and (branch.base_company_id != anchor.company_id)
        ):
            raise UnsupportedBranchError(
                f"BranchScope.base_company_id={branch.base_company_id} does not match "
                f"anchor.company_id={anchor.company_id}"
            )

        # Short-lived connection: single READ ONLY transaction for bootstrap + observe()
        domain_pack_id, actor, visible_tools, obs = _sh.bootstrap_session_sync(
            self._conn_factory,
            anchor=anchor,
            branch=branch,
            registry=self._registry,
            shell_profile=self._shell_profile,
            enable_retrieval_tools=self._enable_retrieval_tools,
            record_shown_receipts=self._record_shown_receipts,
        )

        prefix_text, prefix_digest = _sh.format_static_prefix(
            self._system_instructions, actor, visible_tools
        )

        self._episode_index += 1
        if self._base_session_id is not None:
            self._session_id = (
                self._base_session_id
                if self._episode_index == 1
                else f"{self._base_session_id}-ep{self._episode_index}"
            )
        else:
            self._session_id = f"sess-{uuid.uuid4().hex[:12]}"

        self._active = True
        self._done = False
        self._anchor = anchor
        self._branch = branch
        self._domain_pack = domain_pack_id
        self._step_mode = effective_mode
        self._actor = actor
        self._visible_tools = visible_tools
        self._prefix_sha256 = prefix_digest
        self._current_seq = anchor.snapshot_seq
        self._step_count = 0
        self._clear_episode_buffers()
        self._last_observation = obs
        self._observed_inline_entity_ids = _sh.extract_full_inline_entity_ids(obs)
        for hook in (self._fault_injector, self._reactive_responder):
            reset_fn = getattr(hook, "reset", None)
            if callable(reset_fn):
                reset_fn()
        self._turns = _sh.build_initial_turns(
            prefix_text, obs, anchor, self._preloaded_context_turns
        )
        return obs

    async def _run_reactive_hook(
        self,
        *,
        anchor: TaskAnchor,
        step_idx: int,
        proposal: ActionProposal,
        receipt: ToolExecutionReceipt | None,
    ) -> tuple[TurnRecord | None, ObservationEnvelope | None]:
        if self._step_mode != "reactive_sim" or self._reactive_responder is None:
            return None, self._last_observation
        ctx = ReactiveStepContext(
            session_id=self._session_id,
            company_id=anchor.company_id,
            principal_id=anchor.principal_id,
            domain_pack=self._domain_pack,
            step_index=step_idx,
            current_seq=self._current_seq,
            as_of=anchor.as_of,
            proposal=proposal,
            receipt=receipt,
            branch=self._branch,
            turns=tuple(self._turns),
        )
        # Strict Zero-DB-During-LLM: Agent PG txn is already closed before respond() runs!
        resp = await self._reactive_responder.respond(ctx)
        if resp is None:
            return None, self._last_observation
        new_seq, new_obs, reply_turn, recorded = await asyncio.to_thread(
            _sh.apply_reactive_response_sync,
            self._conn_factory,
            session_id=self._session_id,
            anchor=anchor,
            step_index=step_idx,
            current_seq=self._current_seq,
            last_observation=self._last_observation,
            response=resp,
            next_turn_index=len(self._turns),
            branch=self._branch,
            registry=self._registry,
            memory_revocation_mode=self._memory_revocation_mode,
            refresh_observation_on_write=self._refresh_observation_on_write,
        )
        self._current_seq = new_seq
        self._last_observation = new_obs
        if new_obs is not None:
            self._observed_inline_entity_ids.update(_sh.extract_full_inline_entity_ids(new_obs))
        if reply_turn is not None:
            self._turns.append(reply_turn)
        self._reactive_events.append(recorded)
        return reply_turn, new_obs

    def _abort_with_infra(
        self,
        *,
        step_idx: int,
        exc: BaseException,
        tool_name: str | None,
        prior_turns: tuple[TurnRecord, ...],
    ) -> StepOutcome:
        infra = _sh.build_infra_error(exc)
        err_turn = self.record_infra_error(infra, tool_name=tool_name)
        return StepOutcome(
            step_index=step_idx,
            receipt=None,
            observation=None,
            done=True,
            infra_error=infra,
            emitted_turns=(*prior_turns, err_turn),
        )

    async def step(self, proposal: ActionProposal) -> StepOutcome:
        anchor = self._require_active()
        if self._done:
            raise SessionStateError(
                "EnvSession episode has already terminated (done=True); call reset() first"
            )
        if proposal.command_id is not None and is_reserved_reactive_command_id(proposal.command_id):
            raise ValueError(
                f"Agent command_id {proposal.command_id!r} cannot use reserved prefix "
                f"{REACTIVE_COMMAND_ID_PREFIX!r}"
            )
        self._step_count += 1
        step_idx = self._step_count

        agent_turn = TurnRecord(
            turn_index=len(self._turns),
            producer="agent_generated",
            role="assistant",
            content_text=proposal.content_text,
            tool_name=proposal.tool_name,
            tool_arguments=(
                dict(proposal.arguments) if proposal.proposal_kind == "tool_call" else None
            ),
            snapshot_seq=self._current_seq,
            at_sim_time=anchor.as_of,
            token_ids=proposal.token_ids,
            logprobs=proposal.logprobs,
        )
        self._turns.append(agent_turn)

        if proposal.proposal_kind == "final_response":
            self._final_response = proposal.content_text
            self._done = True
            return StepOutcome(
                step_index=step_idx,
                receipt=None,
                observation=self._last_observation,
                done=True,
                infra_error=None,
                emitted_turns=(agent_turn,),
            )

        if proposal.proposal_kind == "wait":
            if (
                self._step_mode == "reactive_sim"
                and proposal.wait_reason == "need_clarification"
                and self._reactive_responder is not None
            ):
                try:
                    reply_turn, new_obs = await self._run_reactive_hook(
                        anchor=anchor, step_idx=step_idx, proposal=proposal, receipt=None
                    )
                except _sh.REACTIVE_INFRA_EXCEPTIONS as exc:
                    return self._abort_with_infra(
                        step_idx=step_idx, exc=exc, tool_name=None, prior_turns=(agent_turn,)
                    )
                if reply_turn is not None:
                    reached_max = self._step_count >= self._max_steps
                    if reached_max:
                        self._done = True
                    return StepOutcome(
                        step_index=step_idx,
                        receipt=None,
                        observation=new_obs,
                        done=reached_max,
                        infra_error=None,
                        emitted_turns=(agent_turn, reply_turn),
                    )
            self._final_wait_reason = proposal.wait_reason
            self._done = True
            return StepOutcome(
                step_index=step_idx,
                receipt=None,
                observation=self._last_observation,
                done=True,
                infra_error=None,
                emitted_turns=(agent_turn,),
            )

        if proposal.tool_name is None:
            raise ValueError("tool_call proposal requires tool_name")
        shell_match = next(
            (s for s in self._visible_tools if s.exposed_name == proposal.tool_name), None
        )
        if shell_match is not None:
            canon_args: dict[str, Any] = {
                shell_match.arg_map.get(str(k), str(k)): v for k, v in proposal.arguments.items()
            }
            self._canonical_tool_calls.append((shell_match.canonical_name, canon_args))
        else:
            self._canonical_tool_calls.append((proposal.tool_name, dict(proposal.arguments)))
        cmd_id = proposal.command_id or f"{self._session_id}:step-{step_idx}"
        req = ToolCallRequest(
            company_id=anchor.company_id,
            command_id=cmd_id,
            worker_epoch=anchor.worker_epoch,
            actor_id=anchor.principal_id,
            observed_seq=self._current_seq,
            as_of=anchor.as_of,
            tool_name=proposal.tool_name,
            arguments=dict(proposal.arguments),
        )

        try:
            injected = (
                self._fault_injector(step_idx, proposal, req)
                if self._fault_injector is not None
                else None
            )
            if injected is not None:
                receipt = injected
                obs = self._last_observation
            else:
                (
                    receipt,
                    self._current_seq,
                    obs,
                    self._retriever,
                ) = await asyncio.to_thread(
                    _sh.execute_agent_tool_sync,
                    self._conn_factory,
                    req=req,
                    anchor=anchor,
                    current_seq=self._current_seq,
                    last_observation=self._last_observation,
                    enable_retrieval_tools=self._enable_retrieval_tools,
                    retriever=self._retriever,
                    registry=self._registry,
                    shell_profile=self._shell_profile,
                    branch=self._branch,
                    memory_revocation_mode=self._memory_revocation_mode,
                    read_coverage=self._read_coverage,
                    record_shown_receipts=self._record_shown_receipts,
                    refresh_observation_on_write=self._refresh_observation_on_write,
                )
                if receipt.commit_seq is not None and receipt.status in ("committed", "scheduled"):
                    self._committed_command_ids.append(receipt.command_id)
                    self._committed_write_tools.append(receipt.canonical_tool_name)
                    self._written_entity_ids.update(_sh.extract_written_entity_ids(receipt))
        except _sh.INFRA_EXCEPTIONS as exc:
            return self._abort_with_infra(
                step_idx=step_idx, exc=exc, tool_name=proposal.tool_name, prior_turns=(agent_turn,)
            )

        self._last_observation = obs
        if obs is not None:
            self._observed_inline_entity_ids.update(_sh.extract_full_inline_entity_ids(obs))
        formatted_text, reached_max = _sh.format_step_tool_content(
            receipt,
            response_formatter=self._response_formatter,
            step_idx=step_idx,
            max_steps=self._max_steps,
            wrap_up_hint_threshold=self._wrap_up_hint_threshold,
        )
        env_turn = TurnRecord(
            turn_index=len(self._turns),
            producer="env_returned",
            role="tool",
            content_text=formatted_text,
            tool_name=receipt.exposed_tool_name,
            tool_receipt=receipt,
            snapshot_seq=self._current_seq,
            at_sim_time=anchor.as_of,
        )
        self._turns.append(env_turn)
        emitted_list: list[TurnRecord] = [agent_turn, env_turn]
        if not reached_max and self._step_mode == "reactive_sim":
            try:
                reply_turn, obs = await self._run_reactive_hook(
                    anchor=anchor, step_idx=step_idx, proposal=proposal, receipt=receipt
                )
            except _sh.REACTIVE_INFRA_EXCEPTIONS as exc:
                return self._abort_with_infra(
                    step_idx=step_idx,
                    exc=exc,
                    tool_name=proposal.tool_name,
                    prior_turns=(agent_turn, env_turn),
                )
            if reply_turn is not None:
                emitted_list.append(reply_turn)
        if reached_max:
            self._done = True
        return StepOutcome(
            step_index=step_idx,
            receipt=receipt,
            observation=obs,
            done=reached_max,
            infra_error=None,
            emitted_turns=tuple(emitted_list),
        )

    def snapshot_state(self) -> SessionStateSnapshot:
        anchor = self._require_active()
        return SessionStateSnapshot(
            session_id=self._session_id,
            anchor=anchor,
            domain_pack=self._domain_pack,
            current_seq=self._current_seq,
            prefix_sha256=self._prefix_sha256,
            turns=tuple(self._turns),
            committed_command_ids=tuple(self._committed_command_ids),
            committed_write_tools=tuple(self._committed_write_tools),
            written_entity_ids=tuple(sorted(self._written_entity_ids)),
            final_response=self._final_response,
            final_wait_reason=self._final_wait_reason,
            had_infra_error=self._had_infra_error,
            last_infra_error=self._last_infra_error,
            canonical_tool_calls=tuple(self._canonical_tool_calls),
            observed_inline_entity_ids=tuple(sorted(self._observed_inline_entity_ids)),
            reactive_events=tuple(ev.to_dict() for ev in self._reactive_events),
        )

    async def verify(self, contract: TaskContract) -> VerificationResult:
        anchor = self._require_active()
        if (
            contract.anchor.company_id != anchor.company_id
            or contract.anchor.principal_id != anchor.principal_id
            or contract.anchor.snapshot_seq != anchor.snapshot_seq
            or contract.anchor.as_of != anchor.as_of
        ):
            raise ValueError(
                "TaskContract anchor (company_id, principal_id, snapshot_seq, as_of) "
                "does not match active session anchor"
            )
        state = self.snapshot_state()
        if state.had_infra_error:
            msg = (
                state.last_infra_error.message
                if state.last_infra_error is not None
                else "Infrastructure failure during episode"
            )
            return _sh.env_error_verification(
                "infra_health", f"Episode aborted by infra_error: {msg}"
            )
        try:
            with self._conn_factory() as conn:
                return self._verifier.verify(conn, contract, state, branch=self._branch)
        except (psycopg.Error, OSError, TimeoutError) as exc:
            return _sh.env_error_verification(
                "verifier_infra_error", f"Verifier failed with {type(exc).__name__}: {exc}"
            )

    def build_trajectory(
        self,
        *,
        task_id: str,
        verification: VerificationResult,
        counterfactual_group_id: str | None = None,
        trajectory_id: str | None = None,
    ) -> TrajectoryRecord:
        """Assemble a validated ``TrajectoryRecord`` from the active session state."""
        anchor = self._require_active()
        return TrajectoryRecord(
            trajectory_id=trajectory_id or f"traj-{self._session_id}-{task_id}",
            company_id=anchor.company_id,
            domain_pack=self._domain_pack,
            split_tag=anchor.split_tag,
            data_provenance=anchor.data_provenance,
            task_id=task_id,
            counterfactual_group_id=counterfactual_group_id,
            anchor=anchor,
            prefix_sha256=self._prefix_sha256,
            turns=tuple(self._turns),
            verification=verification,
            reactive_events=tuple(ev.to_dict() for ev in self._reactive_events),
        )

    async def release(self) -> None:
        self._active = False
        self._done = False
        self._clear_episode_buffers()
