"""Unified ``EnvSession`` Protocol and single-machine ``LocalEnvSession`` (TC-09 / Plan 04).

Shared entry point for simulation episodes, black-box verification, and Path A RL rollouts
(``R2-AGENTS-NO-STORE``, ``R6-PACKAGE-DECOUPLING``): short-lived connections via ``conn_factory``,
byte-stable ``prefix_sha256``, exact ``producer`` tagging, and strict ``infra_error`` isolation.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from typing import Any, Protocol

import psycopg

from pgcompany.agents._session_helpers import (
    DEFAULT_SYSTEM_INSTRUCTIONS as _DEFAULT_SYSTEM_INSTRUCTIONS,
)
from pgcompany.agents._session_helpers import (
    INFRA_EXCEPTIONS as _INFRA_EXCEPTIONS,
)
from pgcompany.agents._session_helpers import (
    build_audited_read_turns as _build_audited_read_turns,
)
from pgcompany.agents._session_helpers import (
    build_parse_error_turns as _build_parse_error_turns,
)
from pgcompany.agents._session_helpers import (
    build_terminate_without_response_turns as _build_terminate_without_response_turns,
)
from pgcompany.agents._session_helpers import (
    env_error_verification as _env_error_verification,
)
from pgcompany.agents._session_helpers import (
    extract_written_entity_ids as _extract_written_entity_ids,
)
from pgcompany.agents._session_helpers import (
    format_static_prefix as _format_static_prefix,
)
from pgcompany.agents._session_helpers import (
    format_tool_receipt_text as _format_tool_receipt_text,
)
from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.evidence import ReadCoverage, RecordPage
from pgcompany.contracts.kernel import UnsupportedBranchError
from pgcompany.contracts.observation import (
    MemoryRevocationMode,
    ObservationEnvelope,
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
from pgcompany.kernel.acl import record_shown_visibility_receipt
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.kernel.tool_compile import execute_tool, load_session_bootstrap_cur
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.retrieval.session_tools import (
    execute_session_retrieval_tool,
    list_session_retrieval_tools,
    update_cumulative_read_coverage,
)
from pgcompany.simulation.observe import observe

ConnFactory = Callable[[], AbstractContextManager[psycopg.Connection[Any]]]


def _extract_full_inline_entity_ids(obs: ObservationEnvelope) -> set[str]:
    """Return entity IDs whose complete text fits untruncated inside ``summary_snippet``."""
    out: set[str] = set()
    for rec in obs.records:
        collapsed = " ".join(rec.body_text.split())
        if collapsed and collapsed == rec.summary_snippet:
            out.add(rec.entity_id)
    return out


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
    """Single-machine ``EnvSession`` supporting ``frozen_company`` mode on PostgreSQL 17."""

    def __init__(
        self,
        conn_factory: ConnFactory,
        *,
        registry: DomainPackRegistry | None = None,
        shell_profile: ToolShellProfile | None = None,
        memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
        system_instructions: str = _DEFAULT_SYSTEM_INSTRUCTIONS,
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
        self._turns: list[TurnRecord] = []
        self._last_observation: ObservationEnvelope | None = None
        self._committed_command_ids: list[str] = []
        self._committed_write_tools: list[str] = []
        self._written_entity_ids: set[str] = set()
        self._canonical_tool_calls: list[tuple[str, dict[str, Any]]] = []
        self._observed_inline_entity_ids: set[str] = set()
        self._read_coverage: dict[tuple[str, int], ReadCoverage] = {}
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
        agent_turn, env_turn = _build_parse_error_turns(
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
        emitted = _build_terminate_without_response_turns(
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

    def _maybe_record_shown_receipt(
        self,
        conn: psycopg.Connection[Any],
        anchor: TaskAnchor,
        receipt: ToolExecutionReceipt,
    ) -> None:
        if (
            self._record_shown_receipts
            and receipt.canonical_tool_name in ("read_record", "read_record_page")
            and receipt.status == "committed"
            and isinstance(receipt.result.get("entity_id"), str)
            and isinstance(receipt.result.get("version"), int)
            and isinstance(receipt.result.get("commit_seq"), int)
        ):
            record_shown_visibility_receipt(
                conn,
                company_id=anchor.company_id,
                principal_id=anchor.principal_id,
                entity_id=receipt.result["entity_id"],
                version=receipt.result["version"],
                at_sim_time=anchor.as_of,
                commit_seq=receipt.result["commit_seq"],
                branch=self._branch,
            )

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
            self._maybe_record_shown_receipt(conn, anchor, receipt)
        agent_turn, env_turn = _build_audited_read_turns(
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
        if effective_mode != "frozen_company":
            raise NotImplementedError(
                f"step_mode={effective_mode!r} requires the M3 discrete-event scheduler (TC-14); "
                "Phase 1 LocalEnvSession supports step_mode='frozen_company'."
            )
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
        with self._conn_factory() as conn:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION READ ONLY")
                domain_pack_id, actor = load_session_bootstrap_cur(
                    cur,
                    company_id=anchor.company_id,
                    principal_id=anchor.principal_id,
                    branch=branch,
                    snapshot_seq=anchor.snapshot_seq,
                )
                visible_tools = self._registry.list_visible_tools(
                    domain_pack_id, actor, shell_profile=self._shell_profile
                )
                if self._enable_retrieval_tools:
                    visible_tools = (
                        *visible_tools,
                        *list_session_retrieval_tools(self._shell_profile),
                    )
                obs = observe(
                    conn,
                    company_id=anchor.company_id,
                    principal_id=anchor.principal_id,
                    snapshot_seq=anchor.snapshot_seq,
                    as_of=anchor.as_of,
                    policy_version=anchor.policy_version,
                    branch=branch,
                )
            if self._record_shown_receipts:
                for rec in obs.records:
                    record_shown_visibility_receipt(
                        conn,
                        company_id=anchor.company_id,
                        principal_id=anchor.principal_id,
                        entity_id=rec.entity_id,
                        version=rec.version,
                        at_sim_time=anchor.as_of,
                        commit_seq=rec.commit_seq,
                        branch=branch,
                    )

        prefix_text, prefix_digest = _format_static_prefix(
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
        self._actor = actor
        self._visible_tools = visible_tools
        self._prefix_sha256 = prefix_digest
        self._current_seq = anchor.snapshot_seq
        self._step_count = 0
        self._last_observation = obs
        self._committed_command_ids = []
        self._committed_write_tools = []
        self._written_entity_ids = set()
        self._canonical_tool_calls = []
        self._observed_inline_entity_ids = _extract_full_inline_entity_ids(obs)
        self._read_coverage = {}
        reset_fn = getattr(self._fault_injector, "reset", None)
        if callable(reset_fn):
            reset_fn()
        self._final_response = None
        self._final_wait_reason = None
        self._had_infra_error = False
        self._last_infra_error = None
        self._turns = [
            TurnRecord(
                turn_index=0,
                producer="system_prompt",
                role="system",
                content_text=prefix_text,
            ),
            TurnRecord(
                turn_index=1,
                producer="env_returned",
                role="user",
                content_text=(
                    f"Initial observation at seq={anchor.snapshot_seq}, "
                    f"as_of={anchor.as_of.isoformat()}: "
                    f"{len(obs.records)} visible record(s), {len(obs.memories)} memory item(s)."
                ),
                snapshot_seq=anchor.snapshot_seq,
                at_sim_time=anchor.as_of,
            ),
        ]
        return obs

    async def step(self, proposal: ActionProposal) -> StepOutcome:
        anchor = self._require_active()
        if self._done:
            raise SessionStateError(
                "EnvSession episode has already terminated (done=True); call reset() first"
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
                with self._conn_factory() as conn:
                    ret_receipt: ToolExecutionReceipt | None = None
                    if self._enable_retrieval_tools:
                        if self._retriever is None:
                            self._retriever = PgHybridRetriever(allow_cache_write=False)
                        ret_receipt = execute_session_retrieval_tool(
                            conn,
                            req,
                            retriever=self._retriever,
                            shell_profile=self._shell_profile,
                            branch=self._branch,
                            coverage_tracker=self._read_coverage,
                        )
                    receipt = (
                        ret_receipt
                        if ret_receipt is not None
                        else execute_tool(
                            conn,
                            req,
                            registry=self._registry,
                            shell_profile=self._shell_profile,
                            branch=self._branch,
                            memory_revocation_mode=self._memory_revocation_mode,
                        )
                    )
                    if receipt.commit_seq is not None and receipt.status in (
                        "committed",
                        "scheduled",
                    ):
                        self._committed_command_ids.append(receipt.command_id)
                        self._committed_write_tools.append(receipt.canonical_tool_name)
                        self._written_entity_ids.update(_extract_written_entity_ids(receipt))
                        if receipt.commit_seq == self._current_seq + 1:
                            self._current_seq = receipt.commit_seq

                    self._maybe_record_shown_receipt(conn, anchor, receipt)

                    if (
                        self._refresh_observation_on_write
                        and receipt.commit_seq is not None
                        and receipt.status in ("committed", "scheduled")
                    ):
                        with conn.transaction():
                            conn.execute("SET LOCAL TRANSACTION READ ONLY")
                            obs = observe(
                                conn,
                                company_id=anchor.company_id,
                                principal_id=anchor.principal_id,
                                snapshot_seq=self._current_seq,
                                as_of=anchor.as_of,
                                policy_version=anchor.policy_version,
                                branch=self._branch,
                            )
                    else:
                        obs = self._last_observation
        except _INFRA_EXCEPTIONS as exc:
            infra = InfraErrorInfo(
                error_type=type(exc).__name__,
                message=str(exc),
                retryable=isinstance(exc, (psycopg.OperationalError, OSError, TimeoutError)),
            )
            env_err_turn = self.record_infra_error(infra, tool_name=proposal.tool_name)
            return StepOutcome(
                step_index=step_idx,
                receipt=None,
                observation=None,
                done=True,
                infra_error=infra,
                emitted_turns=(agent_turn, env_err_turn),
            )

        self._last_observation = obs
        if obs is not None:
            self._observed_inline_entity_ids.update(_extract_full_inline_entity_ids(obs))
        formatted_text = (
            self._response_formatter(receipt)
            if self._response_formatter is not None
            else _format_tool_receipt_text(receipt)
        )
        reached_max = self._step_count >= self._max_steps
        remaining = max(0, self._max_steps - self._step_count)
        if (
            self._wrap_up_hint_threshold is not None
            and not reached_max
            and 0 < remaining <= self._wrap_up_hint_threshold
        ):
            formatted_text = (
                f"{formatted_text}\n"
                f"[STEP BUDGET NOTICE] {remaining} step(s) remaining "
                f"(step {step_idx}/{self._max_steps}). Finish any final check now and "
                "provide your concise, grounded final response."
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
        if reached_max:
            self._done = True
        return StepOutcome(
            step_index=step_idx,
            receipt=receipt,
            observation=obs,
            done=reached_max,
            infra_error=None,
            emitted_turns=(agent_turn, env_turn),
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
            return _env_error_verification("infra_health", f"Episode aborted by infra_error: {msg}")
        try:
            with self._conn_factory() as conn:
                return self._verifier.verify(conn, contract, state, branch=self._branch)
        except (psycopg.Error, OSError, TimeoutError) as exc:
            return _env_error_verification(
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
        )

    async def release(self) -> None:
        self._active = False
        self._done = False
        self._last_observation = None
        self._read_coverage = {}
        self._turns = []
        self._committed_command_ids = []
        self._committed_write_tools = []
        self._written_entity_ids = set()
        self._canonical_tool_calls = []
        self._observed_inline_entity_ids = set()
