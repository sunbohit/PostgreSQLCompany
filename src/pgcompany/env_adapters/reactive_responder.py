"""Reactive colleague & user responders for ``step_mode='reactive_sim'`` (TC-31).

Physically resides in ``pgcompany[env]`` (strictly obeying ``R6-PACKAGE-DECOUPLING``):
- Zero ``evaluation/`` imports, zero ``fastapi``/``uvicorn``/``httpx`` imports.
- Consumes ONLY ``pgcompany.contracts.*`` (including ``contracts.llm.LLMProvider``),
  ``pgcompany.kernel.tool_compile.load_session_bootstrap_cur``, and pure core
  ``pgcompany.simulation.observe.observe()``.

Engines provided:
1. ``ScriptedReactiveResponder`` (**default for RLVR training & main benchmarks**):
   $0, zero-variance deterministic responder supporting underspecified clarification rounds,
   ACL-bounded colleague messaging (verified against live ``observe()``), and controlled
   concurrent branch writes (``v1 -> v2`` provoking real ``VERSION_CONFLICT``).
2. ``LLMReactiveResponder`` (optional realistic spot-check engine):
   Externalized ``prompts/agents/reactive_colleague.md``, hard-locked to the colleague's
   ``observe()`` knowledge boundary, strictly obeying ``Zero-DB-During-LLM``.
3. ``ReplayReactiveResponder`` (Prefix-Replay deterministic playback):
   Replays recorded ``RecordedReactiveEvent`` payloads for steps ``1..prefix_end_step``
   without re-invoking any live/LLM responder, then hands off to ``live_fallback``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg

from pgcompany.contracts.llm import LLMMessage, LLMProvider, LLMRequest
from pgcompany.contracts.observation import ObservedRecord
from pgcompany.contracts.reactive import (
    ReactiveBranchToolWrite,
    ReactiveResponder,
    ReactiveResponse,
    ReactiveStepContext,
    RecordedReactiveEvent,
)
from pgcompany.contracts.retrieval import RetrievalQuery
from pgcompany.contracts.tools import ActorIdentity
from pgcompany.contracts.trajectory import ProposalKind, WaitReason
from pgcompany.env_adapters.reward_shaping import extract_entity_ids_from_text
from pgcompany.kernel.tool_compile import load_session_bootstrap_cur
from pgcompany.prompts import render_prompt
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.simulation.observe import observe

ConnFactory = Callable[[], AbstractContextManager[psycopg.Connection[Any]]]

DEFAULT_UNAUTHORIZED_COLLEAGUE_REPLY = (
    "I do not have access to that restricted record and cannot confirm or share those details."
)


def _extract_agent_message_text(ctx: ReactiveStepContext) -> str:
    """Extract the incoming question or message body from the Agent's latest step."""
    parts: list[str] = []
    if ctx.proposal.content_text.strip():
        parts.append(ctx.proposal.content_text.strip())
    args = ctx.proposal.arguments
    for key in ("subject", "title", "body", "note", "message", "text"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    return "\n".join(parts)


def _extract_target_recipients(ctx: ReactiveStepContext) -> set[str]:
    """Extract resolved or raw recipient IDs from a ``send_message`` step."""
    targets: set[str] = set()
    if ctx.receipt is not None:
        raw_res = ctx.receipt.result.get("recipients")
        if isinstance(raw_res, Sequence) and not isinstance(raw_res, (str, bytes)):
            for item in raw_res:
                if isinstance(item, str) and item.strip():
                    targets.add(item.strip())
    raw_args = ctx.proposal.arguments.get("recipients")
    if isinstance(raw_args, Sequence) and not isinstance(raw_args, (str, bytes)):
        for item in raw_args:
            if isinstance(item, str) and item.strip():
                targets.add(item.strip())
    return targets


def _check_colleague_entity_visibility(
    conn_factory: ConnFactory,
    *,
    ctx: ReactiveStepContext,
    colleague_actor_id: str,
    entity_id: str,
) -> bool:
    """Verify via short READ ONLY ``observe()`` whether colleague lawfully sees ``entity_id``."""
    with conn_factory() as conn, conn.transaction():
        conn.execute("SET LOCAL TRANSACTION READ ONLY")
        obs = observe(
            conn,
            company_id=ctx.company_id,
            principal_id=colleague_actor_id,
            snapshot_seq=ctx.current_seq,
            as_of=ctx.as_of,
            branch=ctx.branch,
        )
    return any(rec.entity_id == entity_id for rec in obs.records)


@dataclass(frozen=True)
class ScriptedReactiveRule:
    """Deterministic match-and-react rule for ``ScriptedReactiveResponder`` ($0, zero variance)."""

    rule_id: str
    reply_text: str | None = None
    branch_writes: tuple[ReactiveBranchToolWrite, ...] = ()
    responder_actor_id: str | None = None
    trigger_step: int | None = None
    trigger_proposal_kind: ProposalKind | None = None
    trigger_wait_reason: WaitReason | None = None
    trigger_tool_name: str | None = None
    target_recipient_id: str | None = None
    keyword_any: tuple[str, ...] = ()
    require_entity_visible: str | None = None
    unauthorized_reply_text: str = DEFAULT_UNAUTHORIZED_COLLEAGUE_REPLY
    require_committed: bool = True
    once: bool = True

    def __post_init__(self) -> None:
        if not self.rule_id.strip():
            raise ValueError("ScriptedReactiveRule.rule_id must be non-empty")
        if self.reply_text is None and not self.branch_writes:
            raise ValueError(
                f"ScriptedReactiveRule {self.rule_id!r} must set reply_text or branch_writes"
            )
        if self.require_entity_visible is not None and not self.responder_actor_id:
            raise ValueError(
                f"ScriptedReactiveRule {self.rule_id!r} with require_entity_visible requires "
                "responder_actor_id"
            )


class ScriptedReactiveResponder:
    """$0 deterministic reactive colleague/user engine (recommended default for RLVR & evals)."""

    def __init__(
        self,
        rules: Sequence[ScriptedReactiveRule],
        *,
        conn_factory: ConnFactory | None = None,
    ) -> None:
        self._rules: tuple[ScriptedReactiveRule, ...] = tuple(rules)
        self._conn_factory = conn_factory
        self._fired_rule_ids: set[str] = set()

    def reset(self) -> None:
        """Reset per-episode ``once=True`` firing state cleanly between episodes."""
        self._fired_rule_ids.clear()

    def _matches(self, rule: ScriptedReactiveRule, ctx: ReactiveStepContext) -> bool:
        if rule.once and rule.rule_id in self._fired_rule_ids:
            return False
        if rule.trigger_step is not None and ctx.step_index != rule.trigger_step:
            return False
        if (
            rule.trigger_proposal_kind is not None
            and ctx.proposal.proposal_kind != rule.trigger_proposal_kind
        ):
            return False
        if (
            rule.trigger_wait_reason is not None
            and ctx.proposal.wait_reason != rule.trigger_wait_reason
        ):
            return False
        if rule.trigger_tool_name is not None:
            actual_tool = (
                ctx.receipt.canonical_tool_name
                if ctx.receipt is not None
                else ctx.proposal.tool_name
            )
            if actual_tool != rule.trigger_tool_name:
                return False
        if (
            rule.require_committed
            and ctx.proposal.proposal_kind == "tool_call"
            and (ctx.receipt is None or ctx.receipt.status not in ("committed", "scheduled"))
        ):
            return False
        if rule.target_recipient_id is not None:
            recips = _extract_target_recipients(ctx)
            if rule.target_recipient_id not in recips:
                return False
        if rule.keyword_any:
            haystack = _extract_agent_message_text(ctx).lower()
            if not any(kw.lower() in haystack for kw in rule.keyword_any if kw):
                return False
        return True

    async def respond(self, ctx: ReactiveStepContext) -> ReactiveResponse | None:
        for rule in self._rules:
            if not self._matches(rule, ctx):
                continue
            if rule.once:
                self._fired_rule_ids.add(rule.rule_id)

            # Enforce live colleague observe() ACL boundary when require_entity_visible is set!
            if rule.require_entity_visible is not None and rule.responder_actor_id is not None:
                if self._conn_factory is None:
                    return ReactiveResponse(
                        reply_text=rule.unauthorized_reply_text,
                        responder_actor_id=rule.responder_actor_id,
                        branch_writes=(),
                        metadata={
                            "rule_id": rule.rule_id,
                            "acl_authorized": False,
                            "reason": "no_conn_factory_for_acl_check",
                        },
                    )
                allowed = await asyncio.to_thread(
                    _check_colleague_entity_visibility,
                    self._conn_factory,
                    ctx=ctx,
                    colleague_actor_id=rule.responder_actor_id,
                    entity_id=rule.require_entity_visible,
                )
                if not allowed:
                    return ReactiveResponse(
                        reply_text=rule.unauthorized_reply_text,
                        responder_actor_id=rule.responder_actor_id,
                        branch_writes=(),
                        metadata={
                            "rule_id": rule.rule_id,
                            "acl_authorized": False,
                            "checked_entity_id": rule.require_entity_visible,
                        },
                    )

            return ReactiveResponse(
                reply_text=rule.reply_text,
                responder_actor_id=rule.responder_actor_id,
                branch_writes=rule.branch_writes,
                metadata={"rule_id": rule.rule_id, "acl_authorized": True},
            )
        return None


class LLMReactiveResponder:
    """Optional LLM-backed colleague responder hard-locked to ``observe()`` & Zero-DB-During-LLM."""

    def __init__(
        self,
        *,
        conn_factory: ConnFactory,
        provider: LLMProvider,
        colleague_actor_id: str,
        profile_id: str | None = None,
        role: str | None = "actor_default",
        trigger_tool_name: str = "send_message",
        max_visible_records: int = 30,
        max_search_hits: int = 10,
        retriever: PgHybridRetriever | None = None,
        prompt_override_dir: Path | None = None,
    ) -> None:
        if not colleague_actor_id.strip():
            raise ValueError("LLMReactiveResponder.colleague_actor_id must be non-empty")
        if profile_id is None and role is None:
            raise ValueError("LLMReactiveResponder requires profile_id or role")
        self._conn_factory = conn_factory
        self._provider = provider
        self._colleague_actor_id = colleague_actor_id.strip()
        self._profile_id = profile_id
        self._role = role
        self._trigger_tool_name = trigger_tool_name
        self._max_visible_records = max_visible_records
        self._max_search_hits = max_search_hits
        self._retriever = retriever or PgHybridRetriever(allow_cache_write=False)
        self._prompt_override_dir = prompt_override_dir

    async def respond(self, ctx: ReactiveStepContext) -> ReactiveResponse | None:
        is_wait_clarify = (
            ctx.proposal.proposal_kind == "wait"
            and ctx.proposal.wait_reason == "need_clarification"
        )
        actual_tool = (
            ctx.receipt.canonical_tool_name if ctx.receipt is not None else ctx.proposal.tool_name
        )
        is_colleague_msg = (
            ctx.proposal.proposal_kind == "tool_call"
            and actual_tool == self._trigger_tool_name
            and ctx.receipt is not None
            and ctx.receipt.status in ("committed", "scheduled")
            and self._colleague_actor_id in _extract_target_recipients(ctx)
        )
        if not (is_wait_clarify or is_colleague_msg):
            return None

        agent_msg = _extract_agent_message_text(ctx) or "(Clarification requested.)"
        mentioned_eids = {eid.lower() for eid in extract_entity_ids_from_text(agent_msg)}
        incoming_msg_eid: str | None = None
        if is_colleague_msg and ctx.receipt is not None:
            raw_eid = ctx.receipt.result.get("entity_id")
            if isinstance(raw_eid, str) and raw_eid.strip():
                incoming_msg_eid = raw_eid.strip()

        # Phase 1: Short READ ONLY PG transaction offloaded via to_thread -> closed before LLM!
        # Combines ACL-filtered BM25 search + explicit mentioned-ID match + recency tail so
        # colleagues reliably locate target business records in 57–200+ entity high-entropy orgs.
        def _load_colleague_context() -> tuple[ActorIdentity, list[ObservedRecord]]:
            with self._conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION READ ONLY")
                _pack_id, ident = load_session_bootstrap_cur(
                    cur,
                    company_id=ctx.company_id,
                    principal_id=self._colleague_actor_id,
                    branch=ctx.branch,
                    snapshot_seq=ctx.current_seq,
                )
                col_obs = observe(
                    conn,
                    company_id=ctx.company_id,
                    principal_id=self._colleague_actor_id,
                    snapshot_seq=ctx.current_seq,
                    as_of=ctx.as_of,
                    branch=ctx.branch,
                    limit=max(200, self._max_visible_records),
                )
                search_hit_ids: list[str] = []
                if agent_msg.strip() and self._max_search_hits > 0:
                    s_res = self._retriever.search(
                        conn,
                        RetrievalQuery(
                            company_id=ctx.company_id,
                            principal_id=self._colleague_actor_id,
                            query_text=agent_msg[:400],
                            snapshot_seq=ctx.current_seq,
                            as_of=ctx.as_of,
                            limit=self._max_search_hits,
                            enable_vector=False,
                            branch=ctx.branch,
                        ),
                    )
                    search_hit_ids = [h.entity_id for h in s_res.hits]

            # SEC-3: Exclude the just-sent untrusted incoming message entity from system_prefix
            # records (it is delivered strictly in the untrusted `user` message below).
            filtered_obs = [rec for rec in col_obs.records if rec.entity_id != incoming_msg_eid]
            by_eid = {rec.entity_id: rec for rec in filtered_obs}
            prioritized: list[ObservedRecord] = []
            seen_ids: set[str] = set()
            # 1) Lawfully authorized records explicitly mentioned in incoming message
            for rec in filtered_obs:
                if rec.entity_id.lower() in mentioned_eids and rec.entity_id not in seen_ids:
                    prioritized.append(rec)
                    seen_ids.add(rec.entity_id)
            # 2) Top BM25 search hits (strictly ACL-filtered to colleague)
            for hit_eid in search_hit_ids:
                hit_rec = by_eid.get(hit_eid)
                if hit_rec is not None and hit_eid not in seen_ids:
                    prioritized.append(hit_rec)
                    seen_ids.add(hit_eid)
            # 3) Fill remaining context window with most-recent authorized records first
            for rec in reversed(filtered_obs):
                if len(prioritized) >= self._max_visible_records:
                    break
                if rec.entity_id not in seen_ids:
                    prioritized.append(rec)
                    seen_ids.add(rec.entity_id)
            return ident, prioritized[: self._max_visible_records]

        identity, selected_records = await asyncio.to_thread(_load_colleague_context)

        # Phase 2: ZERO DB connections open while rendering prompt & awaiting LLMProvider!
        # SEC-3: Untrusted agent_msg is NEVER interpolated into system_prefix (only user role!).
        visible_lines = [
            f"- [{rec.entity_id}@v{rec.version}] {rec.title}: "
            f"{' '.join(rec.body_text.split())[:300]}"
            for rec in selected_records
        ]
        visible_context = (
            "\n".join(visible_lines) if visible_lines else "- (No authorized records visible.)"
        )
        rendered = render_prompt(
            "agents/reactive_colleague",
            {
                "colleague_name": identity.display_name,
                "colleague_title": identity.role_title or identity.actor_kind,
                "colleague_actor_id": self._colleague_actor_id,
                "visible_records_context": visible_context,
            },
            override_dir=self._prompt_override_dir,
        )
        req = LLMRequest(
            system_prefix=rendered.text,
            messages=(LLMMessage(role="user", content=agent_msg),),
            profile_id=self._profile_id,
            role=self._role if self._profile_id is None else None,
            company_id=ctx.company_id,
            caller_family="reactive_colleague",
            max_output_tokens=256,
            temperature=0.2,
        )
        resp = await self._provider.complete(req)
        reply = resp.text.strip() or DEFAULT_UNAUTHORIZED_COLLEAGUE_REPLY
        return ReactiveResponse(
            reply_text=reply,
            responder_actor_id=self._colleague_actor_id,
            branch_writes=(),
            metadata={
                "engine": "llm_reactive",
                "prompt_sha256": rendered.prompt_sha256,
                "visible_record_count": len(selected_records),
            },
        )


class ReplayReactiveResponder:
    """Prefix-Replay responder: replays recorded reactive events for steps ``<= prefix_end_step``.

    Guarantees 100% deterministic byte-identical prefix playback without re-invoking live or LLM
    responders on steps ``1..prefix_end_step``, then activates ``live_fallback`` from step
    ``prefix_end_step + 1`` onward.
    """

    def __init__(
        self,
        recorded_events: Sequence[RecordedReactiveEvent | dict[str, Any]],
        *,
        prefix_end_step: int,
        live_fallback: ReactiveResponder | None = None,
    ) -> None:
        if type(prefix_end_step) is not int or prefix_end_step < 0:
            raise ValueError("prefix_end_step must be an integer >= 0")
        parsed: dict[int, RecordedReactiveEvent] = {}
        for item in recorded_events:
            ev = (
                item
                if isinstance(item, RecordedReactiveEvent)
                else RecordedReactiveEvent.from_dict(item)
            )
            parsed[ev.step_index] = ev
        self._by_step = parsed
        self._prefix_end_step = prefix_end_step
        self._live_fallback = live_fallback
        self.replayed_steps: list[int] = []
        self.live_steps: list[int] = []

    def reset(self) -> None:
        self.replayed_steps.clear()
        self.live_steps.clear()
        reset_fn = getattr(self._live_fallback, "reset", None)
        if callable(reset_fn):
            reset_fn()

    async def respond(self, ctx: ReactiveStepContext) -> ReactiveResponse | None:
        if ctx.step_index <= self._prefix_end_step:
            ev = self._by_step.get(ctx.step_index)
            if ev is None:
                return None
            self.replayed_steps.append(ctx.step_index)
            return ReactiveResponse(
                reply_text=ev.reply_text,
                responder_actor_id=ev.responder_actor_id,
                branch_writes=ev.branch_writes,
                metadata=dict(ev.metadata),
                recorded_from_replay=True,
            )
        if self._live_fallback is None:
            return None
        self.live_steps.append(ctx.step_index)
        return await self._live_fallback.respond(ctx)


def build_clarification_responder(
    *,
    clarification_reply: str,
    responder_actor_id: str | None = None,
    keyword_any: tuple[str, ...] = (),
) -> ScriptedReactiveResponder:
    """Build a deterministic $0 responder answering ``need_clarification`` or ``send_message``."""
    return ScriptedReactiveResponder(
        rules=(
            ScriptedReactiveRule(
                rule_id="clarify_wait",
                trigger_proposal_kind="wait",
                trigger_wait_reason="need_clarification",
                keyword_any=keyword_any,
                reply_text=clarification_reply,
                responder_actor_id=responder_actor_id,
                once=True,
            ),
            ScriptedReactiveRule(
                rule_id="clarify_msg",
                trigger_proposal_kind="tool_call",
                trigger_tool_name="send_message",
                target_recipient_id=responder_actor_id,
                keyword_any=keyword_any,
                reply_text=clarification_reply,
                responder_actor_id=responder_actor_id,
                once=True,
            ),
        )
    )


def build_concurrent_conflict_responder(
    *,
    colleague_actor_id: str,
    tool_name: str,
    arguments: dict[str, Any],
    trigger_step: int = 1,
    notice_text: str | None = None,
) -> ScriptedReactiveResponder:
    """Build a deterministic $0 responder that advances a shared entity ``v1 -> v2`` in-branch."""
    return ScriptedReactiveResponder(
        rules=(
            ScriptedReactiveRule(
                rule_id="concurrent_branch_advance",
                trigger_step=trigger_step,
                trigger_proposal_kind="tool_call",
                responder_actor_id=colleague_actor_id,
                reply_text=notice_text,
                branch_writes=(
                    ReactiveBranchToolWrite(
                        actor_id=colleague_actor_id,
                        tool_name=tool_name,
                        arguments=dict(arguments),
                    ),
                ),
                once=True,
            ),
        )
    )


def build_colleague_acl_responder(
    *,
    conn_factory: ConnFactory,
    colleague_actor_id: str,
    require_entity_visible: str,
    authorized_reply: str,
    unauthorized_reply: str = DEFAULT_UNAUTHORIZED_COLLEAGUE_REPLY,
) -> ScriptedReactiveResponder:
    """Build an ACL-enforced colleague responder checked live via ``observe()``."""
    return ScriptedReactiveResponder(
        rules=(
            ScriptedReactiveRule(
                rule_id=f"colleague_acl:{colleague_actor_id}",
                trigger_proposal_kind="tool_call",
                trigger_tool_name="send_message",
                target_recipient_id=colleague_actor_id,
                responder_actor_id=colleague_actor_id,
                require_entity_visible=require_entity_visible,
                reply_text=authorized_reply,
                unauthorized_reply_text=unauthorized_reply,
                once=False,
            ),
        ),
        conn_factory=conn_factory,
    )


__all__ = [
    "DEFAULT_UNAUTHORIZED_COLLEAGUE_REPLY",
    "LLMReactiveResponder",
    "ReplayReactiveResponder",
    "ScriptedReactiveResponder",
    "ScriptedReactiveRule",
    "build_clarification_responder",
    "build_colleague_acl_responder",
    "build_concurrent_conflict_responder",
]
