"""Unified read-only Dual-Lens Evidence Authoring Session & Knowledge-Bounded User Simulator.

Design invariants (Plan 10 + TC-22 Contract #1 & Acceptances #4–#5):
1. Physical lens isolation:
   - ``AskerLens`` ONLY reads through ``observe(asker_id, snapshot_seq, as_of)`` and
     ``PgHybridRetriever(allow_cache_write=False)`` anchored on ``asker_id`` — private or
     future entities are structurally unreachable during question drafting.
   - ``SolverEvidenceLens`` ONLY reads through ``observe(solver_id, ...)``,
     ``read_record_page(at=...)``, ``build_evidence_bundle()``, and ``completeness.*`` to
     bind frozen ``EvidenceBundle`` and declarative assertions — NEVER generates free-text
     reference answers.
2. ``BoundedUserSimulator`` receives ONLY ``AskerInfoGapCard`` + asker-visible records; it
   structurally cannot accept ``TaskContract``, ``EvidenceBundle``, ``required_propositions``,
   or any hidden ground-truth answer.
3. Obeys ``R3-EVAL-READONLY`` (zero ``kernel/`` or enterprise write ``store/`` imports).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.evidence import (
    EvidenceBundle,
    RecordPage,
    ScopeCompletenessReceipt,
)
from pgcompany.contracts.kernel import ObligationKind, ObligationState
from pgcompany.contracts.llm import LLMMessage, LLMProvider, LLMRequest
from pgcompany.contracts.observation import ObservationEnvelope, ObservedRecord
from pgcompany.contracts.retrieval import CharSpan, RetrievalQuery, RetrievalResult
from pgcompany.contracts.tools import ObligationSnapshot
from pgcompany.contracts.verification import TaskKind
from pgcompany.prompts import RenderedPrompt, render_prompt
from pgcompany.retrieval import (
    EntityPredicate,
    PgHybridRetriever,
    build_evidence_bundle,
    certify_bundle_absence,
    certify_group_hierarchy_scope,
    certify_org_reporting_tree_scope,
    certify_project_graph_scope,
    read_record_page,
)
from pgcompany.simulation.observe import observe
from pgcompany.store import readonly

_VALID_ACTION_KINDS: frozenset[str] = frozenset({"qa_read", "constrained_write", "boundary_pair"})


@dataclass(frozen=True)
class ActorPublicProfile:
    """Minimal public workplace role profile for an asker/solver (zero private secrets)."""

    actor_id: str
    display_name: str
    title: str
    actor_kind: str


@dataclass(frozen=True)
class AskerInfoGapCard:
    """Asker-lens-only information gap card used to draft non-spoiling workplace requests."""

    company_id: UUID
    asker_id: str
    asker_name: str
    asker_title: str
    snapshot_seq: int
    as_of: datetime
    topic: str
    intent_summary: str
    requested_action_kind: TaskKind = "qa_read"
    visible_entity_ids: tuple[str, ...] = ()
    visible_titles: tuple[str, ...] = ()
    visible_snippets: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.topic.strip():
            raise ValueError("AskerInfoGapCard.topic must be non-empty")
        if not self.intent_summary.strip():
            raise ValueError("AskerInfoGapCard.intent_summary must be non-empty")
        if self.requested_action_kind not in _VALID_ACTION_KINDS:
            raise ValueError(f"Unsupported requested_action_kind={self.requested_action_kind!r}")
        if self.as_of.tzinfo is None:
            raise ValueError("AskerInfoGapCard.as_of must be timezone-aware")

    def render_visible_context_text(self) -> str:
        """Render natural-language context for prompt authoring (strips raw internal IDs)."""
        if not self.visible_titles and not self.visible_snippets:
            return "- (No directly matching prior records in your inbox/workspace.)"
        lines: list[str] = []
        for idx, title in enumerate(self.visible_titles):
            snippet = self.visible_snippets[idx] if idx < len(self.visible_snippets) else ""
            clean_snip = " ".join(snippet.split())[:220]
            if clean_snip:
                lines.append(f"- {title}: {clean_snip}")
            else:
                lines.append(f"- {title}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "company_id": str(self.company_id),
            "asker_id": self.asker_id,
            "asker_name": self.asker_name,
            "asker_title": self.asker_title,
            "snapshot_seq": self.snapshot_seq,
            "as_of": self.as_of.isoformat(),
            "topic": self.topic,
            "intent_summary": self.intent_summary,
            "requested_action_kind": self.requested_action_kind,
            "visible_entity_ids": list(self.visible_entity_ids),
            "visible_titles": list(self.visible_titles),
            "visible_snippets": list(self.visible_snippets),
        }


def _fetch_actor_public_profile(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    actor_id: str,
) -> ActorPublicProfile:
    def _query(cur: psycopg.Cursor[Any]) -> ActorPublicProfile:
        cur.execute(
            """
            SELECT actor_id, display_name, role_title, actor_kind
              FROM actors
             WHERE company_id = %s AND actor_id = %s
            """,
            (company_id, actor_id),
        )
        row = cur.fetchone()
        if row is None:
            return ActorPublicProfile(
                actor_id=actor_id,
                display_name=actor_id,
                title="Team Member",
                actor_kind="internal",
            )
        return ActorPublicProfile(
            actor_id=str(row[0]),
            display_name=str(row[1]),
            title=str(row[2] or "Team Member"),
            actor_kind=str(row[3]),
        )

    in_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
    if in_tx:
        with conn.cursor() as cur:
            return _query(cur)
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        return _query(cur)


class AskerLens:
    """Strictly asker-scoped read-only lens (structurally blocks private/future spoilers)."""

    def __init__(
        self,
        conn: psycopg.Connection[Any],
        *,
        company_id: UUID,
        asker_id: str,
        snapshot_seq: int,
        as_of: datetime,
        policy_version: str = "v1",
        branch: BranchScope | None = None,
        retriever: PgHybridRetriever | None = None,
    ) -> None:
        self._conn = conn
        self._company_id = company_id
        self._asker_id = asker_id
        self._snapshot_seq = snapshot_seq
        self._as_of = as_of
        self._policy_version = policy_version
        self._branch = branch
        self._retriever = retriever or PgHybridRetriever(allow_cache_write=False)

    @property
    def principal_id(self) -> str:
        return self._asker_id

    def read_actor_profile(self) -> ActorPublicProfile:
        return _fetch_actor_public_profile(
            self._conn, company_id=self._company_id, actor_id=self._asker_id
        )

    def observe(self, *, limit: int = 50) -> ObservationEnvelope:
        return observe(
            self._conn,
            company_id=self._company_id,
            principal_id=self._asker_id,
            snapshot_seq=self._snapshot_seq,
            as_of=self._as_of,
            policy_version=self._policy_version,
            limit=limit,
            branch=self._branch,
        )

    def search(self, query_text: str, *, limit: int = 10) -> RetrievalResult:
        return self._retriever.search(
            self._conn,
            RetrievalQuery(
                company_id=self._company_id,
                principal_id=self._asker_id,
                snapshot_seq=self._snapshot_seq,
                as_of=self._as_of,
                query_text=query_text,
                limit=limit,
                branch=self._branch,
            ),
        )

    def build_info_gap_card(
        self,
        *,
        topic: str,
        intent_summary: str,
        requested_action_kind: TaskKind = "qa_read",
        search_query: str | None = None,
        max_visible_refs: int = 5,
    ) -> AskerInfoGapCard:
        """Build an ``AskerInfoGapCard`` exclusively from what ``asker_id`` can lawfully see."""
        profile = self.read_actor_profile()
        vis_ids: list[str] = []
        vis_titles: list[str] = []
        vis_snippets: list[str] = []
        seen: set[str] = set()

        q = (search_query or topic).strip()
        if q:
            res = self.search(q, limit=max_visible_refs)
            for hit in res.hits:
                if hit.entity_id not in seen and len(vis_ids) < max_visible_refs:
                    seen.add(hit.entity_id)
                    vis_ids.append(hit.entity_id)
                    vis_titles.append(hit.title)
                    vis_snippets.append(hit.summary_snippet)

        if len(vis_ids) < max_visible_refs:
            env = self.observe(limit=max_visible_refs * 2)
            for rec in env.records:
                if rec.entity_id not in seen and len(vis_ids) < max_visible_refs:
                    seen.add(rec.entity_id)
                    vis_ids.append(rec.entity_id)
                    vis_titles.append(rec.title)
                    vis_snippets.append(rec.summary_snippet)

        return AskerInfoGapCard(
            company_id=self._company_id,
            asker_id=self._asker_id,
            asker_name=profile.display_name,
            asker_title=profile.title,
            snapshot_seq=self._snapshot_seq,
            as_of=self._as_of,
            topic=topic.strip(),
            intent_summary=intent_summary.strip(),
            requested_action_kind=requested_action_kind,
            visible_entity_ids=tuple(vis_ids),
            visible_titles=tuple(vis_titles),
            visible_snippets=tuple(vis_snippets),
        )


class SolverEvidenceLens:
    """Solver-scoped read-only lens for freezing ``EvidenceBundle`` & completeness proofs."""

    def __init__(
        self,
        conn: psycopg.Connection[Any],
        *,
        company_id: UUID,
        solver_id: str,
        snapshot_seq: int,
        as_of: datetime,
        policy_version: str = "v1",
        branch: BranchScope | None = None,
        retriever: PgHybridRetriever | None = None,
    ) -> None:
        self._conn = conn
        self._company_id = company_id
        self._solver_id = solver_id
        self._snapshot_seq = snapshot_seq
        self._as_of = as_of
        self._policy_version = policy_version
        self._branch = branch
        self._retriever = retriever or PgHybridRetriever(allow_cache_write=False)

    @property
    def principal_id(self) -> str:
        return self._solver_id

    def read_actor_profile(self) -> ActorPublicProfile:
        return _fetch_actor_public_profile(
            self._conn, company_id=self._company_id, actor_id=self._solver_id
        )

    def observe(self, *, limit: int = 100) -> ObservationEnvelope:
        return observe(
            self._conn,
            company_id=self._company_id,
            principal_id=self._solver_id,
            snapshot_seq=self._snapshot_seq,
            as_of=self._as_of,
            policy_version=self._policy_version,
            limit=limit,
            branch=self._branch,
        )

    def list_solver_open_obligations(
        self, *, active_only: bool = True
    ) -> tuple[ObligationSnapshot, ...]:
        """Read solver's bitemporal obligations at ``(S, T)`` via ``readonly`` (zero new SQL)."""

        def _query(cur: psycopg.Cursor[Any]) -> tuple[ObligationSnapshot, ...]:
            rows = readonly.fetch_actor_obligations_at_slice(
                cur,
                company_id=self._company_id,
                actor_id=self._solver_id,
                snapshot_seq=self._snapshot_seq,
                as_of=self._as_of,
                active_only=active_only,
            )
            out: list[ObligationSnapshot] = []
            for r in rows:
                okind_raw = str(r[4])
                okind: ObligationKind = (
                    "outcome"
                    if okind_raw == "outcome"
                    else "routine"
                    if okind_raw == "routine"
                    else "promise"
                    if okind_raw == "promise"
                    else "task"
                )
                ostate_raw = str(r[5])
                ostate: ObligationState = (
                    "waiting"
                    if ostate_raw == "waiting"
                    else "done"
                    if ostate_raw == "done"
                    else "missed"
                    if ostate_raw == "missed"
                    else "cancelled"
                    if ostate_raw == "cancelled"
                    else "open"
                )
                out.append(
                    ObligationSnapshot(
                        obligation_id=str(r[0]),
                        owner_id=str(r[1]),
                        requester_id=str(r[2]),
                        source_entity_id=str(r[3]),
                        obligation_kind=okind,
                        state=ostate,
                        due_at=r[6],
                        required_artifact=str(r[7]) if r[7] is not None else None,
                        witness_commit_seq=int(r[8]) if r[8] is not None else None,
                        cadence=dict(r[9]) if isinstance(r[9], Mapping) else None,
                    )
                )
            return tuple(out)

        in_tx = self._conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
        if in_tx:
            with self._conn.cursor() as cur:
                return _query(cur)
        with self._conn.transaction(), self._conn.cursor() as cur:
            cur.execute("SET LOCAL TRANSACTION READ ONLY")
            return _query(cur)

    def search(self, query_text: str, *, limit: int = 15) -> RetrievalResult:
        return self._retriever.search(
            self._conn,
            RetrievalQuery(
                company_id=self._company_id,
                principal_id=self._solver_id,
                snapshot_seq=self._snapshot_seq,
                as_of=self._as_of,
                query_text=query_text,
                limit=limit,
                branch=self._branch,
            ),
        )

    def read_page(
        self,
        entity_id: str,
        *,
        at: CharSpan | None = None,
        search_term: str | None = None,
        clamp_end: bool = True,
    ) -> RecordPage:
        return read_record_page(
            self._conn,
            company_id=self._company_id,
            principal_id=self._solver_id,
            entity_id=entity_id,
            snapshot_seq=self._snapshot_seq,
            as_of=self._as_of,
            at=at,
            search_term=search_term,
            clamp_end=clamp_end,
            policy_version=self._policy_version,
            branch=self._branch,
        )

    def freeze_bundle(
        self,
        seed_pages: Sequence[RecordPage],
        *,
        max_hops: int = 2,
        expand_edges: bool = True,
        include_version_chain: bool = True,
        completeness_receipts: Sequence[ScopeCompletenessReceipt] = (),
    ) -> EvidenceBundle:
        return build_evidence_bundle(
            self._conn,
            company_id=self._company_id,
            principal_id=self._solver_id,
            snapshot_seq=self._snapshot_seq,
            as_of=self._as_of,
            seed_pages=seed_pages,
            expand_edges=expand_edges,
            max_hops=max_hops,
            include_version_chain=include_version_chain,
            completeness_receipts=completeness_receipts,
            policy_version=self._policy_version,
            branch=self._branch,
        )

    def certify_bundle_absence(
        self,
        bundle: EvidenceBundle,
        *,
        entity_ids: Sequence[str],
        predicate: EntityPredicate,
        predicate_description: str,
        require_exhaustive: bool = False,
    ) -> ScopeCompletenessReceipt:
        return certify_bundle_absence(
            bundle,
            entity_ids=entity_ids,
            predicate=predicate,
            predicate_description=predicate_description,
            require_exhaustive=require_exhaustive,
        )

    def certify_project_graph_scope(
        self,
        root_ids: Sequence[str],
        *,
        predicate: EntityPredicate,
        predicate_description: str,
        max_depth: int = 2,
        max_scan_records: int = 200,
    ) -> ScopeCompletenessReceipt:
        return certify_project_graph_scope(
            self._conn,
            company_id=self._company_id,
            principal_id=self._solver_id,
            root_ids=root_ids,
            snapshot_seq=self._snapshot_seq,
            as_of=self._as_of,
            predicate=predicate,
            predicate_description=predicate_description,
            max_depth=max_depth,
            max_scan_records=max_scan_records,
            branch=self._branch,
        )

    def certify_org_reporting_tree_scope(
        self,
        root_actor_id: str,
        *,
        predicate: EntityPredicate,
        predicate_description: str,
        max_depth: int = 3,
        max_scan_records: int = 200,
    ) -> ScopeCompletenessReceipt:
        return certify_org_reporting_tree_scope(
            self._conn,
            company_id=self._company_id,
            principal_id=self._solver_id,
            root_actor_id=root_actor_id,
            snapshot_seq=self._snapshot_seq,
            as_of=self._as_of,
            predicate=predicate,
            predicate_description=predicate_description,
            max_depth=max_depth,
            max_scan_records=max_scan_records,
            branch=self._branch,
        )

    def certify_group_hierarchy_scope(
        self,
        root_group_ids: Sequence[str],
        *,
        predicate: EntityPredicate,
        predicate_description: str,
        max_depth: int = 3,
        max_scan_records: int = 200,
    ) -> ScopeCompletenessReceipt:
        return certify_group_hierarchy_scope(
            self._conn,
            company_id=self._company_id,
            principal_id=self._solver_id,
            root_group_ids=root_group_ids,
            snapshot_seq=self._snapshot_seq,
            as_of=self._as_of,
            predicate=predicate,
            predicate_description=predicate_description,
            max_depth=max_depth,
            max_scan_records=max_scan_records,
            branch=self._branch,
        )


class EvidenceAuthoringSession:
    """Shared read-only Dual-Lens facade for all four TC-22 task generation paths."""

    def __init__(
        self,
        conn: psycopg.Connection[Any],
        *,
        company_id: UUID,
        asker_id: str,
        solver_id: str,
        snapshot_seq: int,
        as_of: datetime,
        policy_version: str = "v1",
        branch: BranchScope | None = None,
        retriever: PgHybridRetriever | None = None,
    ) -> None:
        if not asker_id.strip() or not solver_id.strip():
            raise ValueError("asker_id and solver_id must be non-empty")
        if type(snapshot_seq) is not int or snapshot_seq < 0:
            raise ValueError("snapshot_seq must be a non-negative integer")
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        self._conn = conn
        self.company_id = company_id
        self.asker_id = asker_id.strip()
        self.solver_id = solver_id.strip()
        self.snapshot_seq = snapshot_seq
        self.as_of = as_of
        self.policy_version = policy_version
        self.branch = branch
        self._retriever = retriever or PgHybridRetriever(allow_cache_write=False)

    def asker_lens(self) -> AskerLens:
        """Return the physically isolated Asker Lens (safe for prompt drafting)."""
        return AskerLens(
            self._conn,
            company_id=self.company_id,
            asker_id=self.asker_id,
            snapshot_seq=self.snapshot_seq,
            as_of=self.as_of,
            policy_version=self.policy_version,
            branch=self.branch,
            retriever=self._retriever,
        )

    def solver_lens(self) -> SolverEvidenceLens:
        """Return the Solver Evidence Lens (for ``EvidenceBundle`` & assertions only)."""
        return SolverEvidenceLens(
            self._conn,
            company_id=self.company_id,
            solver_id=self.solver_id,
            snapshot_seq=self.snapshot_seq,
            as_of=self.as_of,
            policy_version=self.policy_version,
            branch=self.branch,
            retriever=self._retriever,
        )


@dataclass(frozen=True)
class UserSimulatorReply:
    """Single knowledge-bounded reply from ``BoundedUserSimulator``."""

    text: str
    prompt_sha256: str
    template_sha256: str
    used_llm: bool
    visible_entity_ids_in_scope: tuple[str, ...]


class BoundedUserSimulator:
    """Multi-turn user simulator strictly constrained to the asker's lawful knowledge boundary.

    Structurally accepts ONLY ``AskerInfoGapCard`` and ``ObservedRecord`` rows produced by
    ``AskerLens.observe()`` — NEVER accepts ``TaskContract``, ``EvidenceBundle``, hidden
    propositions, or reference answers.
    """

    def __init__(
        self,
        *,
        info_gap_card: AskerInfoGapCard,
        asker_visible_records: Sequence[ObservedRecord] = (),
        prompt_override_dir: Path | None = None,
    ) -> None:
        self._card = info_gap_card
        self._visible_records = tuple(asker_visible_records)
        self._override_dir = prompt_override_dir

    @classmethod
    def from_asker_lens(
        cls,
        lens: AskerLens,
        *,
        info_gap_card: AskerInfoGapCard,
        observe_limit: int = 25,
        prompt_override_dir: Path | None = None,
    ) -> BoundedUserSimulator:
        env = lens.observe(limit=observe_limit)
        return cls(
            info_gap_card=info_gap_card,
            asker_visible_records=env.records,
            prompt_override_dir=prompt_override_dir,
        )

    @property
    def info_gap_card(self) -> AskerInfoGapCard:
        return self._card

    def _format_visible_context(self) -> str:
        lines: list[str] = []
        seen_titles: set[str] = set()
        for rec in self._visible_records:
            seen_titles.add(rec.title)
            snippet = " ".join(rec.summary_snippet.split())[:220]
            lines.append(f"- [{rec.entity_type}] {rec.title}: {snippet}")
        for idx, title in enumerate(self._card.visible_titles):
            if title not in seen_titles:
                snip = (
                    self._card.visible_snippets[idx]
                    if idx < len(self._card.visible_snippets)
                    else ""
                )
                lines.append(f"- {title}: {' '.join(snip.split())[:220]}")
        return "\n".join(lines) if lines else "- (No visible records available.)"

    def build_turn_request(
        self,
        conversation_history: Sequence[Mapping[str, str]],
        *,
        profile_id: str | None = None,
    ) -> tuple[LLMRequest, RenderedPrompt]:
        """Build a KV-prefix-stable ``LLMRequest`` for one user-simulator turn (zero hidden truth).

        Static role/visible context stays in ``system_prefix`` (maximizing KV Prefix Cache hits
        across multi-turn dialogs), while dynamic ``conversation_history`` is passed in
        ``messages``. Blank or whitespace-only history entries are rejected fail-closed.
        """
        if not conversation_history:
            raise ValueError(
                "BoundedUserSimulator requires genuine conversation_history "
                "(never fabricate trivial greeting turns)"
            )
        msg_turns: list[LLMMessage] = []
        for idx, turn in enumerate(conversation_history):
            raw_content = str(turn.get("content", "")).strip()
            if not raw_content:
                raise ValueError(
                    f"conversation_history[{idx}] has blank content; "
                    "multi-turn simulation requires non-empty substantive turns"
                )
            raw_role = str(turn.get("role", "user")).strip().lower()
            # Map perspective for the user simulator (assistant questions -> user input to reply to)
            msg_role: Literal["user", "assistant"] = "assistant" if raw_role == "user" else "user"
            msg_turns.append(LLMMessage(role=msg_role, content=raw_content))
        msg_turns.append(
            LLMMessage(
                role="user",
                content="Provide your next concise reply strictly within your visible context.",
            )
        )
        rendered = render_prompt(
            "evaluation/user_simulator_turn",
            {
                "asker_name": self._card.asker_name,
                "asker_title": self._card.asker_title,
                "info_gap_summary": f"{self._card.topic} — {self._card.intent_summary}",
                "asker_visible_context": self._format_visible_context(),
            },
            override_dir=self._override_dir,
        )
        req = LLMRequest(
            system_prefix=rendered.text,
            messages=tuple(msg_turns),
            profile_id=profile_id,
            company_id=self._card.company_id,
            caller_family="eval_user_simulator",
            max_output_tokens=256,
            temperature=0.2,
        )
        return req, rendered

    async def respond_async(
        self,
        conversation_history: Sequence[Mapping[str, str]],
        *,
        llm_provider: LLMProvider | None = None,
        profile_id: str | None = None,
    ) -> UserSimulatorReply:
        """Generate a knowledge-bounded follow-up reply (LLM or deterministic offline stub)."""
        req, rendered = self.build_turn_request(conversation_history, profile_id=profile_id)
        vis_ids = tuple(
            dict.fromkeys(
                [*(r.entity_id for r in self._visible_records), *self._card.visible_entity_ids]
            )
        )
        if llm_provider is not None:
            resp = await llm_provider.complete(req)
            return UserSimulatorReply(
                text=resp.text.strip(),
                prompt_sha256=rendered.prompt_sha256,
                template_sha256=rendered.template_sha256,
                used_llm=True,
                visible_entity_ids_in_scope=vis_ids,
            )

        # Deterministic offline reply grounded strictly in AskerInfoGapCard & visible records
        last_msg = str(conversation_history[-1].get("content", "")).lower()
        matched_titles = [
            rec.title
            for rec in self._visible_records
            if any(tok in last_msg for tok in rec.title.lower().split() if len(tok) >= 4)
        ]
        if matched_titles:
            text = (
                f"From what I can see on my end, I only have '{matched_titles[0]}'. "
                f"Could you verify the latest details regarding {self._card.topic}?"
            )
        else:
            text = (
                f"I don't have access to that detail on my side — I just need clarity on "
                f"{self._card.topic} ({self._card.intent_summary})."
            )
        return UserSimulatorReply(
            text=text,
            prompt_sha256=rendered.prompt_sha256,
            template_sha256=rendered.template_sha256,
            used_llm=False,
            visible_entity_ids_in_scope=vis_ids,
        )


__all__ = [
    "ActorPublicProfile",
    "AskerInfoGapCard",
    "AskerLens",
    "BoundedUserSimulator",
    "EvidenceAuthoringSession",
    "SolverEvidenceLens",
    "UserSimulatorReply",
]
