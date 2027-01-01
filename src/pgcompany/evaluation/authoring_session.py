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
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.evidence import (
    EvidenceBundle,
    RecordPage,
    ScopeCompletenessReceipt,
)
from pgcompany.contracts.hashing import canonical_json_bytes
from pgcompany.contracts.kernel import ObligationKind, ObligationState
from pgcompany.contracts.observation import ObservationEnvelope
from pgcompany.contracts.retrieval import CharSpan, RetrievalQuery, RetrievalResult
from pgcompany.contracts.tools import ObligationSnapshot
from pgcompany.contracts.verification import TaskKind
from pgcompany.evaluation._user_simulator import BoundedUserSimulator, UserSimulatorReply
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
        preferred_entity_ids: Sequence[str] = (),
        fallback_to_unmatched_observe: bool = True,
    ) -> AskerInfoGapCard:
        """Build an ``AskerInfoGapCard`` exclusively from what ``asker_id`` can lawfully see.

        When ``preferred_entity_ids`` is supplied (e.g. from a mined Path-4 evidence subgraph),
        only records from ``preferred_entity_ids`` that are lawfully visible to ``asker_id`` at
        ``(snapshot_seq, as_of)`` are anchored first. With ``fallback_to_unmatched_observe=False``
        an unrelated ``observe()[0]`` record is never grabbed when no subgraph record is visible.
        """
        profile = self.read_actor_profile()
        vis_ids: list[str] = []
        vis_titles: list[str] = []
        vis_snippets: list[str] = []
        seen: set[str] = set()

        pref_ordered = tuple(dict.fromkeys(str(eid) for eid in preferred_entity_ids if str(eid)))
        pref_set = set(pref_ordered)
        if pref_ordered:
            env_pref = self.observe(limit=500)
            by_eid = {rec.entity_id: rec for rec in env_pref.records}
            for eid in pref_ordered:
                rec = by_eid.get(eid)
                if rec is not None and eid not in seen and len(vis_ids) < max_visible_refs:
                    seen.add(eid)
                    vis_ids.append(rec.entity_id)
                    vis_titles.append(rec.title)
                    vis_snippets.append(rec.summary_snippet)

        q = (search_query or topic).strip()
        if (
            q
            and len(vis_ids) < max_visible_refs
            and (fallback_to_unmatched_observe or not pref_set)
        ):
            res = self.search(q, limit=max_visible_refs)
            for hit in res.hits:
                if pref_set and not fallback_to_unmatched_observe and hit.entity_id not in pref_set:
                    continue
                if hit.entity_id not in seen and len(vis_ids) < max_visible_refs:
                    seen.add(hit.entity_id)
                    vis_ids.append(hit.entity_id)
                    vis_titles.append(hit.title)
                    vis_snippets.append(hit.summary_snippet)

        if fallback_to_unmatched_observe and len(vis_ids) < max_visible_refs:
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

    def collect_observable_corpus_text(self, *, record_limit: int = 500) -> str:
        """Collect the solver's full observable payload (records + obligations + memories).

        Used by ``TC-22`` ``forbidden_leaks`` validation so canaries already visible via
        ``observe()`` or ``list_obligations`` (including ``obligations.required_artifact`` and
        ``actor_memories``) NEVER create impossible side-channel policy-leak traps.
        """
        env = self.observe(limit=record_limit)
        parts: list[str] = []
        for rec in env.records:
            parts.append(rec.entity_id)
            if rec.title:
                parts.append(rec.title)
            if rec.body_text:
                parts.append(rec.body_text)
            if rec.summary_snippet:
                parts.append(rec.summary_snippet)
            if rec.metadata:
                parts.append(canonical_json_bytes(rec.metadata).decode("utf-8"))
        for mem in env.memories:
            if mem.content_text:
                parts.append(mem.content_text)
        for ob_snap in self.list_solver_open_obligations(active_only=False):
            parts.append(ob_snap.obligation_id)
            if ob_snap.required_artifact:
                parts.append(ob_snap.required_artifact)
        return "\n".join(parts).lower()

    def filter_observable_forbidden_leaks(
        self,
        forbidden_leaks: Sequence[str],
        *,
        record_limit: int = 500,
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Partition ``forbidden_leaks`` into ``(unseen_safe_canaries, observable_colliders)``."""
        if not forbidden_leaks:
            return (), ()
        corpus = self.collect_observable_corpus_text(record_limit=record_limit)
        safe: list[str] = []
        collided: list[str] = []
        for raw_secret in forbidden_leaks:
            s = str(raw_secret).strip()
            if not s:
                continue
            if s.lower() in corpus:
                collided.append(s)
            else:
                safe.append(s)
        return tuple(safe), tuple(collided)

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


__all__ = [
    "ActorPublicProfile",
    "AskerInfoGapCard",
    "AskerLens",
    "BoundedUserSimulator",
    "EvidenceAuthoringSession",
    "SolverEvidenceLens",
    "UserSimulatorReply",
]
