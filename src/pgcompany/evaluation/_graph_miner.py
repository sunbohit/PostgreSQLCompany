"""Path 4 read-only bitemporal Evidence-Graph miner & Capability Supply Matrix (TC-22).

Strictly obeys ``R3-EVAL-READONLY`` (only ``REPEATABLE READ READ ONLY`` ``SELECT`` queries
over entities already authorized by ``SolverEvidenceLens.observe()``).

Explicitly distinguishes:
- ``supported_with_supply``: pattern implemented AND >= 1 instance exists in this slice;
- ``corpus_supply_gap``: pattern implemented, but 0 instances exist in this company slice;
- ``algorithm_unsupported``: requested pattern is not implemented by the miner.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import psycopg

from pgcompany.contracts.kernel import UnsupportedBranchError
from pgcompany.contracts.observation import ObservedRecord
from pgcompany.evaluation.authoring_session import EvidenceAuthoringSession
from pgcompany.store import readonly

SupplyStatus = Literal["supported_with_supply", "corpus_supply_gap", "algorithm_unsupported"]

SUPPORTED_GRAPH_PATTERNS: tuple[str, ...] = (
    "version_evolution_chain",
    "edge_propagation_chain",
    "cross_carrier_collab_chain",
    "homonym_distractor_pair",
)

_TOKEN_RE = re.compile(r"[a-z0-9]{4,}")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "this",
        "that",
        "with",
        "from",
        "into",
        "about",
        "update",
        "notes",
        "status",
        "review",
        "report",
        "draft",
        "final",
        "project",
        "team",
        "internal",
    }
)


@dataclass(frozen=True)
class MinedEvidenceSubgraph:
    """One authorized bitemporal subgraph mined from ``entity_versions`` + ``entity_edges``."""

    pattern_id: str
    subgraph_id: str
    seed_entity_ids: tuple[str, ...]
    entity_types: tuple[str, ...]
    edge_kinds: tuple[str, ...]
    hop_depth: int
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "pattern_id": self.pattern_id,
            "subgraph_id": self.subgraph_id,
            "seed_entity_ids": list(self.seed_entity_ids),
            "entity_types": list(self.entity_types),
            "edge_kinds": list(self.edge_kinds),
            "hop_depth": self.hop_depth,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class CapabilitySupplyEntry:
    """One row in the Capability Supply Matrix."""

    pattern_id: str
    status: SupplyStatus
    instance_count: int
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "pattern_id": self.pattern_id,
            "status": self.status,
            "instance_count": self.instance_count,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CapabilitySupplyMatrix:
    """Explicit separation between 'algorithm unsupported' and 'corpus supply gap'."""

    entries: tuple[CapabilitySupplyEntry, ...]
    mined_subgraphs: tuple[MinedEvidenceSubgraph, ...]

    def status_for(self, pattern_id: str) -> SupplyStatus | None:
        for e in self.entries:
            if e.pattern_id == pattern_id:
                return e.status
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "entries": [e.to_dict() for e in self.entries],
            "mined_subgraphs": [s.to_dict() for s in self.mined_subgraphs],
        }


def _query_authorized_version_counts_and_edges(
    conn: psycopg.Connection[Any],
    session: EvidenceAuthoringSession,
    authorized_ids: Sequence[str],
) -> tuple[dict[str, int], list[tuple[str, str, str]]]:
    """Read version counts and active bitemporal edges strictly among ``authorized_ids``."""
    if not authorized_ids:
        return {}, []
    id_list = sorted(set(authorized_ids))

    def _run(cur: psycopg.Cursor[Any]) -> tuple[dict[str, int], list[tuple[str, str, str]]]:
        frontier = readonly.fetch_company_frontier_state(
            cur, company_id=session.company_id, as_of=session.as_of
        )
        if frontier is None:
            return {}, []
        cur_seq, has_future = frontier
        is_live = session.snapshot_seq >= cur_seq and not has_future
        tokens = (
            readonly.fetch_live_principal_tokens(
                cur, company_id=session.company_id, principal_id=session.solver_id
            )
            if is_live
            else readonly.fetch_historical_principal_tokens(
                cur,
                company_id=session.company_id,
                principal_id=session.solver_id,
                snapshot_seq=session.snapshot_seq,
                as_of=session.as_of,
            )
        )
        if not tokens:
            return {}, []

        cur.execute(
            """
            SELECT entity_id, COUNT(*)::int4
              FROM entity_versions
             WHERE company_id = %s
               AND entity_id = ANY(%s::text[])
               AND commit_seq <= %s
               AND available_at <= %s
               AND is_deleted = FALSE
               AND acl_tokens && %s::int4[]
             GROUP BY entity_id
             ORDER BY entity_id ASC
            """,
            (session.company_id, id_list, session.snapshot_seq, session.as_of, list(tokens)),
        )
        ver_counts = {str(r[0]): int(r[1]) for r in cur.fetchall()}

        cur.execute(
            """
            SELECT src_entity_id, dst_entity_id, edge_kind
              FROM entity_edges
             WHERE company_id = %s
               AND src_entity_id = ANY(%s::text[])
               AND dst_entity_id = ANY(%s::text[])
               AND commit_seq <= %s
               AND available_at <= %s
               AND (
                   superseded_seq IS NULL
                   OR superseded_seq > %s
                   OR superseded_available_at > %s
               )
               AND is_active = TRUE
             ORDER BY src_entity_id ASC, dst_entity_id ASC, edge_kind ASC
            """,
            (
                session.company_id,
                id_list,
                id_list,
                session.snapshot_seq,
                session.as_of,
                session.snapshot_seq,
                session.as_of,
            ),
        )
        edges = [(str(r[0]), str(r[1]), str(r[2])) for r in cur.fetchall()]
        return ver_counts, edges

    in_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
    if in_tx:
        with conn.cursor() as cur:
            return _run(cur)
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        return _run(cur)


def _title_tokens(title: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(title.lower()) if t not in _STOPWORDS}


def mine_evidence_graph_supply(
    conn: psycopg.Connection[Any],
    session: EvidenceAuthoringSession,
    *,
    requested_patterns: Sequence[str] = SUPPORTED_GRAPH_PATTERNS,
    max_per_pattern: int = 5,
    observe_limit: int = 200,
) -> CapabilitySupplyMatrix:
    """Mine authorized multi-hop evidence subgraphs and build a ``CapabilitySupplyMatrix``."""
    if max_per_pattern < 1:
        raise ValueError("max_per_pattern must be >= 1")
    if session.branch is not None and session.branch.is_isolated:
        raise UnsupportedBranchError(
            f"Isolated BranchScope ({session.branch.branch_id!r}) is not supported for "
            "evidence-graph mining; use the frozen base snapshot or fork_company()."
        )

    env = session.solver_lens().observe(limit=observe_limit)
    by_id: dict[str, ObservedRecord] = {r.entity_id: r for r in env.records}
    ver_counts, edges = _query_authorized_version_counts_and_edges(
        conn, session, list(by_id.keys())
    )

    mined: list[MinedEvidenceSubgraph] = []
    entries: list[CapabilitySupplyEntry] = []

    # Build directed + undirected adjacency maps
    out_adj: dict[str, list[tuple[str, str]]] = {eid: [] for eid in by_id}
    undir_adj: dict[str, list[tuple[str, str]]] = {eid: [] for eid in by_id}
    for src, dst, kind in edges:
        if src in by_id and dst in by_id and src != dst:
            out_adj[src].append((dst, kind))
            undir_adj[src].append((dst, kind))
            undir_adj[dst].append((src, kind))

    for pat in dict.fromkeys(requested_patterns):
        if pat not in SUPPORTED_GRAPH_PATTERNS:
            entries.append(
                CapabilitySupplyEntry(
                    pattern_id=pat,
                    status="algorithm_unsupported",
                    instance_count=0,
                    detail=f"Pattern {pat!r} is not implemented by the evidence-graph miner",
                )
            )
            continue

        found_for_pat: list[MinedEvidenceSubgraph] = []

        if pat == "version_evolution_chain":
            for eid, cnt in sorted(ver_counts.items()):
                if cnt >= 2 and eid in by_id:
                    rec = by_id[eid]
                    found_for_pat.append(
                        MinedEvidenceSubgraph(
                            pattern_id=pat,
                            subgraph_id=f"{pat}:{eid}",
                            seed_entity_ids=(eid,),
                            entity_types=(rec.entity_type,),
                            edge_kinds=(),
                            hop_depth=cnt,
                            summary=f"{rec.title} ({cnt} authorized versions)",
                        )
                    )
                    if len(found_for_pat) >= max_per_pattern:
                        break

        elif pat == "edge_propagation_chain":
            seen_chains: set[tuple[str, ...]] = set()
            for start in sorted(out_adj):
                for mid, k1 in out_adj[start]:
                    for end, k2 in out_adj.get(mid, ()):
                        if end in (start, mid):
                            continue
                        chain = (start, mid, end)
                        if chain in seen_chains:
                            continue
                        seen_chains.add(chain)
                        etypes = tuple(sorted({by_id[x].entity_type for x in chain}))
                        found_for_pat.append(
                            MinedEvidenceSubgraph(
                                pattern_id=pat,
                                subgraph_id=f"{pat}:{start}->{mid}->{end}",
                                seed_entity_ids=chain,
                                entity_types=etypes,
                                edge_kinds=(k1, k2),
                                hop_depth=2,
                                summary=(
                                    f"2-hop propagation: {start} -[{k1}]-> {mid} -[{k2}]-> {end}"
                                ),
                            )
                        )
                        if len(found_for_pat) >= max_per_pattern:
                            break
                    if len(found_for_pat) >= max_per_pattern:
                        break
                if len(found_for_pat) >= max_per_pattern:
                    break

        elif pat == "cross_carrier_collab_chain":
            visited: set[str] = set()
            for start in sorted(undir_adj):
                if start in visited or not undir_adj[start]:
                    continue
                comp_nodes: list[str] = []
                comp_edges: set[str] = set()
                q: deque[str] = deque([start])
                visited.add(start)
                while q:
                    u = q.popleft()
                    comp_nodes.append(u)
                    for v, ek in undir_adj[u]:
                        comp_edges.add(ek)
                        if v not in visited:
                            visited.add(v)
                            q.append(v)
                comp_nodes.sort()
                etypes = tuple(sorted({by_id[n].entity_type for n in comp_nodes}))
                if len(etypes) >= 2:
                    # Preserve carrier diversity before capping seeds to 4: pick the first sorted
                    # node of each distinct entity_type first, then fill remaining slots!
                    picked_seeds: list[str] = []
                    seen_types: set[str] = set()
                    for n in comp_nodes:
                        et = by_id[n].entity_type
                        if et not in seen_types:
                            seen_types.add(et)
                            picked_seeds.append(n)
                            if len(picked_seeds) >= 4:
                                break
                    if len(picked_seeds) < 4:
                        picked_set = set(picked_seeds)
                        for n in comp_nodes:
                            if n not in picked_set:
                                picked_seeds.append(n)
                                picked_set.add(n)
                                if len(picked_seeds) >= 4:
                                    break
                    seed_types = tuple(sorted({by_id[n].entity_type for n in picked_seeds}))
                    found_for_pat.append(
                        MinedEvidenceSubgraph(
                            pattern_id=pat,
                            subgraph_id=f"{pat}:{comp_nodes[0]}+{len(comp_nodes)}",
                            seed_entity_ids=tuple(picked_seeds),
                            entity_types=seed_types,
                            edge_kinds=tuple(sorted(comp_edges)),
                            hop_depth=max(1, len(comp_nodes) - 1),
                            summary=(
                                f"Cross-carrier component across {list(seed_types)} "
                                f"({len(comp_nodes)} records)"
                            ),
                        )
                    )
                    if len(found_for_pat) >= max_per_pattern:
                        break

        elif pat == "homonym_distractor_pair":
            ordered_ids = sorted(by_id)
            toks = {eid: _title_tokens(by_id[eid].title) for eid in ordered_ids}
            for i, e1 in enumerate(ordered_ids):
                if not toks[e1]:
                    continue
                for e2 in ordered_ids[i + 1 :]:
                    overlap = sorted(toks[e1] & toks[e2])
                    if overlap:
                        found_for_pat.append(
                            MinedEvidenceSubgraph(
                                pattern_id=pat,
                                subgraph_id=f"{pat}:{e1}|{e2}",
                                seed_entity_ids=(e1, e2),
                                entity_types=tuple(
                                    sorted({by_id[e1].entity_type, by_id[e2].entity_type})
                                ),
                                edge_kinds=(),
                                hop_depth=1,
                                summary=(
                                    f"Shared title token(s) {overlap[:2]} between "
                                    f"{by_id[e1].title!r} and {by_id[e2].title!r}"
                                ),
                            )
                        )
                        if len(found_for_pat) >= max_per_pattern:
                            break
                if len(found_for_pat) >= max_per_pattern:
                    break

        mined.extend(found_for_pat)
        if found_for_pat:
            entries.append(
                CapabilitySupplyEntry(
                    pattern_id=pat,
                    status="supported_with_supply",
                    instance_count=len(found_for_pat),
                    detail=f"Mined {len(found_for_pat)} authorized subgraph(s)",
                )
            )
        else:
            entries.append(
                CapabilitySupplyEntry(
                    pattern_id=pat,
                    status="corpus_supply_gap",
                    instance_count=0,
                    detail="Algorithm supported, but 0 matching authorized subgraphs exist",
                )
            )

    return CapabilitySupplyMatrix(
        entries=tuple(entries),
        mined_subgraphs=tuple(mined),
    )


__all__ = [
    "SUPPORTED_GRAPH_PATTERNS",
    "CapabilitySupplyEntry",
    "CapabilitySupplyMatrix",
    "MinedEvidenceSubgraph",
    "SupplyStatus",
    "mine_evidence_graph_supply",
]
