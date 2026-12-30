"""Dual-Lens Enterprise Read-Only Inspector primitives (TC-18 / Plan 11 Layer 1).

Zero-LLM, strictly read-only SQL diagnostic layer (``SET LOCAL TRANSACTION READ ONLY``):
- **Principal Slice Lens** (``inspect_principal_slice``): delegates directly to ``TC-07``
  ``observe()`` and ``TC-19`` ``PgHybridRetriever`` (100% isomorphic with what simulated
  actors see — zero duplicated ACL logic);
- **Causal Audit Lens** (``inspect_causal_timeline``, ``inspect_real_artifact_slice``,
  ``list_control_interventions``): inspects authoritative versions, edges, obligations,
  reservations, events, CAS blobs, and immutable ``control_interventions``;
- **Deterministic Visibility Gap Diff** (``explain_visibility_gap``): exact set-difference
  between the two lenses returning ``VISIBLE`` / ``NOT_FOUND`` / ``NOT_YET_COMMITTED`` /
  ``NOT_YET_AVAILABLE`` / ``SUPERSEDED_OR_DELETED`` / ``ACL_DENIED`` with causal revocation
  evidence (group removal, actor departure, or entity ACL shrinkage).

Strictly guarded by ``R11-DIRECTOR-NO-EVAL-SECRETS``: ZERO imports of ``evaluation/`` or
queries against hidden ``task_cases``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.kernel import UnsupportedBranchError
from pgcompany.contracts.operations import (
    ArtifactSlicePreview,
    CausalTimelineEntry,
    CausalTimelineReport,
    ControlInterventionRecord,
    PrincipalSliceReport,
    RevocationEvidence,
    VisibilityGapReport,
)
from pgcompany.contracts.retrieval import RetrievalQuery
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.simulation.observe import observe
from pgcompany.store import inspector_queries, readonly


def _require_supported_branch(branch: BranchScope | None) -> None:
    if branch is not None and branch.branch_id is not None:
        raise UnsupportedBranchError(
            f"Isolated branch_id={branch.branch_id!r} requires OverlayStoreAdapter (TC-P1)"
        )


def explain_visibility_gap_on_cursor(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    entity_id: str,
    snapshot_seq: int,
    as_of: datetime,
    expected_version: int | None = None,
) -> VisibilityGapReport:
    """Cursor-level deterministic visibility diff (runs inside caller's ``READ ONLY`` txn)."""
    as_of_utc = as_of.astimezone(UTC)
    versions = inspector_queries.fetch_entity_versions_for_gap(
        cur, company_id=company_id, entity_id=entity_id
    )
    if not versions:
        return VisibilityGapReport(
            company_id=company_id,
            principal_id=principal_id,
            entity_id=entity_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of_utc,
            reason="NOT_FOUND",
            explanation=f"Entity {entity_id!r} does not exist in company {company_id}.",
        )

    earliest_seq = min(v[1] for v in versions)
    earliest_avail = min(v[3] for v in versions)

    # 1. Committed at or before snapshot_seq?
    committed = [v for v in versions if v[1] <= snapshot_seq]
    if not committed:
        return VisibilityGapReport(
            company_id=company_id,
            principal_id=principal_id,
            entity_id=entity_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of_utc,
            reason="NOT_YET_COMMITTED",
            explanation=(
                f"Entity {entity_id!r} first committed at seq={earliest_seq}, "
                f"after snapshot_seq={snapshot_seq}."
            ),
            earliest_commit_seq=earliest_seq,
            earliest_available_at=earliest_avail,
        )

    # 2. Available at or before as_of?
    available = [v for v in committed if v[3] <= as_of_utc]
    if not available:
        first_c_avail = min(v[3] for v in committed)
        delta_sec = round((first_c_avail.astimezone(UTC) - as_of_utc).total_seconds(), 3)
        return VisibilityGapReport(
            company_id=company_id,
            principal_id=principal_id,
            entity_id=entity_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of_utc,
            reason="NOT_YET_AVAILABLE",
            explanation=(
                f"Entity {entity_id!r} is committed (seq<={snapshot_seq}) but not available "
                f"until {first_c_avail.astimezone(UTC).isoformat()} ({delta_sec:.1f}s remaining)."
            ),
            earliest_commit_seq=min(v[1] for v in committed),
            earliest_available_at=first_c_avail,
            seconds_until_available=delta_sec,
        )

    # 3. Lock the EXACT effective version at (snapshot_seq, as_of) using observe()'s O(1) predicate
    effective = next(
        (
            v
            for v in reversed(available)
            if v[4] is None or v[4] > snapshot_seq or (v[5] is not None and v[5] > as_of_utc)
        ),
        None,
    )

    # Resolve principal's exact INT4[] tokens via observe()'s exact live/historical path
    frontier = readonly.fetch_company_frontier_state(cur, company_id=company_id, as_of=as_of_utc)
    if frontier is None:
        principal_tokens: tuple[int, ...] = ()
    else:
        cur_seq, has_future = frontier
        is_live = snapshot_seq >= cur_seq and not has_future
        if is_live:
            principal_tokens = readonly.fetch_live_principal_tokens(
                cur, company_id=company_id, principal_id=principal_id
            )
        else:
            principal_tokens = readonly.fetch_historical_principal_tokens(
                cur,
                company_id=company_id,
                principal_id=principal_id,
                snapshot_seq=snapshot_seq,
                as_of=as_of_utc,
            )

    if effective is None:
        latest_avail = available[-1]
        return VisibilityGapReport(
            company_id=company_id,
            principal_id=principal_id,
            entity_id=entity_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of_utc,
            reason="SUPERSEDED_OR_DELETED",
            explanation=(
                f"All available versions of {entity_id!r} were superseded prior to "
                f"(seq={snapshot_seq}, as_of={as_of_utc.isoformat()})."
            ),
            effective_version=latest_avail[0],
            effective_commit_seq=latest_avail[1],
            effective_available_at=latest_avail[3],
            principal_token_ids=principal_tokens,
        )

    eff_ver, eff_seq, _eff_occ, eff_avail, _sup_seq, _sup_av, eff_acl, eff_del, eff_actor, _, _ = (
        effective
    )

    # Explicit expected_version superseded check (e.g., caller asking why v1 disappeared)
    if expected_version is not None and expected_version < eff_ver:
        eff_visible = (not eff_del) and bool(set(principal_tokens) & set(eff_acl))
        return VisibilityGapReport(
            company_id=company_id,
            principal_id=principal_id,
            entity_id=entity_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of_utc,
            reason="SUPERSEDED_OR_DELETED",
            explanation=(
                f"Requested {entity_id!r}@v{expected_version} was superseded by v{eff_ver} "
                f"(commit_seq={eff_seq}, is_deleted={eff_del}, visible={eff_visible})."
            ),
            effective_version=eff_ver,
            effective_commit_seq=eff_seq,
            effective_available_at=eff_avail,
            is_deleted=eff_del,
            superseded_by_version=eff_ver,
            superseded_by_visible=eff_visible,
            principal_token_ids=principal_tokens,
            entity_acl_token_ids=eff_acl,
        )

    # 4. Logically deleted at effective slice?
    if eff_del:
        return VisibilityGapReport(
            company_id=company_id,
            principal_id=principal_id,
            entity_id=entity_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of_utc,
            reason="SUPERSEDED_OR_DELETED",
            explanation=(
                f"Entity {entity_id!r} was logically deleted at v{eff_ver} "
                f"(commit_seq={eff_seq}, by {eff_actor})."
            ),
            effective_version=eff_ver,
            effective_commit_seq=eff_seq,
            effective_available_at=eff_avail,
            is_deleted=True,
            principal_token_ids=principal_tokens,
            entity_acl_token_ids=eff_acl,
        )

    # 5. Slice-then-Authorize exact INT4[] overlap check
    matched = tuple(sorted(set(principal_tokens) & set(eff_acl)))
    if matched:
        tok_keys = inspector_queries.fetch_acl_token_keys(
            cur, company_id=company_id, token_ids=matched
        )
        matched_keys = tuple(tok_keys.get(tid, str(tid)) for tid in matched)
        return VisibilityGapReport(
            company_id=company_id,
            principal_id=principal_id,
            entity_id=entity_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of_utc,
            reason="VISIBLE",
            explanation=(
                f"Principal {principal_id!r} can read {entity_id!r}@v{eff_ver} "
                f"(commit_seq={eff_seq}) via ACL token(s) {list(matched_keys)}."
            ),
            effective_version=eff_ver,
            effective_commit_seq=eff_seq,
            effective_available_at=eff_avail,
            principal_token_ids=principal_tokens,
            entity_acl_token_ids=eff_acl,
            matched_token_ids=matched,
            matched_token_keys=matched_keys,
        )

    # 6. ACL_DENIED — deterministically attribute revocation cause
    rev_evidence = _diagnose_acl_revocation(
        cur,
        company_id=company_id,
        principal_id=principal_id,
        principal_tokens=principal_tokens,
        effective_version=eff_ver,
        effective_commit_seq=eff_seq,
        effective_available_at=eff_avail,
        effective_acl=eff_acl,
        available_versions=available,
        snapshot_seq=snapshot_seq,
        as_of=as_of_utc,
    )
    return VisibilityGapReport(
        company_id=company_id,
        principal_id=principal_id,
        entity_id=entity_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of_utc,
        reason="ACL_DENIED",
        explanation=(
            f"Principal {principal_id!r} lacks ACL overlap for {entity_id!r}@v{eff_ver}: "
            f"{rev_evidence.detail}"
        ),
        effective_version=eff_ver,
        effective_commit_seq=eff_seq,
        effective_available_at=eff_avail,
        principal_token_ids=principal_tokens,
        entity_acl_token_ids=eff_acl,
        revocation_evidence=rev_evidence,
    )


def _diagnose_acl_revocation(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    principal_tokens: tuple[int, ...],
    effective_version: int,
    effective_commit_seq: int,
    effective_available_at: datetime,
    effective_acl: tuple[int, ...],
    available_versions: Sequence[
        tuple[
            int,
            int,
            datetime,
            datetime,
            int | None,
            datetime | None,
            tuple[int, ...],
            bool,
            str,
            str,
            str,
        ]
    ],
    snapshot_seq: int,
    as_of: datetime,
) -> RevocationEvidence:
    actor_info = inspector_queries.fetch_actor_status_info(
        cur, company_id=company_id, actor_id=principal_id
    )
    if actor_info is None:
        return RevocationEvidence(
            revocation_kind="actor_not_found",
            detail=f"Actor {principal_id!r} does not exist in company {company_id}.",
        )
    _akind, is_active, dep_seq, dep_time = actor_info
    if (
        dep_seq is not None and snapshot_seq >= dep_seq and (dep_time is None or as_of >= dep_time)
    ) or (dep_seq is None and not is_active):
        return RevocationEvidence(
            revocation_kind="actor_departed",
            detail=f"Actor {principal_id!r} departed/deactivated (all ACL tokens revoked).",
            revoked_at_seq=dep_seq,
            revoked_at_time=dep_time,
        )

    grp_rev = inspector_queries.fetch_recent_group_revocation_for_tokens(
        cur,
        company_id=company_id,
        principal_id=principal_id,
        target_acl_tokens=effective_acl,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
    )
    if grp_rev is not None:
        gid, rseq, rtime = grp_rev
        return RevocationEvidence(
            revocation_kind="group_membership_removed",
            detail=f"Removed from container {gid!r} at seq={rseq} ({rtime.isoformat()}).",
            group_id=gid,
            revoked_at_seq=rseq,
            revoked_at_time=rtime,
        )

    # Did an earlier version overlap principal's tokens before entity ACL shrinkage?
    p_set = set(principal_tokens)
    prior_visible = [
        v for v in available_versions if v[0] < effective_version and (p_set & set(v[6]))
    ]
    if prior_visible:
        last_vis = prior_visible[-1]
        return RevocationEvidence(
            revocation_kind="entity_acl_shrunk",
            detail=(
                f"Previously visible at v{last_vis[0]}; ACL tightened by v{effective_version} "
                f"(commit_seq={effective_commit_seq})."
            ),
            last_visible_version=last_vis[0],
            revoked_at_seq=effective_commit_seq,
            revoked_at_time=effective_available_at,
        )

    return RevocationEvidence(
        revocation_kind="never_authorized",
        detail=(
            f"Principal tokens {list(principal_tokens)} never overlapped "
            f"entity ACL tokens {list(effective_acl)}."
        ),
    )


def explain_visibility_gap(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    principal_id: str,
    entity_id: str,
    snapshot_seq: int,
    as_of: datetime,
    expected_version: int | None = None,
    branch: BranchScope | None = None,
) -> VisibilityGapReport:
    """Pure ``READ ONLY`` deterministic dual-lens visibility diff (zero write side effects)."""
    _require_supported_branch(branch)
    if as_of.tzinfo is None:
        raise ValueError("explain_visibility_gap() requires timezone-aware as_of")
    if snapshot_seq < 0:
        raise ValueError("snapshot_seq must be >= 0")

    in_outer_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
    if in_outer_tx:
        with conn.cursor() as cur:
            return explain_visibility_gap_on_cursor(
                cur,
                company_id=company_id,
                principal_id=principal_id,
                entity_id=entity_id,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
                expected_version=expected_version,
            )

    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        return explain_visibility_gap_on_cursor(
            cur,
            company_id=company_id,
            principal_id=principal_id,
            entity_id=entity_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            expected_version=expected_version,
        )


def inspect_principal_slice(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    entity_types: Sequence[str] | None = None,
    query_text: str | None = None,
    retriever: PgHybridRetriever | None = None,
    limit: int = 50,
    branch: BranchScope | None = None,
) -> PrincipalSliceReport:
    """Inspect a principal's exact authorized slice via ``observe()`` + optional hybrid search."""
    _require_supported_branch(branch)
    if as_of.tzinfo is None:
        raise ValueError("inspect_principal_slice() requires timezone-aware as_of")

    env = observe(
        conn,
        company_id=company_id,
        principal_id=principal_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        entity_types=entity_types,
        limit=limit,
        branch=branch,
    )
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        bm25_seq, embed_seq = inspector_queries.fetch_index_watermarks(cur, company_id=company_id)

    retrieval_res = None
    if query_text is not None and query_text.strip():
        ret = retriever or PgHybridRetriever()
        retrieval_res = ret.search(
            conn,
            RetrievalQuery(
                company_id=company_id,
                principal_id=principal_id,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
                query_text=query_text,
                limit=min(limit, 100),
                enable_vector=retriever is not None,
                branch=branch,
            ),
        )

    return PrincipalSliceReport(
        company_id=company_id,
        principal_id=principal_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of.astimezone(UTC),
        observation=env,
        retrieval=retrieval_res,
        bm25_seq=bm25_seq,
        embed_seq=embed_seq,
    )


def inspect_causal_timeline(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    entity_id: str | None = None,
    obligation_id: str | None = None,
    limit: int = 50,
) -> CausalTimelineReport:
    """Pure ``READ ONLY`` causal-audit timeline for an ``entity_id`` or ``obligation_id``."""
    if (entity_id is None) == (obligation_id is None):
        raise ValueError("Specify exactly one of entity_id or obligation_id")
    if limit < 1:
        raise ValueError("limit must be >= 1")

    entries: list[CausalTimelineEntry] = []
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        target_kind: Literal["entity", "obligation"]
        target_id: str
        resolved_entity_id: str | None = entity_id

        if obligation_id is not None:
            target_kind = "obligation"
            target_id = obligation_id
            ob_row = inspector_queries.fetch_obligation_for_timeline(
                cur, company_id=company_id, obligation_id=obligation_id
            )
            if ob_row is not None:
                resolved_entity_id = str(ob_row[3])
                w_seq = int(ob_row[8]) if ob_row[8] is not None else 0
                entries.append(
                    CausalTimelineEntry(
                        entry_kind="obligation",
                        commit_seq=w_seq,
                        at_time=ob_row[9],
                        actor_id=str(ob_row[1]),
                        summary=(
                            f"Obligation {ob_row[0]} ({ob_row[4]}) state={ob_row[5]} "
                            f"owner={ob_row[1]} requester={ob_row[2]}"
                        ),
                        details={
                            "obligation_id": str(ob_row[0]),
                            "source_entity_id": resolved_entity_id,
                            "state": str(ob_row[5]),
                            "due_at": ob_row[6].isoformat() if ob_row[6] else None,
                            "witness_commit_seq": int(ob_row[8]) if ob_row[8] is not None else None,
                        },
                    )
                )
            for ir in inspector_queries.fetch_control_interventions(
                cur, company_id=company_id, limit=limit, target_ref=obligation_id
            ):
                entries.append(
                    CausalTimelineEntry(
                        entry_kind="control_intervention",
                        commit_seq=int(ir[4]),
                        at_time=ir[5],
                        actor_id=str(ir[2]),
                        summary=f"Intervention ({ir[3]}): {ir[6]}",
                        details={
                            "intervention_id": str(ir[0]),
                            "change": dict(ir[8]) if isinstance(ir[8], dict) else {},
                            "expected_effect": str(ir[9]),
                        },
                    )
                )
        else:
            if entity_id is None:
                raise ValueError("entity_id is required when obligation_id is None")
            target_kind = "entity"
            target_id = entity_id

        if resolved_entity_id is not None:
            versions, edges, obs, res_rows, ev_rows, int_rows = (
                inspector_queries.fetch_causal_timeline_entity_rows(
                    cur, company_id=company_id, entity_id=resolved_entity_id
                )
            )
            for v in versions:
                entries.append(
                    CausalTimelineEntry(
                        entry_kind="entity_version",
                        commit_seq=int(v[1]),
                        at_time=v[2],
                        actor_id=str(v[4]),
                        summary=(
                            f"{resolved_entity_id}@v{v[0]} ({v[5]}) "
                            f"{'DELETED' if v[8] else repr(str(v[6]))} origin={v[7]}"
                        ),
                        details={
                            "version": int(v[0]),
                            "available_at": v[3].isoformat(),
                            "origin_kind": str(v[7]),
                            "is_deleted": bool(v[8]),
                        },
                    )
                )
            for e in edges:
                entries.append(
                    CausalTimelineEntry(
                        entry_kind="entity_edge",
                        commit_seq=int(e[3]),
                        at_time=e[4],
                        actor_id=None,
                        summary=f"Edge {e[0]} --{e[1]}--> {e[2]} (active={e[5]})",
                        details={
                            "src_entity_id": str(e[0]),
                            "edge_kind": str(e[1]),
                            "dst_entity_id": str(e[2]),
                            "is_active": bool(e[5]),
                        },
                    )
                )
            if target_kind == "entity":
                for ob in obs:
                    w_seq = int(ob[6]) if ob[6] is not None else 0
                    entries.append(
                        CausalTimelineEntry(
                            entry_kind="obligation",
                            commit_seq=w_seq,
                            at_time=ob[7],
                            actor_id=str(ob[1]),
                            summary=f"Obligation {ob[0]} ({ob[3]}) state={ob[4]} owner={ob[1]}",
                            details={
                                "obligation_id": str(ob[0]),
                                "state": str(ob[4]),
                                "witness_commit_seq": int(ob[6]) if ob[6] is not None else None,
                            },
                        )
                    )
            for rr in res_rows:
                rr_time = (
                    rr[2].lower
                    if rr[2] is not None and rr[2].lower is not None
                    else datetime.now(UTC)
                )
                entries.append(
                    CausalTimelineEntry(
                        entry_kind="resource_reservation",
                        commit_seq=int(rr[6]),
                        at_time=rr_time,
                        actor_id=str(rr[1]),
                        summary=(
                            f"Reservation {rr[1]} ({rr[3]}) active={rr[5]} cancelled_seq={rr[7]}"
                        ),
                        details={
                            "reservation_id": str(rr[0]),
                            "resource_id": str(rr[1]),
                            "owner_event_id": str(rr[4]),
                            "is_active": bool(rr[5]),
                        },
                    )
                )
            for ev in ev_rows:
                entries.append(
                    CausalTimelineEntry(
                        entry_kind="event",
                        commit_seq=int(ev[0]),
                        at_time=ev[5],
                        actor_id=str(ev[3]),
                        summary=f"Event {ev[2]} (origin={ev[4]})",
                        details={
                            "event_type": str(ev[2]),
                            "origin_kind": str(ev[4]),
                            "payload": dict(ev[6]) if isinstance(ev[6], dict) else {},
                        },
                    )
                )
            seen_int_ids = {
                str(e.details.get("intervention_id"))
                for e in entries
                if e.entry_kind == "control_intervention"
            }
            for ir in int_rows:
                iid = str(ir[0])
                if iid in seen_int_ids:
                    continue
                entries.append(
                    CausalTimelineEntry(
                        entry_kind="control_intervention",
                        commit_seq=int(ir[3]),
                        at_time=ir[4],
                        actor_id=str(ir[1]),
                        summary=f"Intervention ({ir[2]}): {ir[5]}",
                        details={
                            "intervention_id": iid,
                            "change": dict(ir[7]) if isinstance(ir[7], dict) else {},
                            "expected_effect": str(ir[8]),
                        },
                    )
                )

    entries.sort(key=lambda e: (e.commit_seq, e.at_time, e.entry_kind, e.summary))
    truncated = len(entries) > limit
    return CausalTimelineReport(
        company_id=company_id,
        target_kind=target_kind,
        target_id=target_id,
        entries=tuple(entries[:limit]),
        truncated=truncated,
    )


def inspect_real_artifact_slice(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    entity_id: str,
    version: int | None = None,
    at: int = 0,
    max_chars: int = 4_000,
    cas_root: Path | None = None,
) -> ArtifactSlicePreview | None:
    """Read authoritative ``entity_versions`` text slice & optional CAS SHA-256 verification."""
    if at < 0 or max_chars < 1:
        raise ValueError("at must be >= 0 and max_chars must be >= 1")

    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        row = inspector_queries.fetch_artifact_version_and_blob(
            cur, company_id=company_id, entity_id=entity_id, version=version
        )
    if row is None:
        return None

    ver = int(row[0])
    etype = str(row[1])
    title = str(row[2])
    body = str(row[3])
    csha = str(row[4])
    bsha = str(row[5]) if row[5] is not None else None
    bsize = int(row[6]) if row[6] is not None else None
    bmime = str(row[7]) if row[7] is not None else None
    buri = str(row[8]) if row[8] is not None else None

    total = len(body)
    start = min(at, total)
    end = min(total, start + max_chars)

    verified: bool | None = None
    if bsha is not None and cas_root is not None:
        candidate_paths = (
            cas_root / "blobs" / bsha[:2] / bsha[2:4] / bsha,
            cas_root / bsha[:2] / bsha[2:4] / bsha,
        )
        blob_path = next((p for p in candidate_paths if p.is_file()), None)
        if blob_path is not None:
            digest = hashlib.sha256(blob_path.read_bytes()).hexdigest()
            verified = digest == bsha
        else:
            verified = False

    return ArtifactSlicePreview(
        company_id=company_id,
        entity_id=entity_id,
        version=ver,
        entity_type=etype,
        title=title,
        content_sha256=csha,
        total_chars=total,
        slice_start=start,
        slice_end=end,
        text_slice=body[start:end],
        binary_sha256=bsha,
        blob_byte_size=bsize,
        blob_mime_type=bmime,
        blob_storage_uri=buri,
        blob_sha256_verified=verified,
    )


def list_control_interventions(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    limit: int = 50,
    target_ref: str | None = None,
) -> tuple[ControlInterventionRecord, ...]:
    """Read immutable audit records from ``control_interventions`` in a ``READ ONLY`` txn."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        rows = inspector_queries.fetch_control_interventions(
            cur, company_id=company_id, limit=limit, target_ref=target_ref
        )
    return tuple(
        ControlInterventionRecord(
            intervention_id=r[0],
            company_id=r[1],
            operator_or_rule=str(r[2]),
            lifecycle_phase=cast(Literal["design", "running", "repair"], str(r[3])),
            observed_seq=int(r[4]),
            at_sim_time=r[5],
            reason=str(r[6]),
            target_refs=tuple(str(x) for x in (r[7] or ())),
            change=dict(r[8]) if isinstance(r[8], dict) else {},
            expected_effect=str(r[9]),
            created_at=r[10],
        )
        for r in rows
    )


__all__ = [
    "explain_visibility_gap",
    "explain_visibility_gap_on_cursor",
    "inspect_causal_timeline",
    "inspect_principal_slice",
    "inspect_real_artifact_slice",
    "list_control_interventions",
]
