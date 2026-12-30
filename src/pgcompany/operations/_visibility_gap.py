"""Pure deterministic Dual-Lens Visibility Gap Diff engine (TC-18 / Plan 11).

Computes exact set-difference between Causal Audit Lens and Principal Slice Lens inside a
strictly ``READ ONLY`` PostgreSQL transaction — 100% isomorphic with ``TC-07`` ``observe()``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.kernel import UnsupportedBranchError
from pgcompany.contracts.operations import (
    RevocationEvidence,
    VisibilityGapReport,
)
from pgcompany.store import inspector_queries, readonly

_VersionTuple = tuple[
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


def _require_supported_branch(branch: BranchScope | None) -> None:
    if branch is not None and branch.branch_id is not None:
        raise UnsupportedBranchError(
            f"Isolated branch_id={branch.branch_id!r} requires OverlayStoreAdapter (TC-P1)"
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
    available_versions: Sequence[_VersionTuple],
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

    # Identify exact first version that dropped principal's ACL overlap (not a later body edit!)
    p_set = set(principal_tokens)
    prior_visible = [
        v for v in available_versions if v[0] < effective_version and (p_set & set(v[6]))
    ]
    if prior_visible:
        last_vis = prior_visible[-1]
        first_lost = next(
            (v for v in available_versions if v[0] > last_vis[0] and not (p_set & set(v[6]))),
            None,
        )
        lost_ver = first_lost[0] if first_lost is not None else effective_version
        lost_seq = first_lost[1] if first_lost is not None else effective_commit_seq
        lost_time = first_lost[3] if first_lost is not None else effective_available_at
        return RevocationEvidence(
            revocation_kind="entity_acl_shrunk",
            detail=(
                f"Previously visible at v{last_vis[0]}; ACL tightened at v{lost_ver} "
                f"(commit_seq={lost_seq})."
            ),
            last_visible_version=last_vis[0],
            revoked_at_seq=lost_seq,
            revoked_at_time=lost_time,
        )

    return RevocationEvidence(
        revocation_kind="never_authorized",
        detail=(
            f"Principal tokens {list(principal_tokens)} never overlapped "
            f"entity ACL tokens {list(effective_acl)}."
        ),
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

    # P2-1b: When caller asks about a specific expected_version that doesn't exist yet / isn't
    # committed or available at (snapshot_seq, as_of), diagnose THAT version accurately!
    if expected_version is not None:
        if expected_version < 1:
            raise ValueError("expected_version must be >= 1")
        req_row = next((v for v in versions if v[0] == expected_version), None)
        if req_row is None:
            max_ver = versions[-1][0]
            return VisibilityGapReport(
                company_id=company_id,
                principal_id=principal_id,
                entity_id=entity_id,
                snapshot_seq=snapshot_seq,
                as_of=as_of_utc,
                reason="NOT_FOUND",
                explanation=(
                    f"Requested {entity_id!r}@v{expected_version} does not exist "
                    f"(highest stored version is v{max_ver})."
                ),
            )
        if req_row[1] > snapshot_seq:
            return VisibilityGapReport(
                company_id=company_id,
                principal_id=principal_id,
                entity_id=entity_id,
                snapshot_seq=snapshot_seq,
                as_of=as_of_utc,
                reason="NOT_YET_COMMITTED",
                explanation=(
                    f"Requested {entity_id!r}@v{expected_version} committed at seq={req_row[1]}, "
                    f"after snapshot_seq={snapshot_seq}."
                ),
                earliest_commit_seq=req_row[1],
                earliest_available_at=req_row[3],
            )
        if req_row[3] > as_of_utc:
            delta_sec = round((req_row[3].astimezone(UTC) - as_of_utc).total_seconds(), 3)
            return VisibilityGapReport(
                company_id=company_id,
                principal_id=principal_id,
                entity_id=entity_id,
                snapshot_seq=snapshot_seq,
                as_of=as_of_utc,
                reason="NOT_YET_AVAILABLE",
                explanation=(
                    f"Requested {entity_id!r}@v{expected_version} is committed (seq={req_row[1]}) "
                    f"but not available until {req_row[3].astimezone(UTC).isoformat()}."
                ),
                earliest_commit_seq=req_row[1],
                earliest_available_at=req_row[3],
                seconds_until_available=delta_sec,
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


__all__ = ["explain_visibility_gap", "explain_visibility_gap_on_cursor"]
