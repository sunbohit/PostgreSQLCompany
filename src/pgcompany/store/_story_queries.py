"""Pure read-only SQL snapshot queries for the TC-30 White-Box HTML Story Viewer.

Whitelisted in ``_STORE_READONLY_MODULES`` (``SELECT``-only, ZERO write statements) and
strictly governed by ``R11-DIRECTOR-NO-EVAL-SECRETS`` (ZERO imports of ``evaluation/`` and
ZERO queries against hidden ``task_cases``) and ``R12-STORE-BOTTOM-LAYER``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.store import _health_material_queries, health_queries, readonly


@dataclass(frozen=True)
class StoryPathologyReading:
    """Compact Layer 1-3 pathological red-flag summary computed without evaluation secrets."""

    flag_id: str
    severity: str
    prototype_name: str
    summary: str


@dataclass(frozen=True)
class StorySnapshot:
    """Bounded read-only snapshot rendered by ``operations/story_viewer.py``."""

    company_id: UUID
    org_name: str
    domain_pack: str
    lifecycle_state: str
    current_commit_seq: int
    sim_clock: datetime
    horizon_end: datetime
    actors: tuple[dict[str, Any], ...]
    rejected_actions: tuple[dict[str, Any], ...]
    rejected_actions_total: int
    missed_events: tuple[dict[str, Any], ...]
    missed_obligations: tuple[dict[str, Any], ...]
    events: tuple[dict[str, Any], ...]
    events_total: int
    entity_versions: tuple[dict[str, Any], ...]
    distinct_entities_total: int
    memories_summary: dict[str, int]
    structural_counts: dict[str, int]
    rlvr_counts: dict[str, int]
    raw_flags: tuple[StoryPathologyReading, ...]


def _mean_pairwise_jsd_base2(distributions: Sequence[Mapping[str, int]]) -> float | None:
    normed: list[dict[str, float]] = []
    for dist in distributions:
        tot = sum(v for v in dist.values() if v > 0)
        if tot > 0:
            normed.append({k: v / tot for k, v in dist.items() if v > 0})
    m = len(normed)
    if m < 2:
        return None
    pair_sum = 0.0
    pair_cnt = 0
    for i in range(m):
        for j in range(i + 1, m):
            p, q = normed[i], normed[j]
            jsd = 0.0
            for k in set(p) | set(q):
                pk = p.get(k, 0.0)
                qk = q.get(k, 0.0)
                mk = 0.5 * (pk + qk)
                if pk > 0.0:
                    jsd += 0.5 * pk * math.log2(pk / mk)
                if qk > 0.0:
                    jsd += 0.5 * qk * math.log2(qk / mk)
            pair_sum += jsd
            pair_cnt += 1
    return pair_sum / pair_cnt


def _compute_layer13_pathological_flags(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    lifecycle_state: str,
) -> tuple[dict[str, int], dict[str, int], tuple[StoryPathologyReading, ...]]:
    s1 = health_queries.fetch_s1_reporting_tree_cycles(cur, company_id=company_id)
    s2 = health_queries.fetch_s2_acl_internal_integrity(cur, company_id=company_id)
    s3 = health_queries.fetch_s3_version_monotonicity(cur, company_id=company_id)
    s4 = health_queries.fetch_s4_cas_and_obligation_integrity(cur, company_id=company_id)
    s5 = health_queries.fetch_s5_index_watermark_lag(cur, company_id=company_id)
    b1b = health_queries.fetch_b1b_people_measurable_action_mix(cur, company_id=company_id)
    b2_matrix = health_queries.fetch_b2_actor_action_tool_matrix(cur, company_id=company_id)
    b3 = health_queries.fetch_b3_no_progress_spin_rate(cur, company_id=company_id)
    p3 = health_queries.fetch_p3_response_latency(cur, company_id=company_id)
    m1 = _health_material_queries.fetch_m1_substantive_body_rate(cur, company_id=company_id)
    m2 = _health_material_queries.fetch_m2_multi_version_evolution(cur, company_id=company_id)
    m3 = _health_material_queries.fetch_m3_binary_and_shown_coverage(cur, company_id=company_id)
    rv = _health_material_queries.fetch_r1_r5_rlvr_readiness(cur, company_id=company_id)
    sys_cnt, all_cnt = _health_material_queries.fetch_system_seed_entity_share(
        cur, company_id=company_id
    )

    s4_tot = int(s4[0]) + int(s4[1]) + int(s4[2])
    structural = {
        "S1_reporting_cycles": int(s1[0]),
        "S2_acl_violations": int(s2.total_violations),
        "S3_version_violations": int(s3[0]),
        "S4_ref_violations": s4_tot,
        "S5_bm25_lag": int(s5[3]),
    }
    rlvr = {
        "R1_long_docs": rv.r1_long_doc_cnt,
        "R2_bitemporal_entities": rv.r2_bitemporal_entity_cnt,
        "R3_group_revocations": rv.r3_group_revocations,
        "R3_departed_actors": rv.r3_departed_actors,
        "R3_invalidated_memories": rv.r3_invalidated_memories,
        "R4_pending_write_obligations": rv.r4_pending_write_obligations,
        "R5_live_entities": rv.r5_live_entity_cnt,
        "active_internal_actors": rv.active_internal_actors,
    }

    flags: list[StoryPathologyReading] = []
    if rv.r5_live_entity_cnt < 15 and rv.r1_long_doc_cnt == 0 and rv.r3_group_revocations == 0:
        flags.append(
            StoryPathologyReading(
                "PATHO-01",
                "rlvr_not_ready",
                "toy_low_entropy_shell",
                f"live={rv.r5_live_entity_cnt} (<15), long_docs=0, revocations=0",
            )
        )
    b1b_tot = sum(b1b.values())
    if all_cnt > 0 and (sys_cnt / all_cnt) > 0.60 and b1b_tot < 5:
        flags.append(
            StoryPathologyReading(
                "PATHO-02",
                "warning",
                "system_noise_inflation",
                f"system_seed_share={sys_cnt}/{all_cnt}, people_acts={b1b_tot}",
            )
        )
    b3_rate = (b3[0] / b3[1]) if b3[1] > 0 else 0.0
    if b3[1] > 0 and b3_rate > 0.25:
        flags.append(
            StoryPathologyReading(
                "PATHO-04",
                "critical",
                "spin_loop_zombie_org",
                f"spin_rate={b3_rate:.2f} ({b3[0]}/{b3[1]})",
            )
        )
    p3_zero = (p3[0] / p3[1]) if p3[1] > 0 else 0.0
    if p3[1] > 0 and p3_zero > 0.80 and m2[0] == 0:
        flags.append(
            StoryPathologyReading(
                "PATHO-05",
                "warning",
                "zero_friction_instant_reply_vacuum",
                f"zero_delay_ratio={p3_zero:.2f}, multiversion_entities=0",
            )
        )
    # P1-5: Pure Layer 1-3 PATHO-06 (homogenized template mill OR majority-silent zombie roster)
    per_actor_acts = [sum(d.values()) for d in b2_matrix.values()]
    b2_part = (
        (sum(1 for x in per_actor_acts if x > 0) / len(per_actor_acts)) if per_actor_acts else None
    )
    b2_jsd = _mean_pairwise_jsd_base2(list(b2_matrix.values()))
    m1_rate = (m1[0] / m1[1]) if m1[1] > 0 else None
    m3_shown = (m3[1] / m3[2]) if m3[2] > 0 else None
    low_div_mill = (
        rv.active_internal_actors >= 4
        and b2_jsd is not None
        and b2_jsd < 0.08
        and ((m1_rate is not None and m1_rate < 0.65) or (m3_shown is not None and m3_shown < 0.20))
    )
    majority_silent = (
        rv.active_internal_actors >= 4
        and b1b_tot >= rv.active_internal_actors
        and b2_part is not None
        and b2_part < 0.50
    )
    if low_div_mill or majority_silent:
        flags.append(
            StoryPathologyReading(
                "PATHO-06",
                "warning",
                "homogenized_template_mill",
                f"mean_pairwise_jsd={b2_jsd}, active_participation_ratio={b2_part}, "
                f"substantive_rate={m1_rate}, shown_receipt_rate={m3_shown}",
            )
        )
    is_frozen = lifecycle_state in ("finished", "stopped", "archived")
    s5_bad = structural["S5_bm25_lag"] != 0 if is_frozen else structural["S5_bm25_lag"] < 0
    if (
        structural["S1_reporting_cycles"] > 0
        or structural["S2_acl_violations"] > 0
        or structural["S3_version_violations"] > 0
        or structural["S4_ref_violations"] > 0
        or s5_bad
    ):
        flags.append(
            StoryPathologyReading(
                "PATHO-07",
                "quarantine",
                "structurally_corrupted_org",
                f"S1={structural['S1_reporting_cycles']}, S2={structural['S2_acl_violations']}, "
                f"S3={structural['S3_version_violations']}, S4={structural['S4_ref_violations']}, "
                f"S5_lag={structural['S5_bm25_lag']}",
            )
        )
    return structural, rlvr, tuple(flags)


def fetch_story_snapshot_cur(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    max_events: int = 500,
    max_entities: int = 200,
    focus_actor_ids: Sequence[str] = (),
) -> StorySnapshot:
    """Collect a bounded white-box company story snapshot on a ``READ ONLY`` cursor."""
    cur.execute(
        """
        SELECT org_name, domain_pack, lifecycle_state,
               current_commit_seq, sim_clock, horizon_end
          FROM companies
         WHERE company_id = %s
        """,
        (company_id,),
    )
    crow = cur.fetchone()
    if crow is None:
        raise ValueError(f"Company {company_id} does not exist")
    org_name, domain_pack, lifecycle_state = str(crow[0]), str(crow[1]), str(crow[2])
    cur_seq, sim_clock, horizon_end = int(crow[3]), crow[4], crow[5]

    focus = [a.strip() for a in focus_actor_ids if a and a.strip()]

    cur.execute(
        """
        SELECT actor_id, actor_kind, display_name, role_title, is_active, timezone
          FROM actors
         WHERE company_id = %s
         ORDER BY actor_kind ASC, actor_id ASC
        """,
        (company_id,),
    )
    actors = tuple(
        {
            "actor_id": str(r[0]),
            "actor_kind": str(r[1]),
            "display_name": str(r[2]),
            "role_title": str(r[3]),
            "is_active": bool(r[4]),
            "timezone": str(r[5]),
        }
        for r in cur.fetchall()
    )

    # 1. Anti-whitewashing: rejected/failed tool calls (action_ledger LEFT JOIN command_receipts)
    cur.execute(
        """
        SELECT COUNT(*)::int
          FROM action_ledger
         WHERE company_id = %s
           AND action_status IN ('rejected', 'failed')
           AND (%s::text[] = '{}'::text[] OR actor_id = ANY(%s::text[]))
        """,
        (company_id, focus, focus),
    )
    rej_tot_row = cur.fetchone()
    rej_total = int(rej_tot_row[0]) if rej_tot_row is not None else 0

    cur.execute(
        """
        SELECT al.at_sim_time, al.actor_id, al.tool_name, al.action_status,
               al.command_id, cr.error_code, cr.result_json->>'message'
          FROM action_ledger al
          LEFT JOIN command_receipts cr
            ON cr.company_id = al.company_id AND cr.command_id = al.command_id
         WHERE al.company_id = %s
           AND al.action_status IN ('rejected', 'failed')
           AND (%s::text[] = '{}'::text[] OR al.actor_id = ANY(%s::text[]))
         ORDER BY al.at_sim_time DESC, al.action_id DESC
         LIMIT %s
        """,
        (company_id, focus, focus, max_events),
    )
    rejected_actions = tuple(
        {
            "at_sim_time": r[0].isoformat(),
            "actor_id": str(r[1]),
            "tool_name": str(r[2]),
            "status": str(r[3]),
            "command_id": str(r[4]),
            "error_code": str(r[5] or ""),
            "message": str(r[6] or ""),
        }
        for r in cur.fetchall()
    )

    # 2. Missed queue events (excluding departed-actor suppressions) + missed obligations
    cur.execute(
        """
        SELECT scheduled_time, phase, event_kind, actor_id, dedup_token, payload_json
          FROM sim_event_queue
         WHERE company_id = %s
           AND status = 'missed'
           AND NOT COALESCE((payload_json->>'suppressed_by_departure')::boolean, FALSE)
           AND (%s::text[] = '{}'::text[] OR actor_id = ANY(%s::text[]))
         ORDER BY scheduled_time DESC, reserved_seq DESC
         LIMIT %s
        """,
        (company_id, focus, focus, max_events),
    )
    missed_events = tuple(
        {
            "scheduled_time": r[0].isoformat(),
            "phase": int(r[1]),
            "event_kind": str(r[2]),
            "actor_id": str(r[3] or ""),
            "dedup_token": str(r[4]),
            "summary": str((r[5] or {}).get("summary") or "") if isinstance(r[5], dict) else "",
        }
        for r in cur.fetchall()
    )

    cur.execute(
        """
        SELECT obligation_id, owner_id, requester_id, source_entity_id, due_at, required_artifact
          FROM obligations
         WHERE company_id = %s
           AND state = 'missed'
           AND (%s::text[] = '{}'::text[] OR owner_id = ANY(%s::text[]))
         ORDER BY due_at DESC NULLS LAST, obligation_id ASC
         LIMIT %s
        """,
        (company_id, focus, focus, max_events),
    )
    missed_obligations = tuple(
        {
            "obligation_id": str(r[0]),
            "owner_id": str(r[1]),
            "requester_id": str(r[2] or ""),
            "source_entity_id": str(r[3] or ""),
            "due_at": r[4].isoformat() if r[4] is not None else "",
            "required_artifact": str(r[5] or ""),
        }
        for r in cur.fetchall()
    )

    # 3. Causal event timeline (strictly sliced by max_events + optional focus_actor_ids)
    cur.execute(
        """
        SELECT COUNT(*)::int FROM events
         WHERE company_id = %s
           AND (%s::text[] = '{}'::text[] OR actor_id = ANY(%s::text[]))
        """,
        (company_id, focus, focus),
    )
    ev_tot_row = cur.fetchone()
    events_total = int(ev_tot_row[0]) if ev_tot_row is not None else 0

    cur.execute(
        """
        SELECT commit_seq, occurred_at, actor_id, event_type, origin_kind, entity_refs, payload_json
          FROM events
         WHERE company_id = %s
           AND (%s::text[] = '{}'::text[] OR actor_id = ANY(%s::text[]))
         ORDER BY commit_seq ASC, event_ordinal ASC
         LIMIT %s
        """,
        (company_id, focus, focus, max_events),
    )
    events = tuple(
        {
            "commit_seq": int(r[0]),
            "occurred_at": r[1].isoformat(),
            "actor_id": str(r[2]),
            "event_type": str(r[3]),
            "origin_kind": str(r[4]),
            "entity_refs": list(r[5] or ()),
            "payload": dict(r[6]) if isinstance(r[6], dict) else {},
        }
        for r in cur.fetchall()
    )

    # 4. Bounded entity versions (up to max_entities distinct entities, multi-version prioritized)
    cur.execute(
        "SELECT COUNT(DISTINCT entity_id)::int FROM entity_versions WHERE company_id = %s",
        (company_id,),
    )
    de_row = cur.fetchone()
    distinct_entities_total = int(de_row[0]) if de_row is not None else 0

    cur.execute(
        """
        WITH ranked_eids AS (
            SELECT entity_id, MAX(version) AS max_ver, MAX(commit_seq) AS max_seq
              FROM entity_versions
             WHERE company_id = %s
               AND (%s::text[] = '{}'::text[] OR actor_id = ANY(%s::text[]))
             GROUP BY entity_id
             ORDER BY (MAX(version) >= 2) DESC, MAX(commit_seq) DESC, entity_id ASC
             LIMIT %s
        )
        SELECT ev.entity_id, ev.version, ev.entity_type, ev.title,
               left(ev.body_text, 4000), ev.actor_id, ev.commit_seq,
               ev.available_at, ev.is_deleted
          FROM entity_versions ev
          JOIN ranked_eids re ON re.entity_id = ev.entity_id
         WHERE ev.company_id = %s
         ORDER BY ev.entity_id ASC, ev.version ASC
        """,
        (company_id, focus, focus, max_entities, company_id),
    )
    entity_versions = tuple(
        {
            "entity_id": str(r[0]),
            "version": int(r[1]),
            "entity_type": str(r[2]),
            "title": str(r[3]),
            "body_preview": str(r[4]),
            "actor_id": str(r[5]),
            "commit_seq": int(r[6]),
            "available_at": r[7].isoformat(),
            "is_deleted": bool(r[8]),
        }
        for r in cur.fetchall()
    )

    cur.execute(
        """
        SELECT COUNT(*)::int,
               COUNT(*) FILTER (WHERE invalidated_at_seq IS NULL)::int,
               COUNT(*) FILTER (WHERE invalidated_at_seq IS NOT NULL)::int
          FROM actor_memories
         WHERE company_id = %s
        """,
        (company_id,),
    )
    mrow = cur.fetchone()
    memories_summary = {
        "total": int(mrow[0]) if mrow else 0,
        "active": int(mrow[1]) if mrow else 0,
        "invalidated": int(mrow[2]) if mrow else 0,
    }

    structural, rlvr, raw_flags = _compute_layer13_pathological_flags(
        cur, company_id=company_id, lifecycle_state=lifecycle_state
    )
    return StorySnapshot(
        company_id=company_id,
        org_name=org_name,
        domain_pack=domain_pack,
        lifecycle_state=lifecycle_state,
        current_commit_seq=cur_seq,
        sim_clock=sim_clock,
        horizon_end=horizon_end,
        actors=actors,
        rejected_actions=rejected_actions,
        rejected_actions_total=rej_total,
        missed_events=missed_events,
        missed_obligations=missed_obligations,
        events=events,
        events_total=events_total,
        entity_versions=entity_versions,
        distinct_entities_total=distinct_entities_total,
        memories_summary=memories_summary,
        structural_counts=structural,
        rlvr_counts=rlvr,
        raw_flags=raw_flags,
    )


def fetch_dual_actor_visibility_diff_cur(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_a: str,
    actor_b: str,
    snapshot_seq: int,
    as_of: datetime,
    display_limit: int = 40,
) -> dict[str, Any]:
    """Compute exact full-set dual-actor visibility diff isomorphic to ``observe()`` (P1-4).

    Never applies ``LIMIT max_entities`` before set subtraction (eliminates truncation-induced
    false exclusive records) and skips ``body_text`` so large companies stay lightweight.
    """
    frontier = readonly.fetch_company_frontier_state(cur, company_id=company_id, as_of=as_of)
    is_live = frontier is not None and snapshot_seq >= frontier[0] and not frontier[1]
    if is_live:
        toks_a = set(
            readonly.fetch_live_principal_tokens(cur, company_id=company_id, principal_id=actor_a)
        )
        toks_b = set(
            readonly.fetch_live_principal_tokens(cur, company_id=company_id, principal_id=actor_b)
        )
    else:
        toks_a = set(
            readonly.fetch_historical_principal_tokens(
                cur,
                company_id=company_id,
                principal_id=actor_a,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
            )
        )
        toks_b = set(
            readonly.fetch_historical_principal_tokens(
                cur,
                company_id=company_id,
                principal_id=actor_b,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
            )
        )

    union_toks = sorted(toks_a | toks_b)
    map_a: dict[str, str] = {}
    map_b: dict[str, str] = {}
    if union_toks:
        if is_live:
            cur.execute(
                """
                SELECT ev.entity_id, ev.version, ev.title, ev.acl_tokens
                  FROM entity_versions ev
                 WHERE ev.company_id = %s
                   AND ev.superseded_seq IS NULL
                   AND ev.is_deleted = FALSE
                   AND ev.available_at <= %s
                   AND ev.acl_tokens && %s::int4[]
                 ORDER BY ev.entity_id ASC
                """,
                (company_id, as_of, union_toks),
            )
        else:
            cur.execute(
                """
                SELECT ev.entity_id, ev.version, ev.title, ev.acl_tokens
                  FROM entity_versions ev
                 WHERE ev.company_id = %s
                   AND ev.commit_seq <= %s
                   AND ev.available_at <= %s
                   AND (
                       ev.superseded_seq IS NULL
                       OR ev.superseded_seq > %s
                       OR ev.superseded_available_at > %s
                   )
                   AND ev.is_deleted = FALSE
                   AND ev.acl_tokens && %s::int4[]
                 ORDER BY ev.entity_id ASC
                """,
                (company_id, snapshot_seq, as_of, snapshot_seq, as_of, union_toks),
            )
        for eid_raw, ver_raw, title_raw, acl_raw in cur.fetchall():
            eid = str(eid_raw)
            lbl = f"v{int(ver_raw)} ({title_raw})"
            ent_toks = {int(t) for t in (acl_raw or ())}
            if ent_toks & toks_a:
                map_a[eid] = lbl
            if ent_toks & toks_b:
                map_b[eid] = lbl

    only_a = sorted(set(map_a) - set(map_b))
    only_b = sorted(set(map_b) - set(map_a))
    shared_count = len(set(map_a) & set(map_b))
    cap = max(1, display_limit)
    return {
        "actor_a": actor_a,
        "actor_b": actor_b,
        "count_a": len(map_a),
        "count_b": len(map_b),
        "shared_count": shared_count,
        "only_a": [(eid, map_a[eid]) for eid in only_a[:cap]],
        "only_b": [(eid, map_b[eid]) for eid in only_b[:cap]],
        "only_a_total": len(only_a),
        "only_b_total": len(only_b),
    }


__all__ = [
    "StoryPathologyReading",
    "StorySnapshot",
    "fetch_dual_actor_visibility_diff_cur",
    "fetch_story_snapshot_cur",
]
