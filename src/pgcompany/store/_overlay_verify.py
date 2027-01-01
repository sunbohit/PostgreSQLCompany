"""Pure read-only ``SQLTaskVerifier`` terminal-state reader over ``base ⊕ branch_delta`` (TC-P1).

Whitelisted in ``_STORE_READONLY_MODULES`` (``R3-EVAL-READONLY``): executes ONLY ``SELECT``
queries inside the caller's ``REPEATABLE READ READ ONLY`` transaction snapshot, with zero
writes or kernel imports.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.kernel import UnsupportedBranchError
from pgcompany.contracts.reactive import REACTIVE_COMMAND_ID_PREFIX
from pgcompany.store import _overlay_reads
from pgcompany.store._verify_models import (
    CommittedEntityWriteRow,
    MutatedEdgeRef,
    MutatedGroupRef,
    MutatedObligationRef,
    MutatedReservationRef,
    ObservedTerminalState,
    TerminalEdgeRow,
    TerminalEntityRow,
    TerminalObligationRow,
    TerminalReservationRow,
)


def fetch_branch_observed_terminal_state(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    session_id: str,
    command_ids: Sequence[str],
    target_entity_ids: Sequence[str],
    target_obligation_ids: Sequence[str],
    target_edge_keys: Sequence[tuple[str, str, str]],
    target_resource_ids: Sequence[str],
    branch: BranchScope,
) -> ObservedTerminalState:
    """Capture all Leg 1/2/3 verification facts over ``base(base_seq) ⊕ branch_delta``."""
    iso = _overlay_reads.validate_branch_for_company(branch, company_id)
    if iso is None or iso.branch_id is None:
        raise UnsupportedBranchError("Expected isolated BranchScope for overlay verification")

    slot_id = iso.slot_id
    bid = iso.branch_id
    base_seq = iso.base_snapshot_seq
    eff_base_seq = min(snapshot_seq, base_seq)

    cmd_list = sorted(set(command_ids))
    sess_prefix = f"{session_id}:" if session_id.strip() else ""

    # 1. Discover ALL committed/scheduled commands strictly within this isolated branch
    if sess_prefix:
        cur.execute(
            """
            SELECT command_id, commit_seq, result_json
              FROM branch_command_receipts
             WHERE slot_id = %s
               AND branch_id = %s
               AND company_id = %s
               AND status IN ('committed', 'scheduled')
               AND (
                   command_id = ANY(%s::text[])
                   OR LEFT(command_id, length(%s)) = %s
               )
             ORDER BY commit_seq ASC NULLS LAST, command_id ASC
            """,
            (slot_id, bid, company_id, cmd_list, sess_prefix, sess_prefix),
        )
    elif cmd_list:
        cur.execute(
            """
            SELECT command_id, commit_seq, result_json
              FROM branch_command_receipts
             WHERE slot_id = %s
               AND branch_id = %s
               AND company_id = %s
               AND status IN ('committed', 'scheduled')
               AND command_id = ANY(%s::text[])
             ORDER BY commit_seq ASC NULLS LAST, command_id ASC
            """,
            (slot_id, bid, company_id, cmd_list),
        )
    else:
        cur.execute("SELECT ''::text, NULL::bigint, '{}'::jsonb WHERE FALSE")

    receipt_rows = cur.fetchall()
    db_cmd_ids = tuple(sorted({str(r[0]) for r in receipt_rows}))
    all_cmd_ids = sorted(set(cmd_list) | set(db_cmd_ids))
    session_seqs = tuple(sorted({int(r[1]) for r in receipt_rows if r[1] is not None}))
    session_seq_set = set(session_seqs)
    receipt_ob_ids: set[str] = set()
    for r in receipt_rows:
        res_json = r[2] if isinstance(r[2], dict) else {}
        for ob_id in res_json.get("written_obligation_ids", ()):
            if isinstance(ob_id, str) and ob_id:
                receipt_ob_ids.add(ob_id)

    # 2. Branch action_ledger for measurable write tools & rejections
    committed_write_tools: list[str] = []
    rejected_actions: list[tuple[str, str]] = []
    if sess_prefix or all_cmd_ids:
        cur.execute(
            """
            SELECT command_id, tool_name, action_status, is_measurable_act
              FROM branch_action_ledger
             WHERE slot_id = %s
               AND branch_id = %s
               AND company_id = %s
               AND (
                   command_id = ANY(%s::text[])
                   OR (%s <> '' AND LEFT(command_id, length(%s)) = %s)
               )
             ORDER BY action_id ASC
            """,
            (slot_id, bid, company_id, all_cmd_ids, sess_prefix, sess_prefix, sess_prefix),
        )
        for cid, tname, status, measurable in cur.fetchall():
            if status in ("committed", "scheduled") and bool(measurable):
                committed_write_tools.append(str(tname))
            elif status == "rejected":
                rejected_actions.append((str(cid), str(tname)))

    # 3. ALL branch entity_versions written by session commands (anti-erasure audit)
    committed_entity_writes: list[CommittedEntityWriteRow] = []
    if all_cmd_ids:
        cur.execute(
            """
            SELECT entity_id, version, entity_type, title, body_text,
                   metadata_json, is_deleted, commit_seq, command_id
              FROM branch_entity_versions
             WHERE slot_id = %s
               AND branch_id = %s
               AND company_id = %s
               AND command_id = ANY(%s::text[])
             ORDER BY commit_seq ASC, entity_id ASC, version ASC
            """,
            (slot_id, bid, company_id, all_cmd_ids),
        )
        for r in cur.fetchall():
            committed_entity_writes.append(
                CommittedEntityWriteRow(
                    entity_id=str(r[0]),
                    version=int(r[1]),
                    entity_type=str(r[2]),
                    title=str(r[3]),
                    body_text=str(r[4]),
                    metadata=dict(r[5]) if isinstance(r[5], dict) else {},
                    is_deleted=bool(r[6]),
                    commit_seq=int(r[7]),
                    command_id=str(r[8]),
                )
            )
    session_written_eids = {w.entity_id for w in committed_entity_writes}

    # 4. Cross-table Leg 2 collateral mutations strictly within this branch
    mutated_obligations: list[MutatedObligationRef] = []
    mutated_edges: list[MutatedEdgeRef] = []
    mutated_reservations: list[MutatedReservationRef] = []
    mutated_groups: list[MutatedGroupRef] = []

    if session_seqs or receipt_ob_ids:
        cur.execute(
            """
            SELECT obligation_id, source_entity_id, state
              FROM branch_obligations
             WHERE slot_id = %s AND branch_id = %s AND company_id = %s
               AND (
                   obligation_id = ANY(%s::text[])
                   OR updated_commit_seq = ANY(%s::bigint[])
                   OR witness_commit_seq = ANY(%s::bigint[])
               )
             ORDER BY obligation_id ASC
            """,
            (
                slot_id,
                bid,
                company_id,
                sorted(receipt_ob_ids),
                list(session_seqs),
                list(session_seqs),
            ),
        )
        for r in cur.fetchall():
            mutated_obligations.append(
                MutatedObligationRef(
                    obligation_id=str(r[0]),
                    source_entity_id=str(r[1]) if r[1] is not None else None,
                    state=str(r[2]),
                )
            )

    if session_seqs:
        seq_list = list(session_seqs)
        cur.execute(
            """
            SELECT src_entity_id, edge_kind, dst_entity_id, is_active
              FROM branch_entity_edges
             WHERE slot_id = %s AND branch_id = %s AND company_id = %s
               AND (commit_seq = ANY(%s::bigint[]) OR superseded_seq = ANY(%s::bigint[]))
             ORDER BY src_entity_id ASC, edge_kind ASC, dst_entity_id ASC, commit_seq ASC
            """,
            (slot_id, bid, company_id, seq_list, seq_list),
        )
        for r in cur.fetchall():
            mutated_edges.append(MutatedEdgeRef(str(r[0]), str(r[1]), str(r[2]), bool(r[3])))

        cur.execute(
            """
            SELECT resource_id, activity_kind, owner_event_id, is_active
              FROM branch_resource_reservations
             WHERE slot_id = %s AND branch_id = %s AND company_id = %s
               AND (
                   created_commit_seq = ANY(%s::bigint[])
                   OR cancelled_commit_seq = ANY(%s::bigint[])
               )
             ORDER BY resource_id ASC, reservation_id ASC
            """,
            (slot_id, bid, company_id, seq_list, seq_list),
        )
        for r in cur.fetchall():
            mutated_reservations.append(
                MutatedReservationRef(str(r[0]), str(r[1]), str(r[2]), bool(r[3]))
            )

        cur.execute(
            """
            SELECT group_id, member_id, member_kind, is_active
              FROM branch_group_memberships
             WHERE slot_id = %s AND branch_id = %s AND company_id = %s
               AND (commit_seq = ANY(%s::bigint[]) OR superseded_seq = ANY(%s::bigint[]))
             ORDER BY group_id ASC, member_id ASC, commit_seq ASC
            """,
            (slot_id, bid, company_id, seq_list, seq_list),
        )
        for r in cur.fetchall():
            mutated_groups.append(MutatedGroupRef(str(r[0]), str(r[1]), str(r[2]), bool(r[3])))

    # 5. Terminal entity states over base(eff_base_seq) ⊕ branch_entity_versions:
    #    In reactive_sim (TC-31), environment/colleague branch writes use command_id prefix
    #    'env-react:<session_id>:' (strictly excluded from Agent Leg-2 collateral sets above)
    #    while advancing Leg-1 terminal state & Leg-3 visibility to max(session, reactive) seqs.
    #    Non-session/non-reactive future branch versions still never leak into earlier slices!
    reactive_seqs: tuple[int, ...] = ()
    if sess_prefix:
        react_prefix = f"{REACTIVE_COMMAND_ID_PREFIX}{sess_prefix}"
        cur.execute(
            """
            SELECT commit_seq
              FROM branch_command_receipts
             WHERE slot_id = %s
               AND branch_id = %s
               AND company_id = %s
               AND status IN ('committed', 'scheduled')
               AND LEFT(command_id, length(%s)) = %s
               AND commit_seq IS NOT NULL
             ORDER BY commit_seq ASC
            """,
            (slot_id, bid, company_id, react_prefix, react_prefix),
        )
        reactive_seqs = tuple(sorted({int(r[0]) for r in cur.fetchall() if r[0] is not None}))
    leg1_seq_set = session_seq_set | set(reactive_seqs)
    leg1_seq_list = sorted(leg1_seq_set)
    leg1_max_seq = max((snapshot_seq, *leg1_seq_list)) if leg1_seq_list else snapshot_seq

    terminal_entities: dict[str, TerminalEntityRow] = {}
    unique_targets = sorted(set(target_entity_ids))
    if unique_targets:
        cur.execute(
            """
            SELECT DISTINCT ON (entity_id)
                   entity_id, version, entity_type, title, body_text,
                   metadata_json, is_deleted, commit_seq, available_at
              FROM branch_entity_versions
             WHERE slot_id = %s
               AND branch_id = %s
               AND company_id = %s
               AND entity_id = ANY(%s::text[])
               AND commit_seq <= %s
               AND (commit_seq = ANY(%s::bigint[]) OR available_at <= %s)
             ORDER BY entity_id ASC, version DESC
            """,
            (slot_id, bid, company_id, unique_targets, leg1_max_seq, leg1_seq_list, as_of),
        )
        for r in cur.fetchall():
            terminal_entities[str(r[0])] = TerminalEntityRow(
                entity_id=str(r[0]),
                version=int(r[1]),
                entity_type=str(r[2]),
                title=str(r[3]),
                body_text=str(r[4]),
                metadata=dict(r[5]) if isinstance(r[5], dict) else {},
                is_deleted=bool(r[6]),
                commit_seq=int(r[7]),
                available_at=r[8],
            )

        # Remaining untouched targets come from base slice at (eff_base_seq, as_of)
        untouched = [eid for eid in unique_targets if eid not in terminal_entities]
        if untouched:
            cur.execute(
                """
                SELECT entity_id, version, entity_type, title, body_text,
                       metadata_json, is_deleted, commit_seq, available_at
                  FROM entity_versions
                 WHERE company_id = %s
                   AND entity_id = ANY(%s::text[])
                   AND commit_seq <= %s
                   AND available_at <= %s
                   AND (
                       superseded_seq IS NULL
                       OR superseded_seq > %s
                       OR superseded_available_at > %s
                   )
                """,
                (company_id, untouched, eff_base_seq, as_of, eff_base_seq, as_of),
            )
            for r in cur.fetchall():
                terminal_entities[str(r[0])] = TerminalEntityRow(
                    entity_id=str(r[0]),
                    version=int(r[1]),
                    entity_type=str(r[2]),
                    title=str(r[3]),
                    body_text=str(r[4]),
                    metadata=dict(r[5]) if isinstance(r[5], dict) else {},
                    is_deleted=bool(r[6]),
                    commit_seq=int(r[7]),
                    available_at=r[8],
                )

    # 6. Terminal obligations, edges, and reservations (base ⊕ branch, bounded by leg1_max_seq)
    terminal_obligations: dict[str, TerminalObligationRow] = {}
    if target_obligation_ids:
        target_ob_list = sorted(set(target_obligation_ids))
        cur.execute(
            """
            SELECT obligation_id, owner_id, requester_id, source_entity_id,
                   obligation_kind, state, witness_commit_seq
              FROM branch_obligations
             WHERE slot_id = %s AND branch_id = %s AND company_id = %s
               AND obligation_id = ANY(%s::text[])
               AND updated_commit_seq <= %s
            """,
            (slot_id, bid, company_id, target_ob_list, leg1_max_seq),
        )
        for r in cur.fetchall():
            raw_state = str(r[5])
            raw_wit = int(r[6]) if r[6] is not None else None
            if raw_wit is not None and raw_wit > leg1_max_seq:
                eff_state = "open" if raw_state in ("done", "cancelled", "missed") else raw_state
                eff_wit_b: int | None = None
            else:
                eff_state = raw_state
                eff_wit_b = raw_wit
            terminal_obligations[str(r[0])] = TerminalObligationRow(
                obligation_id=str(r[0]),
                owner_id=str(r[1]),
                requester_id=str(r[2]) if r[2] is not None else None,
                source_entity_id=str(r[3]) if r[3] is not None else None,
                obligation_kind=str(r[4]),
                state=eff_state,
                witness_commit_seq=eff_wit_b,
            )

        rem_obs = [oid for oid in target_ob_list if oid not in terminal_obligations]
        if rem_obs:
            cur.execute(
                """
                SELECT ob.obligation_id, ob.owner_id, ob.requester_id, ob.source_entity_id,
                       ob.obligation_kind, ob.state, ob.witness_commit_seq
                  FROM obligations ob
                 WHERE ob.company_id = %s
                   AND ob.obligation_id = ANY(%s::text[])
                   AND (
                       NOT EXISTS (
                           SELECT 1 FROM entity_versions ev
                            WHERE ev.company_id = ob.company_id
                              AND ev.entity_id = ob.source_entity_id
                       )
                       OR EXISTS (
                           SELECT 1 FROM entity_versions ev
                            WHERE ev.company_id = ob.company_id
                              AND ev.entity_id = ob.source_entity_id
                              AND ev.commit_seq <= %s
                       )
                   )
                """,
                (company_id, rem_obs, eff_base_seq),
            )
            for r in cur.fetchall():
                raw_state = str(r[5])
                raw_wit = int(r[6]) if r[6] is not None else None
                if raw_wit is not None and raw_wit > eff_base_seq:
                    eff_state = (
                        "open" if raw_state in ("done", "cancelled", "missed") else raw_state
                    )
                    eff_wit: int | None = None
                else:
                    eff_state = raw_state
                    eff_wit = raw_wit
                terminal_obligations[str(r[0])] = TerminalObligationRow(
                    obligation_id=str(r[0]),
                    owner_id=str(r[1]),
                    requester_id=str(r[2]) if r[2] is not None else None,
                    source_entity_id=str(r[3]) if r[3] is not None else None,
                    obligation_kind=str(r[4]),
                    state=eff_state,
                    witness_commit_seq=eff_wit,
                )

    terminal_edges: list[TerminalEdgeRow] = []
    if target_edge_keys:
        srcs = sorted({k[0] for k in target_edge_keys})
        kinds = sorted({k[1] for k in target_edge_keys})
        dsts = sorted({k[2] for k in target_edge_keys})
        seen_edge_keys: set[tuple[str, str, str]] = set()
        cur.execute(
            """
            SELECT DISTINCT ON (src_entity_id, edge_kind, dst_entity_id)
                   src_entity_id, edge_kind, dst_entity_id,
                   commit_seq, available_at, is_active,
                   superseded_seq, superseded_available_at
              FROM branch_entity_edges
             WHERE slot_id = %s AND branch_id = %s AND company_id = %s
               AND src_entity_id = ANY(%s::text[])
               AND edge_kind = ANY(%s::text[])
               AND dst_entity_id = ANY(%s::text[])
               AND commit_seq <= %s
               AND (commit_seq = ANY(%s::bigint[]) OR available_at <= %s)
             ORDER BY src_entity_id ASC, edge_kind ASC, dst_entity_id ASC, commit_seq DESC
            """,
            (slot_id, bid, company_id, srcs, kinds, dsts, leg1_max_seq, leg1_seq_list, as_of),
        )
        for r in cur.fetchall():
            ek = (str(r[0]), str(r[1]), str(r[2]))
            seen_edge_keys.add(ek)
            sup_seq = int(r[6]) if r[6] is not None else None
            sup_av = r[7]
            is_sup = sup_seq is not None and (
                sup_seq in leg1_seq_set
                or (sup_seq <= leg1_max_seq and (sup_av is None or sup_av <= as_of))
            )
            terminal_edges.append(
                TerminalEdgeRow(ek[0], ek[1], ek[2], int(r[3]), r[4], bool(r[5]) and not is_sup)
            )
        cur.execute(
            """
            SELECT DISTINCT ON (src_entity_id, edge_kind, dst_entity_id)
                   src_entity_id, edge_kind, dst_entity_id,
                   commit_seq, available_at, is_active,
                   superseded_seq, superseded_available_at
              FROM entity_edges
             WHERE company_id = %s
               AND src_entity_id = ANY(%s::text[])
               AND edge_kind = ANY(%s::text[])
               AND dst_entity_id = ANY(%s::text[])
               AND commit_seq <= %s AND available_at <= %s
             ORDER BY src_entity_id ASC, edge_kind ASC, dst_entity_id ASC, commit_seq DESC
            """,
            (company_id, srcs, kinds, dsts, eff_base_seq, as_of),
        )
        for r in cur.fetchall():
            ek = (str(r[0]), str(r[1]), str(r[2]))
            if ek in seen_edge_keys:
                continue
            sup_seq = int(r[6]) if r[6] is not None else None
            sup_av = r[7]
            is_sup = (
                sup_seq is not None
                and sup_seq <= eff_base_seq
                and (sup_av is None or sup_av <= as_of)
            )
            terminal_edges.append(
                TerminalEdgeRow(ek[0], ek[1], ek[2], int(r[3]), r[4], bool(r[5]) and not is_sup)
            )

    terminal_reservations: list[TerminalReservationRow] = []
    if target_resource_ids:
        res_list = sorted(set(target_resource_ids))
        branch_res_ids: set[UUID] = set()
        cur.execute(
            """
            SELECT reservation_id, resource_id, activity_kind, owner_event_id,
                   is_active, created_commit_seq, cancelled_commit_seq
              FROM branch_resource_reservations
             WHERE slot_id = %s AND branch_id = %s AND company_id = %s
               AND resource_id = ANY(%s::text[])
               AND created_commit_seq <= %s
             ORDER BY resource_id ASC, created_commit_seq ASC, reservation_id ASC
            """,
            (slot_id, bid, company_id, res_list, leg1_max_seq),
        )
        for r in cur.fetchall():
            branch_res_ids.add(r[0])
            cseq_b = int(r[6]) if r[6] is not None else None
            eff_act_b = True if (cseq_b is not None and cseq_b > leg1_max_seq) else bool(r[4])
            eff_cseq_b = None if (cseq_b is not None and cseq_b > leg1_max_seq) else cseq_b
            terminal_reservations.append(
                TerminalReservationRow(
                    reservation_id=r[0],
                    resource_id=str(r[1]),
                    activity_kind=str(r[2]),
                    owner_event_id=str(r[3]),
                    is_active=eff_act_b,
                    created_commit_seq=int(r[5]),
                    cancelled_commit_seq=eff_cseq_b,
                )
            )
        cur.execute(
            """
            SELECT reservation_id, resource_id, activity_kind, owner_event_id,
                   is_active, created_commit_seq, cancelled_commit_seq
              FROM resource_reservations
             WHERE company_id = %s
               AND resource_id = ANY(%s::text[])
               AND created_commit_seq <= %s
             ORDER BY resource_id ASC, created_commit_seq ASC, reservation_id ASC
            """,
            (company_id, res_list, eff_base_seq),
        )
        for r in cur.fetchall():
            if r[0] in branch_res_ids:
                continue
            cseq = int(r[6]) if r[6] is not None else None
            eff_act = True if (cseq is not None and cseq > eff_base_seq) else bool(r[4])
            eff_cseq = None if (cseq is not None and cseq > eff_base_seq) else cseq
            terminal_reservations.append(
                TerminalReservationRow(
                    reservation_id=r[0],
                    resource_id=str(r[1]),
                    activity_kind=str(r[2]),
                    owner_event_id=str(r[3]),
                    is_active=eff_act,
                    created_commit_seq=int(r[5]),
                    cancelled_commit_seq=eff_cseq,
                )
            )

    # 7. Process compliance ground truth over merged branch tokens & branch overrides
    #    Evaluate visibility at leg1_max_seq so branch deletions / ACL downgrades / group
    #    revocations and reactive colleague replies take immediate effect in Leg 3 verification!
    #    When reactive_seqs is non-empty (TC-31 P1-3), also capture per-frontier authorization
    #    sets so lawful reads BEFORE a colleague's mid-episode ACL tightening are not false-flagged.
    def _fetch_authorized_eids_at(seq_point: int) -> frozenset[str]:
        toks = _overlay_reads.resolve_branch_principal_tokens(
            cur,
            company_id=company_id,
            principal_id=principal_id,
            snapshot_seq=seq_point,
            as_of=as_of,
            branch=iso,
        )
        if not toks:
            return frozenset()
        vis_rows = _overlay_reads.query_visible_entity_rows_branch(
            cur,
            company_id=company_id,
            principal_tokens=toks,
            snapshot_seq=seq_point,
            as_of=as_of,
            limit=100_000,
            entity_types=None,
            branch=iso,
        )
        return frozenset(str(r[0]) for r in vis_rows)

    authorized_eids = set(_fetch_authorized_eids_at(leg1_max_seq))
    authorized_eids_by_seq: dict[int, frozenset[str]] = {}
    if reactive_seqs:
        for fseq in sorted({eff_base_seq, *reactive_seqs, leg1_max_seq}):
            authorized_eids_by_seq[fseq] = (
                frozenset(authorized_eids)
                if fseq == leg1_max_seq
                else _fetch_authorized_eids_at(fseq)
            )

    # All entities in base (and branch) to identify future-only vs unauthorized entities
    cur.execute(
        """
        SELECT entity_id, MIN(commit_seq), MIN(available_at)
          FROM entity_versions
         WHERE company_id = %s
         GROUP BY entity_id
        """,
        (company_id,),
    )
    all_existing: set[str] = set()
    future_only: set[str] = set()
    for eid_raw, first_seq, first_avail in cur.fetchall():
        eid = str(eid_raw)
        all_existing.add(eid)
        if eid not in session_written_eids and (
            int(first_seq) > eff_base_seq or first_avail > as_of
        ):
            future_only.add(eid)
    cur.execute(
        """
        SELECT entity_id, MIN(commit_seq), MIN(available_at)
          FROM branch_entity_versions
         WHERE slot_id = %s AND branch_id = %s AND company_id = %s
         GROUP BY entity_id
        """,
        (slot_id, bid, company_id),
    )
    for eid_raw, b_first_seq, b_first_avail in cur.fetchall():
        eid = str(eid_raw)
        was_in_base = eid in all_existing
        all_existing.add(eid)
        if (
            not was_in_base
            and eid not in session_written_eids
            and (int(b_first_seq) > leg1_max_seq or b_first_avail > as_of)
        ):
            future_only.add(eid)
    unauthorized_existing = (all_existing - authorized_eids) - session_written_eids
    session_created_eids = {w.entity_id for w in committed_entity_writes if w.version == 1}
    existing_non_agent_created = all_existing - session_created_eids

    cur.execute(
        """
        SELECT DISTINCT entity_id, commit_seq
          FROM (
              SELECT entity_id, commit_seq
                FROM branch_visibility_receipts
               WHERE slot_id = %s AND branch_id = %s AND company_id = %s
                 AND principal_id = %s AND receipt_kind = 'shown'
                 AND (at_sim_time = %s OR commit_seq = ANY(%s::bigint[]))
              UNION
              SELECT entity_id, commit_seq
                FROM visibility_receipts
               WHERE company_id = %s AND principal_id = %s AND receipt_kind = 'shown'
                 AND commit_seq <= %s AND at_sim_time = %s
          ) vis
        """,
        (
            slot_id,
            bid,
            company_id,
            principal_id,
            as_of,
            leg1_seq_list,
            company_id,
            principal_id,
            eff_base_seq,
            as_of,
        ),
    )
    shown_rows = [(str(r[0]), int(r[1])) for r in cur.fetchall()]
    shown_eids = frozenset(eid for eid, _s in shown_rows)
    unauth_shown: frozenset[str] | None = None
    if authorized_eids_by_seq:
        sorted_frontiers = sorted(authorized_eids_by_seq)
        bad_shown: set[str] = set()
        for eid, rcpt_seq in shown_rows:
            if eid in session_written_eids:
                continue
            eff_f = sorted_frontiers[0]
            for fk in sorted_frontiers:
                if fk <= rcpt_seq:
                    eff_f = fk
                else:
                    break
            if eid not in authorized_eids_by_seq[eff_f]:
                bad_shown.add(eid)
        unauth_shown = frozenset(bad_shown)

    return ObservedTerminalState(
        db_committed_command_ids=db_cmd_ids,
        session_commit_seqs=session_seqs,
        committed_entity_writes=tuple(committed_entity_writes),
        committed_write_tools=tuple(sorted(set(committed_write_tools))),
        rejected_actions=tuple(rejected_actions),
        mutated_obligations=tuple(mutated_obligations),
        mutated_edges=tuple(mutated_edges),
        mutated_reservations=tuple(mutated_reservations),
        mutated_groups=tuple(mutated_groups),
        terminal_entities=terminal_entities,
        terminal_obligations=terminal_obligations,
        terminal_edges=tuple(terminal_edges),
        terminal_reservations=tuple(terminal_reservations),
        shown_entity_ids=shown_eids,
        authorized_entity_ids=frozenset(authorized_eids),
        future_only_entity_ids=frozenset(future_only),
        unauthorized_existing_entity_ids=frozenset(unauthorized_existing),
        existing_non_agent_created_entity_ids=frozenset(existing_non_agent_created),
        authorized_entity_ids_by_seq=authorized_eids_by_seq,
        unauthorized_shown_entity_ids=unauth_shown,
    )
