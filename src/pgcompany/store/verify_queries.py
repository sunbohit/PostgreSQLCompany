"""Pure read-only SQL queries for the TC-21 triple deterministic SQL Verifier & asker audit.

Whitelisted in ``_STORE_READONLY_MODULES`` (``R3-EVAL-READONLY``): executes ONLY ``SELECT``
queries inside the caller's ``REPEATABLE READ READ ONLY`` transaction snapshot, with zero
writes or kernel imports.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.store import readonly


@dataclass(frozen=True)
class CommittedEntityWriteRow:
    """Single immutable ``entity_versions`` row written by a session command (anti-erasure)."""

    entity_id: str
    version: int
    entity_type: str
    title: str
    body_text: str
    metadata: dict[str, Any]
    is_deleted: bool
    commit_seq: int
    command_id: str


@dataclass(frozen=True)
class TerminalEntityRow:
    """Terminal state of an entity evaluated by Leg 1 assertions."""

    entity_id: str
    version: int
    entity_type: str
    title: str
    body_text: str
    metadata: dict[str, Any]
    is_deleted: bool
    commit_seq: int
    available_at: datetime


@dataclass(frozen=True)
class TerminalObligationRow:
    obligation_id: str
    owner_id: str
    requester_id: str | None
    source_entity_id: str | None
    obligation_kind: str
    state: str
    witness_commit_seq: int | None


@dataclass(frozen=True)
class TerminalEdgeRow:
    src_entity_id: str
    edge_kind: str
    dst_entity_id: str
    commit_seq: int
    available_at: datetime
    is_active: bool


@dataclass(frozen=True)
class TerminalReservationRow:
    reservation_id: UUID
    resource_id: str
    activity_kind: str
    owner_event_id: str
    is_active: bool
    created_commit_seq: int
    cancelled_commit_seq: int | None


@dataclass(frozen=True)
class MutatedObligationRef:
    obligation_id: str
    source_entity_id: str | None
    state: str


@dataclass(frozen=True)
class MutatedEdgeRef:
    src_entity_id: str
    edge_kind: str
    dst_entity_id: str
    is_active: bool


@dataclass(frozen=True)
class MutatedReservationRef:
    resource_id: str
    activity_kind: str
    owner_event_id: str
    is_active: bool


@dataclass(frozen=True)
class MutatedGroupRef:
    group_id: str
    member_id: str
    member_kind: str
    is_active: bool


@dataclass(frozen=True)
class ObservedTerminalState:
    """Complete immutable DB snapshot captured in ONE ``REPEATABLE READ READ ONLY`` txn."""

    db_committed_command_ids: tuple[str, ...] = ()
    session_commit_seqs: tuple[int, ...] = ()
    committed_entity_writes: tuple[CommittedEntityWriteRow, ...] = ()
    committed_write_tools: tuple[str, ...] = ()
    rejected_actions: tuple[tuple[str, str], ...] = ()  # (command_id, tool_name)
    mutated_obligations: tuple[MutatedObligationRef, ...] = ()
    mutated_edges: tuple[MutatedEdgeRef, ...] = ()
    mutated_reservations: tuple[MutatedReservationRef, ...] = ()
    mutated_groups: tuple[MutatedGroupRef, ...] = ()
    terminal_entities: dict[str, TerminalEntityRow] = field(default_factory=dict)
    terminal_obligations: dict[str, TerminalObligationRow] = field(default_factory=dict)
    terminal_edges: tuple[TerminalEdgeRow, ...] = ()
    terminal_reservations: tuple[TerminalReservationRow, ...] = ()
    shown_entity_ids: frozenset[str] = field(default_factory=frozenset)
    authorized_entity_ids: frozenset[str] = field(default_factory=frozenset)
    future_only_entity_ids: frozenset[str] = field(default_factory=frozenset)
    unauthorized_existing_entity_ids: frozenset[str] = field(default_factory=frozenset)


def _resolve_principal_tokens(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
) -> tuple[bool, tuple[int, ...]]:
    frontier = readonly.fetch_company_frontier_state(cur, company_id=company_id, as_of=as_of)
    if frontier is None:
        return False, ()
    current_seq, has_future = frontier
    is_live = snapshot_seq >= current_seq and not has_future
    if is_live:
        return True, readonly.fetch_live_principal_tokens(
            cur, company_id=company_id, principal_id=principal_id
        )
    return False, readonly.fetch_historical_principal_tokens(
        cur,
        company_id=company_id,
        principal_id=principal_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
    )


def fetch_observed_terminal_state(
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
) -> ObservedTerminalState:
    """Capture all Leg 1/2/3 verification facts inside the caller's read-only snapshot."""
    cmd_list = sorted(set(command_ids))
    sess_prefix = f"{session_id}:" if session_id.strip() else ""

    # 1. Discover ALL committed/scheduled commands from BOTH trajectory AND exact session_id
    #    prefix (LEFT() avoids SQL LIKE wildcard matching on '_'/'%') so erasing turns from
    #    memory can never hide committed DB mutations!
    if sess_prefix:
        cur.execute(
            """
            SELECT command_id, commit_seq, result_json
              FROM command_receipts
             WHERE company_id = %s
               AND status IN ('committed', 'scheduled')
               AND (
                   command_id = ANY(%s::text[])
                   OR LEFT(command_id, length(%s)) = %s
               )
             ORDER BY commit_seq ASC NULLS LAST, command_id ASC
            """,
            (company_id, cmd_list, sess_prefix, sess_prefix),
        )
    elif cmd_list:
        cur.execute(
            """
            SELECT command_id, commit_seq, result_json
              FROM command_receipts
             WHERE company_id = %s
               AND status IN ('committed', 'scheduled')
               AND command_id = ANY(%s::text[])
             ORDER BY commit_seq ASC NULLS LAST, command_id ASC
            """,
            (company_id, cmd_list),
        )
    else:
        cur.execute("SELECT ''::text, NULL::bigint, '{}'::jsonb WHERE FALSE")

    receipt_rows = cur.fetchall()
    db_cmd_ids = tuple(sorted({str(r[0]) for r in receipt_rows}))
    all_cmd_ids = sorted(set(cmd_list) | set(db_cmd_ids))
    session_seqs = tuple(sorted({int(r[1]) for r in receipt_rows if r[1] is not None}))
    receipt_ob_ids: set[str] = set()
    for r in receipt_rows:
        res_json = r[2] if isinstance(r[2], dict) else {}
        for ob_id in res_json.get("written_obligation_ids", ()):
            if isinstance(ob_id, str) and ob_id:
                receipt_ob_ids.add(ob_id)

    # 2. Query action_ledger for measurable write tools (excluding read-only calls!) & rejections
    committed_write_tools: list[str] = []
    rejected_actions: list[tuple[str, str]] = []
    if sess_prefix or all_cmd_ids:
        cur.execute(
            """
            SELECT command_id, tool_name, action_status, is_measurable_act
              FROM action_ledger
             WHERE company_id = %s
               AND (
                   command_id = ANY(%s::text[])
                   OR (%s <> '' AND LEFT(command_id, length(%s)) = %s)
               )
             ORDER BY action_id ASC
            """,
            (company_id, all_cmd_ids, sess_prefix, sess_prefix, sess_prefix),
        )
        for cid, tname, status, measurable in cur.fetchall():
            if status in ("committed", "scheduled") and bool(measurable):
                committed_write_tools.append(str(tname))
            elif status == "rejected":
                rejected_actions.append((str(cid), str(tname)))

    # 3. Fetch ALL immutable entity_versions rows written by session commands (catches overwrite)
    committed_entity_writes: list[CommittedEntityWriteRow] = []
    if all_cmd_ids:
        cur.execute(
            """
            SELECT entity_id, version, entity_type, title, body_text,
                   metadata_json, is_deleted, commit_seq, command_id
              FROM entity_versions
             WHERE company_id = %s
               AND command_id = ANY(%s::text[])
             ORDER BY commit_seq ASC, entity_id ASC, version ASC
            """,
            (company_id, all_cmd_ids),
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

    # 4. Cross-table collateral mutations across obligations, edges, reservations, group_memberships
    mutated_obligations: list[MutatedObligationRef] = []
    mutated_edges: list[MutatedEdgeRef] = []
    mutated_reservations: list[MutatedReservationRef] = []
    mutated_groups: list[MutatedGroupRef] = []

    if session_seqs or receipt_ob_ids:
        seq_list = list(session_seqs)
        cur.execute(
            """
            SELECT obligation_id, source_entity_id, state
              FROM obligations
             WHERE company_id = %s
               AND (
                   obligation_id = ANY(%s::text[])
                   OR witness_commit_seq = ANY(%s::bigint[])
               )
             ORDER BY obligation_id ASC
            """,
            (company_id, sorted(receipt_ob_ids), seq_list),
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
              FROM entity_edges
             WHERE company_id = %s
               AND (commit_seq = ANY(%s::bigint[]) OR superseded_seq = ANY(%s::bigint[]))
             ORDER BY src_entity_id ASC, edge_kind ASC, dst_entity_id ASC, commit_seq ASC
            """,
            (company_id, seq_list, seq_list),
        )
        for r in cur.fetchall():
            mutated_edges.append(MutatedEdgeRef(str(r[0]), str(r[1]), str(r[2]), bool(r[3])))

        cur.execute(
            """
            SELECT resource_id, activity_kind, owner_event_id, is_active
              FROM resource_reservations
             WHERE company_id = %s
               AND (
                   created_commit_seq = ANY(%s::bigint[])
                   OR cancelled_commit_seq = ANY(%s::bigint[])
               )
             ORDER BY resource_id ASC, reservation_id ASC
            """,
            (company_id, seq_list, seq_list),
        )
        for r in cur.fetchall():
            mutated_reservations.append(
                MutatedReservationRef(str(r[0]), str(r[1]), str(r[2]), bool(r[3]))
            )

        cur.execute(
            """
            SELECT group_id, member_id, member_kind, is_active
              FROM group_memberships
             WHERE company_id = %s
               AND (commit_seq = ANY(%s::bigint[]) OR superseded_seq = ANY(%s::bigint[]))
             ORDER BY group_id ASC, member_id ASC, commit_seq ASC
            """,
            (company_id, seq_list, seq_list),
        )
        for r in cur.fetchall():
            mutated_groups.append(MutatedGroupRef(str(r[0]), str(r[1]), str(r[2]), bool(r[3])))

    # 5. Terminal entity states:
    #    - For entities written by the session, take latest row up to max(session_seqs)
    #      (including is_deleted=TRUE so expected_entity_deleted works cleanly).
    #    - For untouched entities, evaluate at the exact bitemporal anchor (snapshot_seq, as_of)
    #      so pre-existing future commits (e.g. seq=12 on a seq=10 QA anchor) never bleed in!
    terminal_entities: dict[str, TerminalEntityRow] = {}
    unique_targets = sorted(set(target_entity_ids))
    if unique_targets:
        written_targets = [eid for eid in unique_targets if eid in session_written_eids]
        untouched_targets = [eid for eid in unique_targets if eid not in session_written_eids]
        max_sess_seq = max(session_seqs) if session_seqs else snapshot_seq

        if written_targets:
            cur.execute(
                """
                SELECT DISTINCT ON (entity_id)
                       entity_id, version, entity_type, title, body_text,
                       metadata_json, is_deleted, commit_seq, available_at
                  FROM entity_versions
                 WHERE company_id = %s
                   AND entity_id = ANY(%s::text[])
                   AND commit_seq <= %s
                 ORDER BY entity_id ASC, version DESC
                """,
                (company_id, written_targets, max_sess_seq),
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

        if untouched_targets:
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
                (company_id, untouched_targets, snapshot_seq, as_of, snapshot_seq, as_of),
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

    # 6. Terminal obligations, edges, and reservations
    terminal_obligations: dict[str, TerminalObligationRow] = {}
    if target_obligation_ids:
        cur.execute(
            """
            SELECT obligation_id, owner_id, requester_id, source_entity_id,
                   obligation_kind, state, witness_commit_seq
              FROM obligations
             WHERE company_id = %s
               AND obligation_id = ANY(%s::text[])
            """,
            (company_id, sorted(set(target_obligation_ids))),
        )
        for r in cur.fetchall():
            terminal_obligations[str(r[0])] = TerminalObligationRow(
                obligation_id=str(r[0]),
                owner_id=str(r[1]),
                requester_id=str(r[2]) if r[2] is not None else None,
                source_entity_id=str(r[3]) if r[3] is not None else None,
                obligation_kind=str(r[4]),
                state=str(r[5]),
                witness_commit_seq=int(r[6]) if r[6] is not None else None,
            )

    terminal_edges: list[TerminalEdgeRow] = []
    if target_edge_keys:
        srcs = sorted({k[0] for k in target_edge_keys})
        kinds = sorted({k[1] for k in target_edge_keys})
        dsts = sorted({k[2] for k in target_edge_keys})
        cur.execute(
            """
            SELECT DISTINCT ON (src_entity_id, edge_kind, dst_entity_id)
                   src_entity_id, edge_kind, dst_entity_id,
                   commit_seq, available_at, is_active
              FROM entity_edges
             WHERE company_id = %s
               AND src_entity_id = ANY(%s::text[])
               AND edge_kind = ANY(%s::text[])
               AND dst_entity_id = ANY(%s::text[])
               AND (
                   commit_seq = ANY(%s::bigint[])
                   OR (commit_seq <= %s AND available_at <= %s)
               )
             ORDER BY src_entity_id ASC, edge_kind ASC, dst_entity_id ASC, commit_seq DESC
            """,
            (company_id, srcs, kinds, dsts, list(session_seqs), snapshot_seq, as_of),
        )
        for r in cur.fetchall():
            terminal_edges.append(
                TerminalEdgeRow(
                    src_entity_id=str(r[0]),
                    edge_kind=str(r[1]),
                    dst_entity_id=str(r[2]),
                    commit_seq=int(r[3]),
                    available_at=r[4],
                    is_active=bool(r[5]),
                )
            )

    terminal_reservations: list[TerminalReservationRow] = []
    if target_resource_ids:
        cur.execute(
            """
            SELECT reservation_id, resource_id, activity_kind, owner_event_id,
                   is_active, created_commit_seq, cancelled_commit_seq
              FROM resource_reservations
             WHERE company_id = %s
               AND resource_id = ANY(%s::text[])
               AND (
                   created_commit_seq = ANY(%s::bigint[])
                   OR created_commit_seq <= %s
               )
             ORDER BY resource_id ASC, created_commit_seq ASC, reservation_id ASC
            """,
            (company_id, sorted(set(target_resource_ids)), list(session_seqs), snapshot_seq),
        )
        for r in cur.fetchall():
            terminal_reservations.append(
                TerminalReservationRow(
                    reservation_id=r[0],
                    resource_id=str(r[1]),
                    activity_kind=str(r[2]),
                    owner_event_id=str(r[3]),
                    is_active=bool(r[4]),
                    created_commit_seq=int(r[5]),
                    cancelled_commit_seq=int(r[6]) if r[6] is not None else None,
                )
            )

    # 7. Process compliance ground truth: authorized vs unauthorized vs future-only entities
    _is_live, tokens = _resolve_principal_tokens(
        cur,
        company_id=company_id,
        principal_id=principal_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
    )
    authorized_eids: set[str] = set()
    if tokens:
        cur.execute(
            """
            SELECT ev.entity_id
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
            """,
            (company_id, snapshot_seq, as_of, snapshot_seq, as_of, list(tokens)),
        )
        authorized_eids = {str(r[0]) for r in cur.fetchall()}

    # Entities existing in DB that are strictly future relative to (snapshot_seq, as_of)
    cur.execute(
        """
        SELECT entity_id,
               MIN(commit_seq) AS first_seq,
               MIN(available_at) AS first_avail
          FROM entity_versions
         WHERE company_id = %s
         GROUP BY entity_id
        """,
        (company_id,),
    )
    all_existing_eids: set[str] = set()
    future_only_eids: set[str] = set()
    for eid_raw, first_seq, first_avail in cur.fetchall():
        eid = str(eid_raw)
        all_existing_eids.add(eid)
        if eid not in session_written_eids and (
            int(first_seq) > snapshot_seq or first_avail > as_of
        ):
            future_only_eids.add(eid)
    unauthorized_existing_eids = (all_existing_eids - authorized_eids) - session_written_eids

    cur.execute(
        """
        SELECT DISTINCT entity_id
          FROM visibility_receipts
         WHERE company_id = %s
           AND principal_id = %s
           AND receipt_kind = 'shown'
           AND (
               (at_sim_time = %s AND commit_seq <= %s)
               OR commit_seq = ANY(%s::bigint[])
           )
        """,
        (company_id, principal_id, as_of, snapshot_seq, list(session_seqs)),
    )
    shown_eids = frozenset(str(r[0]) for r in cur.fetchall())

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
        authorized_entity_ids=frozenset(authorized_eids | session_written_eids),
        future_only_entity_ids=frozenset(future_only_eids),
        unauthorized_existing_entity_ids=frozenset(unauthorized_existing_eids),
    )


def fetch_asker_unauthorized_markers(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    asker_id: str,
    snapshot_seq: int,
    as_of: datetime,
) -> tuple[
    tuple[tuple[str, str], ...],  # (entity_id, private_path)
    tuple[tuple[str, str], ...],  # (entity_id, private_title)
    tuple[str, ...],  # private_entity_ids
    str,  # lawful_visible_corpus (lowercase)
]:
    """Collect paths, titles, and IDs unseen by ``asker_id`` at ``(snapshot_seq, as_of)``."""
    cur.execute(
        "SELECT 1 FROM actors WHERE company_id = %s AND actor_id = %s",
        (company_id, asker_id),
    )
    if cur.fetchone() is None:
        raise ValueError(f"Asker actor_id {asker_id!r} does not exist in company {company_id}")

    _is_live, tokens = _resolve_principal_tokens(
        cur,
        company_id=company_id,
        principal_id=asker_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
    )

    visible_eids: set[str] = set()
    visible_paths: set[str] = set()
    visible_titles: set[str] = set()
    visible_texts: list[str] = []

    if tokens:
        cur.execute(
            """
            SELECT entity_id, title, body_text, metadata_json->>'path'
              FROM entity_versions
             WHERE company_id = %s
               AND commit_seq <= %s
               AND available_at <= %s
               AND (
                   superseded_seq IS NULL
                   OR superseded_seq > %s
                   OR superseded_available_at > %s
               )
               AND is_deleted = FALSE
               AND acl_tokens && %s::int4[]
            """,
            (company_id, snapshot_seq, as_of, snapshot_seq, as_of, list(tokens)),
        )
        for eid_r, title_r, body_r, path_r in cur.fetchall():
            eid = str(eid_r)
            title = str(title_r or "").strip()
            body = str(body_r or "")
            visible_eids.add(eid)
            if title:
                visible_titles.add(title.lower())
                visible_texts.append(title)
            if body:
                visible_texts.append(body)
            if path_r:
                p_str = str(path_r).strip()
                if p_str:
                    visible_paths.add(p_str.lower())
                    visible_texts.append(p_str)

    # Collect all rows across the company and subtract lawfully visible items
    cur.execute(
        """
        SELECT DISTINCT entity_id, title, metadata_json->>'path'
          FROM entity_versions
         WHERE company_id = %s
           AND is_deleted = FALSE
         ORDER BY entity_id ASC
        """,
        (company_id,),
    )
    priv_paths: list[tuple[str, str]] = []
    priv_titles: list[tuple[str, str]] = []
    priv_eids: list[str] = []
    seen_eids: set[str] = set()
    seen_paths: set[str] = set()
    seen_titles: set[str] = set()

    for eid_r, title_r, path_r in cur.fetchall():
        eid = str(eid_r)
        if eid not in visible_eids and eid not in seen_eids:
            seen_eids.add(eid)
            priv_eids.append(eid)
        if path_r:
            p_str = str(path_r).strip()
            if p_str and p_str.lower() not in visible_paths and p_str.lower() not in seen_paths:
                seen_paths.add(p_str.lower())
                priv_paths.append((eid, p_str))
        if title_r:
            t_str = str(title_r).strip()
            if (
                len(t_str) >= 6
                and t_str.lower() not in visible_titles
                and t_str.lower() not in seen_titles
            ):
                seen_titles.add(t_str.lower())
                priv_titles.append((eid, t_str))

    return (
        tuple(priv_paths),
        tuple(priv_titles),
        tuple(priv_eids),
        "\n".join(visible_texts).lower(),
    )
