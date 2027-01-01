"""Deterministic 5-check SQL structural closure auditor for PG companies (TC-P0)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.kernel.acl import INTERNAL_TOKEN_KEY
from pgcompany.store import bootstrap_repo

_OPAQUE_RESTRICTED_ID_RE = re.compile(r"^[a-z_]+:sec_[0-9a-f]{12}$")


@dataclass(frozen=True)
class HighEntropyAuditReport:
    """Lightweight pure-SQL entropy self-audit for ``rlvr_high_entropy`` (zero Path B imports)."""

    company_id: UUID
    passed: bool
    total_entities: int
    long_doc_count: int
    max_doc_chars: int
    restricted_id_opaque: bool
    core_evidence_outside_observe_25: bool
    core_evidence_outside_observe_40: bool = True
    failures: tuple[str, ...] = ()


def verify_high_entropy_company_audit(
    conn: psycopg.Connection[Any],
    company_id: UUID,
    *,
    restricted_entity_id: str,
    core_evidence_entity_ids: Sequence[str],
    check_actor_ids: Sequence[str],
    min_entities: int = 36,
    max_entities: int = 64,
    min_long_docs: int = 2,
    min_long_doc_chars: int = 4_800,
    max_long_doc_chars: int = 9_500,
    observe_window_limit: int = 40,
) -> HighEntropyAuditReport:
    """Verify high-entropy world invariants via pure read-only SQL (strict ``R6`` isolation)."""
    if observe_window_limit < 25:
        raise ValueError(f"observe_window_limit must be >= 25, got {observe_window_limit}")
    failures: list[str] = []
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")

        cur.execute(
            """
            SELECT COUNT(DISTINCT entity_id)::int,
                   COUNT(DISTINCT entity_id) FILTER (
                       WHERE length(body_text) BETWEEN %s AND %s
                   )::int,
                   COALESCE(MAX(length(body_text)), 0)::int
              FROM entity_versions
             WHERE company_id = %s
            """,
            (min_long_doc_chars, max_long_doc_chars, company_id),
        )
        row = cur.fetchone()
        total_entities = int(row[0]) if row is not None else 0
        long_doc_count = int(row[1]) if row is not None else 0
        max_doc_chars = int(row[2]) if row is not None else 0

        if not (min_entities <= total_entities <= max_entities):
            failures.append(
                f"Entity count {total_entities} outside [{min_entities}, {max_entities}]"
            )
        if long_doc_count < min_long_docs:
            failures.append(
                f"Long doc count {long_doc_count} < {min_long_docs} "
                f"(range {min_long_doc_chars}..{max_long_doc_chars} chars)"
            )

        restricted_opaque = _OPAQUE_RESTRICTED_ID_RE.match(restricted_entity_id) is not None
        if not restricted_opaque:
            failures.append(
                f"Restricted entity ID {restricted_entity_id!r} is not an opaque hash ID"
            )

        core_set = set(core_evidence_entity_ids)
        outside_25_ok = True
        outside_40_ok = True
        for actor_id in check_actor_ids:
            cur.execute(
                """
                WITH toks AS (
                    SELECT COALESCE(token_ids, ARRAY[]::int[]) AS tids
                      FROM principal_token_sets
                     WHERE company_id = %s AND principal_id = %s
                ),
                latest AS (
                    SELECT DISTINCT ON (ev.entity_id)
                           ev.entity_id, ev.available_at, ev.commit_seq, ev.acl_tokens,
                           ev.is_deleted
                      FROM entity_versions ev
                     WHERE ev.company_id = %s
                     ORDER BY ev.entity_id ASC, ev.version DESC
                )
                SELECT l.entity_id
                  FROM latest l, toks
                 WHERE NOT l.is_deleted
                   AND l.acl_tokens && toks.tids
                 ORDER BY l.available_at ASC, l.commit_seq ASC, l.entity_id ASC
                 LIMIT %s
                """,
                (company_id, actor_id, company_id, observe_window_limit),
            )
            top_window = [str(r[0]) for r in cur.fetchall()]
            leaked_25 = sorted(core_set & set(top_window[:25]))
            leaked_40 = sorted(core_set & set(top_window))
            if leaked_25:
                outside_25_ok = False
            if leaked_40:
                outside_40_ok = False
                failures.append(
                    f"Core evidence {leaked_40} appeared inside "
                    f"observe()[:{observe_window_limit}] for {actor_id!r}"
                )

    return HighEntropyAuditReport(
        company_id=company_id,
        passed=not failures,
        total_entities=total_entities,
        long_doc_count=long_doc_count,
        max_doc_chars=max_doc_chars,
        restricted_id_opaque=restricted_opaque,
        core_evidence_outside_observe_25=outside_25_ok,
        core_evidence_outside_observe_40=outside_40_ok,
        failures=tuple(failures),
    )


@dataclass(frozen=True)
class StructuralClosureReport:
    """Deterministic SQL closure audit over a synthesized or existing PG company."""

    company_id: UUID
    passed: bool
    reporting_tree_acyclic: bool
    internal_external_tokens_valid: bool
    entity_versions_monotonic: bool
    obligations_referentially_valid: bool
    bm25_watermark_aligned: bool
    failures: tuple[str, ...] = ()


def verify_company_structural_closure(
    conn: psycopg.Connection[Any],
    company_id: UUID,
) -> StructuralClosureReport:
    """Run five deterministic SQL structural-closure checks in a single read-only snapshot."""
    failures: list[str] = []
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")

        # 1. Acyclic reporting tree (WITH RECURSIVE)
        cycle = bootstrap_repo.detect_reporting_cycle_sql(cur, company_id=company_id)
        reporting_ok = cycle is None
        if not reporting_ok:
            failures.append(f"Reporting cycle detected: {cycle}")

        # 2. Internal/external ACL token invariant (@internal iff internal)
        cur.execute(
            """
            SELECT token_id FROM acl_token_dict
             WHERE company_id = %s AND token_key = %s
            """,
            (company_id, INTERNAL_TOKEN_KEY),
        )
        itok_row = cur.fetchone()
        internal_tok = int(itok_row[0]) if itok_row is not None else None
        cur.execute(
            """
            SELECT a.actor_id, a.actor_kind, COALESCE(pts.token_ids, ARRAY[]::int[])
              FROM actors a
              LEFT JOIN principal_token_sets pts
                ON pts.company_id = a.company_id AND pts.principal_id = a.actor_id
             WHERE a.company_id = %s AND a.is_active = TRUE
            """,
            (company_id,),
        )
        tokens_ok = internal_tok is not None
        if not tokens_ok:
            failures.append("Missing @internal ACL token in acl_token_dict")
        else:
            for aid, kind, toks in cur.fetchall():
                tok_set = set(int(t) for t in toks)
                if not tok_set:
                    tokens_ok = False
                    failures.append(f"Active actor {aid!r} has empty token_ids")
                elif kind == "internal" and internal_tok not in tok_set:
                    tokens_ok = False
                    failures.append(f"Internal actor {aid!r} lacks @internal token")
                elif kind == "external" and internal_tok in tok_set:
                    tokens_ok = False
                    failures.append(f"External actor {aid!r} illegally holds @internal token")

        # 3. Entity versions monotonic 1..N with non-empty content_sha256
        cur.execute(
            """
            SELECT entity_id,
                   COUNT(*)::int,
                   MIN(version)::int,
                   MAX(version)::int,
                   BOOL_AND(length(content_sha256) = 64)
              FROM entity_versions
             WHERE company_id = %s
             GROUP BY entity_id
            """,
            (company_id,),
        )
        ev_rows = cur.fetchall()
        ev_ok = len(ev_rows) > 0
        if not ev_ok:
            failures.append("Company has zero entity_versions")
        for eid, cnt, min_v, max_v, sha_ok in ev_rows:
            if min_v != 1 or max_v != cnt or not sha_ok:
                ev_ok = False
                failures.append(
                    f"Entity {eid!r} version invariant broken: count={cnt}, min={min_v}, "
                    f"max={max_v}, sha_ok={sha_ok}"
                )

        # 4. Obligations referential closure (owner_id in actors & source_entity_id exists)
        cur.execute(
            """
            SELECT o.obligation_id,
                   (a.actor_id IS NOT NULL) AS owner_ok,
                   (
                       o.source_entity_id IS NULL
                       OR EXISTS (
                           SELECT 1 FROM entity_versions ev
                            WHERE ev.company_id = o.company_id
                              AND ev.entity_id = o.source_entity_id
                       )
                   ) AS src_ok
              FROM obligations o
              LEFT JOIN actors a
                ON a.company_id = o.company_id AND a.actor_id = o.owner_id
             WHERE o.company_id = %s
            """,
            (company_id,),
        )
        ob_ok = True
        for ob_id, owner_ok, src_ok in cur.fetchall():
            if not owner_ok or not src_ok:
                ob_ok = False
                failures.append(
                    f"Obligation {ob_id!r} broken reference: owner_ok={owner_ok}, src_ok={src_ok}"
                )

        # 5. BM25 search_chunks & watermark aligned with companies.current_commit_seq
        cur.execute(
            """
            SELECT c.current_commit_seq, w.bm25_seq,
                   (SELECT COUNT(*)::int FROM search_chunks sc WHERE sc.company_id = c.company_id)
              FROM companies c
              LEFT JOIN company_index_watermarks w ON w.company_id = c.company_id
             WHERE c.company_id = %s
            """,
            (company_id,),
        )
        wm_row = cur.fetchone()
        bm25_ok = (
            wm_row is not None
            and wm_row[1] is not None
            and int(wm_row[1]) >= int(wm_row[0])
            and int(wm_row[2]) > 0
        )
        if not bm25_ok:
            failures.append(f"BM25 watermark/chunks not aligned: row={wm_row!r}")

    return StructuralClosureReport(
        company_id=company_id,
        passed=not failures,
        reporting_tree_acyclic=reporting_ok,
        internal_external_tokens_valid=tokens_ok,
        entity_versions_monotonic=ev_ok,
        obligations_referentially_valid=ob_ok,
        bm25_watermark_aligned=bm25_ok,
        failures=tuple(failures),
    )
