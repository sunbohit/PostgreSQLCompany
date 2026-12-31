"""Strictly ``READ ONLY`` SQL queries for ``TC-26`` exporters & Pass-1 window-function planning.

Architecture invariants:
- Strictly ``R12-STORE-BOTTOM-LAYER`` (imports only ``contracts/`` and stdlib/``psycopg``).
- Strictly ``R11-DIRECTOR-NO-EVAL-SECRETS`` (ZERO queries or references to ``task_cases``,
  ``control_interventions``, or ``action_ledger``).
- All database access runs inside ``SET LOCAL TRANSACTION READ ONLY``; Pass-2 body reads
  stream via ``cur.fetchmany(batch_size)`` in ``O(batch_size)`` memory (zero full-table
  ``fetchall()`` on document bodies).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.verification import SplitTag


def _parse_split_tag(raw: Any) -> tuple[SplitTag, bool]:
    """Return ``(effective_split_tag, explicitly_declared)`` (fail-closed default eval_holdout)."""
    if raw == "train":
        return "train", True
    if raw == "val":
        return "val", True
    if raw == "eval_holdout":
        return "eval_holdout", True
    return "eval_holdout", False


@dataclass(frozen=True)
class CompanyExportHeader:
    """Authoritative read-only company header used for ``split_tag`` and lifecycle gates."""

    company_id: UUID
    org_name: str
    domain_pack: str
    domain_pack_ver: str
    policy_version: str
    lifecycle_state: str
    current_commit_seq: int
    sim_clock: datetime
    split_tag: SplitTag
    split_tag_explicit: bool


@dataclass(frozen=True)
class RawDownstreamContainerRow:
    """One ``org_groups`` row annotated by PostgreSQL ``LOWER(display_name)`` window functions."""

    group_id: str
    group_kind: str
    display_name: str
    alias_rank: int
    alias_group_size: int


@dataclass(frozen=True)
class RawDownstreamEntityRow:
    """One live entity head annotated by PostgreSQL ``LOWER(rel_path)`` window functions."""

    entity_id: str
    version: int
    entity_type: str
    parent_entity_id: str | None
    commit_seq: int
    occurred_at: datetime
    available_at: datetime
    acl_tokens: tuple[int, ...]
    actor_id: str
    title: str
    body_byte_size: int
    blob_byte_size: int | None
    blob_mime_type: str | None
    metadata: dict[str, Any]
    binary_sha256: str | None
    content_sha256: str
    path_source: str
    raw_rel_path: str
    lower_rel_path_key: str
    path_rank: int
    path_group_size: int
    has_nonempty_body_text: bool | None = None


@dataclass(frozen=True)
class DownstreamPlanSnapshot:
    """Complete Pass-1 read-only planning snapshot returned by PostgreSQL window queries."""

    header: CompanyExportHeader
    snapshot_seq: int
    as_of: datetime
    containers: tuple[RawDownstreamContainerRow, ...]
    entities: tuple[RawDownstreamEntityRow, ...]
    omitted_counts: Mapping[str, int]


def fetch_company_export_headers(
    conn: psycopg.Connection[Any],
    company_ids: Sequence[UUID],
) -> dict[UUID, CompanyExportHeader]:
    """Fetch authoritative company headers and ``split_tag`` in one ``READ ONLY`` query."""
    unique_ids = list(dict.fromkeys(company_ids))
    if not unique_ids:
        return {}
    out: dict[UUID, CompanyExportHeader] = {}
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        cur.execute(
            """
            SELECT company_id, org_name, domain_pack, domain_pack_ver, policy_version,
                   lifecycle_state, current_commit_seq, sim_clock, config_json
              FROM companies
             WHERE company_id = ANY(%s::uuid[])
             ORDER BY company_id ASC
            """,
            (unique_ids,),
        )
        for row in cur.fetchall():
            cid = UUID(str(row[0]))
            cfg = dict(row[8]) if isinstance(row[8], Mapping) else {}
            eff_split, explicit = _parse_split_tag(cfg.get("split_tag"))
            out[cid] = CompanyExportHeader(
                company_id=cid,
                org_name=str(row[1]),
                domain_pack=str(row[2]),
                domain_pack_ver=str(row[3]),
                policy_version=str(row[4]),
                lifecycle_state=str(row[5]),
                current_commit_seq=int(row[6]),
                sim_clock=row[7].astimezone(UTC),
                split_tag=eff_split,
                split_tag_explicit=explicit,
            )
    return out


def plan_downstream_export_sql(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    snapshot_seq: int | None = None,
    as_of: datetime | None = None,
) -> DownstreamPlanSnapshot:
    """Pass 1: Global container-alias & case-insensitive path planning via PG window functions.

    Executes inside a single ``REPEATABLE READ READ ONLY`` snapshot and intentionally omits
    ``entity_versions.body_text`` (measuring only ``octet_length``) so Pass 1 stays lightweight
    even for large document corpora.
    """
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        cur.execute(
            """
            SELECT company_id, org_name, domain_pack, domain_pack_ver, policy_version,
                   lifecycle_state, current_commit_seq, sim_clock, config_json
              FROM companies
             WHERE company_id = %s
            """,
            (company_id,),
        )
        hrow = cur.fetchone()
        if hrow is None:
            raise ValueError(f"Company {company_id} does not exist")
        cfg = dict(hrow[8]) if isinstance(hrow[8], Mapping) else {}
        eff_split, explicit = _parse_split_tag(cfg.get("split_tag"))
        header = CompanyExportHeader(
            company_id=UUID(str(hrow[0])),
            org_name=str(hrow[1]),
            domain_pack=str(hrow[2]),
            domain_pack_ver=str(hrow[3]),
            policy_version=str(hrow[4]),
            lifecycle_state=str(hrow[5]),
            current_commit_seq=int(hrow[6]),
            sim_clock=hrow[7].astimezone(UTC),
            split_tag=eff_split,
            split_tag_explicit=explicit,
        )

        eff_seq = header.current_commit_seq if snapshot_seq is None else int(snapshot_seq)
        if eff_seq < 0 or eff_seq > header.current_commit_seq:
            raise ValueError(
                f"snapshot_seq={eff_seq} out of range [0, {header.current_commit_seq}]"
            )
        if as_of is not None and as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        eff_as_of = header.sim_clock if as_of is None else as_of.astimezone(UTC)

        # Window-function container alias collision detection
        cur.execute(
            """
            SELECT group_id,
                   group_kind,
                   display_name,
                   ROW_NUMBER() OVER (
                       PARTITION BY LOWER(btrim(display_name))
                       ORDER BY group_id COLLATE "C" ASC
                   )::int AS alias_rank,
                   COUNT(*) OVER (
                       PARTITION BY LOWER(btrim(display_name))
                   )::int AS alias_group_size
              FROM org_groups
             WHERE company_id = %s
             ORDER BY group_id COLLATE "C" ASC
            """,
            (company_id,),
        )
        containers = tuple(
            RawDownstreamContainerRow(
                group_id=str(r[0]),
                group_kind=str(r[1]),
                display_name=str(r[2]),
                alias_rank=int(r[3]),
                alias_group_size=int(r[4]),
            )
            for r in cur.fetchall()
        )

        # Window-function case-insensitive relative path collision detection on live heads
        cur.execute(
            """
            WITH heads AS (
                SELECT DISTINCT ON (ev.entity_id COLLATE "C")
                       ev.entity_id,
                       ev.version,
                       ev.entity_type,
                       ev.parent_entity_id,
                       ev.commit_seq,
                       ev.occurred_at,
                       ev.available_at,
                       ev.acl_tokens,
                       ev.actor_id,
                       ev.title,
                       octet_length(ev.body_text)::bigint AS body_byte_size,
                       (btrim(ev.body_text) <> '') AS has_nonempty_body_text,
                       ev.metadata_json,
                       ev.binary_sha256,
                       ev.content_sha256,
                       ev.is_deleted
                  FROM entity_versions ev
                 WHERE ev.company_id = %s
                   AND ev.commit_seq <= %s
                   AND ev.available_at <= %s
                 ORDER BY ev.entity_id COLLATE "C" ASC, ev.version DESC
            ),
            live_heads AS (
                SELECT h.*,
                       b.byte_size AS blob_byte_size,
                       b.mime_type AS blob_mime_type,
                       CASE
                           WHEN h.metadata_json ? 'rel_path'
                                AND NULLIF(btrim(h.metadata_json->>'rel_path'), '') IS NOT NULL
                               THEN 'rel_path'
                           WHEN h.metadata_json ? 'path'
                                AND NULLIF(btrim(h.metadata_json->>'path'), '') IS NOT NULL
                               THEN 'path'
                           WHEN h.metadata_json ? 'filename'
                                AND NULLIF(btrim(h.metadata_json->>'filename'), '') IS NOT NULL
                               THEN 'filename'
                           ELSE 'fallback'
                       END AS path_source,
                       CASE
                           WHEN h.metadata_json ? 'rel_path'
                                AND NULLIF(btrim(h.metadata_json->>'rel_path'), '') IS NOT NULL
                               THEN h.metadata_json->>'rel_path'
                           WHEN h.metadata_json ? 'path'
                                AND NULLIF(btrim(h.metadata_json->>'path'), '') IS NOT NULL
                               THEN h.metadata_json->>'path'
                           WHEN h.metadata_json ? 'filename'
                                AND NULLIF(btrim(h.metadata_json->>'filename'), '') IS NOT NULL
                               THEN h.metadata_json->>'filename'
                           ELSE h.entity_type || '/' ||
                                regexp_replace(h.entity_id, '[^A-Za-z0-9._-]+', '_', 'g') || '.txt'
                       END AS raw_rel_path
                  FROM heads h
                  LEFT JOIN blob_objects b ON b.binary_sha256 = h.binary_sha256
                 WHERE h.is_deleted = FALSE
            ),
            normalized AS (
                SELECT lh.*,
                       LOWER(
                           CASE
                               WHEN lh.path_source = 'path'
                                    AND left(replace(lh.raw_rel_path, E'\\\\', '/'), 1) = '/'
                                    AND left(replace(lh.raw_rel_path, E'\\\\', '/'), 2) <> '//'
                                   THEN regexp_replace(
                                       substring(replace(lh.raw_rel_path, E'\\\\', '/') FROM 2),
                                       '/+', '/', 'g'
                                   )
                               ELSE regexp_replace(
                                   replace(lh.raw_rel_path, E'\\\\', '/'),
                                   '/+', '/', 'g'
                               )
                           END
                       ) AS lower_rel_path_key
                  FROM live_heads lh
            )
            SELECT entity_id,
                   version,
                   entity_type,
                   parent_entity_id,
                   commit_seq,
                   occurred_at,
                   available_at,
                   acl_tokens,
                   actor_id,
                   title,
                   body_byte_size,
                   blob_byte_size,
                   blob_mime_type,
                   metadata_json,
                   binary_sha256,
                   content_sha256,
                   path_source,
                   raw_rel_path,
                   lower_rel_path_key,
                   ROW_NUMBER() OVER (
                       PARTITION BY lower_rel_path_key
                       ORDER BY entity_id COLLATE "C" ASC, version ASC
                   )::int AS path_rank,
                   COUNT(*) OVER (
                       PARTITION BY lower_rel_path_key
                   )::int AS path_group_size,
                   has_nonempty_body_text
              FROM normalized
             ORDER BY entity_id COLLATE "C" ASC, version ASC
            """,
            (company_id, eff_seq, eff_as_of),
        )
        entities = tuple(
            RawDownstreamEntityRow(
                entity_id=str(r[0]),
                version=int(r[1]),
                entity_type=str(r[2]),
                parent_entity_id=str(r[3]) if r[3] is not None else None,
                commit_seq=int(r[4]),
                occurred_at=r[5].astimezone(UTC),
                available_at=r[6].astimezone(UTC),
                acl_tokens=tuple(int(t) for t in (r[7] or ())),
                actor_id=str(r[8]),
                title=str(r[9]),
                body_byte_size=int(r[10]),
                blob_byte_size=int(r[11]) if r[11] is not None else None,
                blob_mime_type=str(r[12]) if r[12] is not None else None,
                metadata=dict(r[13]) if isinstance(r[13], Mapping) else {},
                binary_sha256=str(r[14]).strip() if r[14] is not None else None,
                content_sha256=str(r[15]).strip(),
                path_source=str(r[16]),
                raw_rel_path=str(r[17]),
                lower_rel_path_key=str(r[18]),
                path_rank=int(r[19]),
                path_group_size=int(r[20]),
                has_nonempty_body_text=bool(r[21]),
            )
            for r in cur.fetchall()
        )

        # Honest counts of omitted non-head / deleted / internal business records (zero task_cases!)
        cur.execute(
            """
            WITH heads AS (
                SELECT DISTINCT ON (ev.entity_id COLLATE "C")
                       ev.entity_id, ev.version, ev.is_deleted
                  FROM entity_versions ev
                 WHERE ev.company_id = %s
                   AND ev.commit_seq <= %s
                   AND ev.available_at <= %s
                 ORDER BY ev.entity_id COLLATE "C" ASC, ev.version DESC
            )
            SELECT (SELECT COUNT(*)::int FROM heads WHERE is_deleted = TRUE) AS deleted_heads,
                   (SELECT COUNT(*)::int FROM entity_versions WHERE company_id = %s)
                     - (SELECT COUNT(*)::int FROM heads WHERE is_deleted = FALSE)
                     AS non_exported_versions,
                   (SELECT COUNT(*)::int FROM actor_memories WHERE company_id = %s),
                   (SELECT COUNT(*)::int FROM sim_event_queue WHERE company_id = %s),
                   (SELECT COUNT(*)::int FROM command_receipts WHERE company_id = %s),
                   (SELECT COUNT(*)::int FROM visibility_receipts WHERE company_id = %s)
            """,
            (
                company_id,
                eff_seq,
                eff_as_of,
                company_id,
                company_id,
                company_id,
                company_id,
                company_id,
            ),
        )
        orow = cur.fetchone()
        omitted_counts = {
            "deleted_entity_heads": int(orow[0]) if orow is not None else 0,
            "non_exported_entity_versions": max(0, int(orow[1])) if orow is not None else 0,
            "actor_memories": int(orow[2]) if orow is not None else 0,
            "sim_event_queue": int(orow[3]) if orow is not None else 0,
            "command_receipts": int(orow[4]) if orow is not None else 0,
            "visibility_receipts": int(orow[5]) if orow is not None else 0,
        }

    return DownstreamPlanSnapshot(
        header=header,
        snapshot_seq=eff_seq,
        as_of=eff_as_of,
        containers=containers,
        entities=entities,
        omitted_counts=omitted_counts,
    )


def stream_downstream_entity_bodies(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    entity_version_pairs: Sequence[tuple[str, int]],
    batch_size: int = 512,
) -> Iterator[tuple[str, int, str]]:
    """Pass 2: Stream ``(entity_id, version, body_text)`` in bounded ``fetchmany`` batches."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")
    if not entity_version_pairs:
        return

    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        for start in range(0, len(entity_version_pairs), batch_size):
            chunk = entity_version_pairs[start : start + batch_size]
            eids = [p[0] for p in chunk]
            vers = [int(p[1]) for p in chunk]
            cur.execute(
                """
                SELECT ev.entity_id, ev.version, ev.body_text
                  FROM entity_versions ev
                  JOIN unnest(%s::text[], %s::int4[]) WITH ORDINALITY AS req(eid, ver, ord)
                    ON ev.entity_id = req.eid AND ev.version = req.ver
                 WHERE ev.company_id = %s
                 ORDER BY req.ord ASC
                """,
                (eids, vers, company_id),
            )
            while True:
                rows = cur.fetchmany(batch_size)
                if not rows:
                    break
                for row in rows:
                    yield str(row[0]), int(row[1]), str(row[2])


__all__ = [
    "CompanyExportHeader",
    "DownstreamPlanSnapshot",
    "RawDownstreamContainerRow",
    "RawDownstreamEntityRow",
    "fetch_company_export_headers",
    "plan_downstream_export_sql",
    "stream_downstream_entity_bodies",
]
