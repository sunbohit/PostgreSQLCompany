"""High-throughput PostgreSQL ``COPY ... FROM STDIN (FORMAT BINARY)`` bulk loader (TC-25).

Key guarantees:
1. **Zero trigger bypass**: ``entity_versions`` rows are pre-validated in streaming ``O(N)``
   for strict ``(entity_id ASC, version ASC)`` continuity, strict ``commit_seq`` increase, and
   non-decreasing ``available_at`` — while PostgreSQL's own ``trg_entity_versions_monotonic``
   stays 100% enabled as defense-in-depth.
2. **Native binary wire types for all 19 archive tables**: including ``UUID``, ``JSONB``,
   ``INT4[]``, ``TEXT[]``, ``TSTZRANGE``, ``CHAR(64)`` (via UTF-8 ``text`` binary wire), and
   ``HALFVEC(384)`` via a zero-dependency ``struct.pack`` binary dumper.
3. **Atomic CAS metadata upsert**: ``upsert_blob_objects_binary()`` stages via ``COPY BINARY``
   into an ``ON COMMIT DROP`` temp table and atomically increments ``blob_objects.ref_count``
   in deterministic ``binary_sha256 ASC`` lock order.
"""

from __future__ import annotations

import json
import struct
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import psycopg
from psycopg import sql
from psycopg.adapt import Dumper
from psycopg.types.json import Jsonb
from psycopg.types.range import TimestamptzRange

from pgcompany.contracts.archive import (
    ARCHIVE_TABLE_COLUMNS,
    BulkCopyMonotonicityError,
    BulkCopyStats,
)
from pgcompany.store.kernel_repo import _split_chunks

DEFAULT_BM25_CHUNK_SIZE_CHARS: int = 1_200

ARCHIVE_TABLE_COPY_TYPES: Mapping[str, tuple[str, ...]] = {
    "companies": (
        "uuid",
        "text",
        "text",
        "text",
        "text",
        "int8",
        "text",
        "timestamptz",
        "text[]",
        "int8",
        "int8",
        "timestamptz",
        "timestamptz",
        "uuid",
        "int8",
        "text",
        "text",
        "jsonb",
        "timestamptz",
        "timestamptz",
    ),
    "actors": (
        "uuid",
        "text",
        "text",
        "text",
        "text",
        "text",
        "jsonb",
        "jsonb",
        "bool",
    ),
    "org_groups": (
        "uuid",
        "text",
        "text",
        "text",
        "int4",
        "jsonb",
    ),
    "acl_token_dict": (
        "uuid",
        "int4",
        "text",
        "text",
    ),
    "principal_token_sets": (
        "uuid",
        "text",
        "int4[]",
        "int8",
        "timestamptz",
    ),
    "group_memberships": (
        "uuid",
        "text",
        "text",
        "text",
        "text",
        "int8",
        "timestamptz",
        "int8",
        "timestamptz",
        "bool",
    ),
    "blob_objects": (
        "text",
        "int8",
        "text",
        "text",
        "int8",
        "timestamptz",
    ),
    "entity_versions": (
        "uuid",
        "text",
        "int4",
        "text",
        "text",
        "int8",
        "timestamptz",
        "timestamptz",
        "timestamptz",
        "int8",
        "timestamptz",
        "int4[]",
        "text",
        "text",
        "text",
        "text",
        "text",
        "jsonb",
        "text",
        "text",
        "text",
        "bool",
    ),
    "entity_edges": (
        "uuid",
        "text",
        "text",
        "text",
        "int8",
        "timestamptz",
        "int8",
        "timestamptz",
        "bool",
        "jsonb",
    ),
    "obligations": (
        "uuid",
        "text",
        "text",
        "text",
        "text",
        "text",
        "text",
        "timestamptz",
        "text",
        "int8",
        "jsonb",
        "timestamptz",
    ),
    "resource_reservations": (
        "uuid",
        "uuid",
        "text",
        "tstzrange",
        "text",
        "text",
        "bool",
        "int8",
        "int8",
    ),
    "events": (
        "uuid",
        "int8",
        "int2",
        "text",
        "text",
        "text",
        "int8",
        "text",
        "text[]",
        "jsonb",
        "timestamptz",
        "timestamptz",
    ),
    "command_receipts": (
        "uuid",
        "text",
        "text",
        "text",
        "int8",
        "text",
        "jsonb",
        "timestamptz",
    ),
    "visibility_receipts": (
        "uuid",
        "text",
        "text",
        "int4",
        "text",
        "timestamptz",
        "int8",
    ),
    "sim_event_queue": (
        "uuid",
        "timestamptz",
        "int2",
        "int8",
        "text",
        "text",
        "text",
        "jsonb",
        "text",
        "int8",
        "int8",
    ),
    "actor_memories": (
        "uuid",
        "uuid",
        "text",
        "text",
        "text",
        "float4",
        "int8",
        "timestamptz",
        "text[]",
        "int8",
        "timestamptz",
        "jsonb",
    ),
    "company_snapshots": (
        "uuid",
        "uuid",
        "text",
        "int8",
        "timestamptz",
        "timestamptz",
    ),
    "search_chunks": (
        "uuid",
        "text",
        "int4",
        "int4",
        "text",
        "text",
        "text",
        "text",
        "int8",
        "timestamptz",
        "int8",
        "timestamptz",
        "int4[]",
        "int4",
        "int4",
        "text",
        "text",
        "halfvec",
    ),
    "company_index_watermarks": (
        "uuid",
        "int8",
        "int8",
        "timestamptz",
    ),
}


class HalfvecValue:
    """Zero-dependency wrapper encoding pgvector ``HALFVEC(N)`` over ``COPY BINARY``."""

    __slots__ = ("values",)

    def __init__(self, values: Sequence[float]) -> None:
        self.values: tuple[float, ...] = tuple(float(v) for v in values)


class _HalfvecBinaryDumper(Dumper):
    format = psycopg.pq.Format.BINARY

    def dump(self, obj: HalfvecValue) -> bytes:
        vals = obj.values
        return struct.pack(f"!HH{len(vals)}e", len(vals), 0, *vals)


def _register_halfvec_dumper(cur: psycopg.Cursor[Any]) -> int:
    cur.execute("SELECT oid FROM pg_type WHERE typname = 'halfvec'")
    row = cur.fetchone()
    if row is None:
        raise RuntimeError("PostgreSQL pgvector extension type 'halfvec' is not installed")
    hv_oid = int(row[0])
    dumper_cls = type("_RegisteredHalfvecBinaryDumper", (_HalfvecBinaryDumper,), {"oid": hv_oid})
    cur.adapters.register_dumper(HalfvecValue, dumper_cls)
    return hv_oid


def _coerce_datetime(val: Any) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        if val.tzinfo is None:
            return val.replace(tzinfo=UTC)
        return val.astimezone(UTC)
    if isinstance(val, str):
        parsed = datetime.fromisoformat(val.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)
    raise TypeError(f"Expected datetime/ISO string/None for timestamptz, got {type(val).__name__}")


def _coerce_range_bound(raw: str) -> datetime | None:
    token = raw.strip().strip('"').strip()
    if not token or token.lower() in ("-infinity", "infinity"):
        return None
    return _coerce_datetime(token)


def _coerce_tstzrange(val: Any) -> TimestamptzRange | None:
    if val is None:
        return None
    if isinstance(val, TimestamptzRange):
        return val
    if isinstance(val, (tuple, list)) and len(val) == 2:
        lo = _coerce_datetime(val[0])
        hi = _coerce_datetime(val[1])
        return TimestamptzRange(lo, hi, "[)")
    if isinstance(val, Mapping) and "lower" in val and "upper" in val:
        if val.get("empty"):
            return TimestamptzRange(empty=True)
        lo = _coerce_datetime(val["lower"])
        hi = _coerce_datetime(val["upper"])
        bounds = str(val.get("bounds", "[)"))
        return TimestamptzRange(lo, hi, bounds)
    if isinstance(val, str):
        cleaned = val.strip()
        if cleaned.lower() == "empty":
            return TimestamptzRange(empty=True)
        if len(cleaned) >= 3 and cleaned[0] in "[(" and cleaned[-1] in "])":
            bounds = cleaned[0] + cleaned[-1]
            inner = cleaned[1:-1]
            if "," in inner:
                lo_s, hi_s = inner.split(",", 1)
                return TimestamptzRange(
                    _coerce_range_bound(lo_s), _coerce_range_bound(hi_s), bounds
                )
    raise TypeError(f"Unsupported tstzrange value for COPY BINARY: {val!r}")


def _coerce_value(pg_type: str, val: Any) -> Any:
    if val is None:
        return None
    if pg_type == "uuid":
        return val if isinstance(val, UUID) else UUID(str(val))
    if pg_type == "text":
        return str(val)
    if pg_type in ("int2", "int4", "int8"):
        return int(val)
    if pg_type == "float4":
        return float(val)
    if pg_type == "bool":
        return bool(val)
    if pg_type == "timestamptz":
        return _coerce_datetime(val)
    if pg_type == "jsonb":
        if isinstance(val, Jsonb):
            return val
        if isinstance(val, str):
            return Jsonb(json.loads(val))
        return Jsonb(val)
    if pg_type == "int4[]":
        return [int(x) for x in val]
    if pg_type == "text[]":
        return [str(x) for x in val]
    if pg_type == "tstzrange":
        return _coerce_tstzrange(val)
    if pg_type == "halfvec":
        if isinstance(val, HalfvecValue):
            return val
        if isinstance(val, str):
            stripped = val.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                inner = stripped[1:-1].strip()
                if not inner:
                    return HalfvecValue(())
                return HalfvecValue([float(tok) for tok in inner.split(",")])
        return HalfvecValue(val)
    raise ValueError(f"Unsupported COPY BINARY wire type: {pg_type!r}")


def iter_validated_entity_versions(
    rows: Iterable[Sequence[Any]],
) -> Iterator[tuple[Any, ...]]:
    """Streaming ``O(N)`` pre-validator enforcing strict ``(entity_id ASC, version ASC)`` order.

    Catches out-of-order versions, missing version gaps, non-increasing ``commit_seq``, and
    regressing ``available_at`` before PostgreSQL even sees the row (while PG's own
    ``trg_entity_versions_monotonic`` trigger stays active as defense-in-depth).
    """
    prev_key: tuple[UUID, str] | None = None
    prev_version: int = 0
    prev_seq: int = -1
    prev_avail: datetime | None = None
    seen_entities: set[tuple[UUID, str]] = set()

    for raw_row in rows:
        row = tuple(raw_row)
        if len(row) != 22:
            raise BulkCopyMonotonicityError(
                f"entity_versions row expected 22 columns, got {len(row)}"
            )
        cid = row[0] if isinstance(row[0], UUID) else UUID(str(row[0]))
        eid = str(row[1])
        ver = int(row[2])
        seq = int(row[5])
        avail = _coerce_datetime(row[7])
        if avail is None:
            raise BulkCopyMonotonicityError(
                f"entity_versions({eid}, v{ver}) missing required available_at"
            )
        if ver < 1:
            raise BulkCopyMonotonicityError(
                f"entity_versions({eid}) has invalid version={ver} (must be >= 1)"
            )

        cur_key = (cid, eid)
        if prev_key is None or cur_key != prev_key:
            if cur_key in seen_entities:
                raise BulkCopyMonotonicityError(
                    f"entity_versions rows for entity_id={eid!r} are non-contiguous / out of order"
                )
            if ver != 1:
                raise BulkCopyMonotonicityError(
                    f"entity_versions({eid!r}) starts at version={ver} instead of 1 "
                    "(out-of-order or missing predecessor version)"
                )
            seen_entities.add(cur_key)
        else:
            if ver != prev_version + 1:
                raise BulkCopyMonotonicityError(
                    f"entity_versions({eid!r}) version jump: expected {prev_version + 1}, got {ver}"
                )
            if seq <= prev_seq:
                raise BulkCopyMonotonicityError(
                    f"entity_versions({eid!r}) v{ver} commit_seq={seq} <= prev {prev_seq}"
                )
            if prev_avail is not None and avail < prev_avail:
                raise BulkCopyMonotonicityError(
                    f"entity_versions({eid!r}) v{ver} available_at={avail.isoformat()} "
                    f"< prev {prev_avail.isoformat()}"
                )

        prev_key = cur_key
        prev_version = ver
        prev_seq = seq
        prev_avail = avail
        yield row


def copy_table_binary(
    cur: psycopg.Cursor[Any],
    table_name: str,
    rows: Iterable[Sequence[Any]],
    *,
    validate_entity_monotonic: bool = True,
    pre_coerced: bool = False,
) -> BulkCopyStats:
    """Stream rows into an allow-listed PostgreSQL table using ``COPY ... (FORMAT BINARY)``."""
    if table_name not in ARCHIVE_TABLE_COLUMNS:
        raise ValueError(f"Table {table_name!r} is not in the allow-listed archive COPY table set")
    columns = ARCHIVE_TABLE_COLUMNS[table_name]
    raw_types = ARCHIVE_TABLE_COPY_TYPES[table_name]

    wire_types: list[str | int] = []
    for t in raw_types:
        if t == "halfvec":
            wire_types.append(_register_halfvec_dumper(cur))
        else:
            wire_types.append(t)

    stream: Iterable[Sequence[Any]] = (
        iter_validated_entity_versions(rows)
        if (table_name == "entity_versions" and validate_entity_monotonic)
        else rows
    )

    stmt = sql.SQL("COPY {} ({}) FROM STDIN (FORMAT BINARY)").format(
        sql.Identifier(table_name),
        sql.SQL(", ").join(sql.Identifier(c) for c in columns),
    )

    count = 0
    t0 = time.perf_counter()
    with cur.copy(stmt) as cp:
        cp.set_types(wire_types)
        if pre_coerced:
            for row in stream:
                cp.write_row(row)
                count += 1
        else:
            n_cols = len(raw_types)
            for row in stream:
                if len(row) != n_cols:
                    raise ValueError(
                        f"Table {table_name!r} expects {n_cols} columns, got {len(row)}"
                    )
                cp.write_row(
                    tuple(
                        _coerce_value(pg_t, val) for pg_t, val in zip(raw_types, row, strict=True)
                    )
                )
                count += 1
    elapsed = time.perf_counter() - t0
    return BulkCopyStats(table_name=table_name, rows_copied=count, elapsed_seconds=elapsed)


def copy_entity_versions_binary(
    cur: psycopg.Cursor[Any],
    rows: Iterable[Sequence[Any]],
    *,
    validate_monotonic: bool = True,
    pre_coerced: bool = False,
) -> BulkCopyStats:
    """High-throughput ``COPY BINARY`` loader for ``entity_versions`` with strict monotonicity."""
    return copy_table_binary(
        cur,
        "entity_versions",
        rows,
        validate_entity_monotonic=validate_monotonic,
        pre_coerced=pre_coerced,
    )


def upsert_blob_objects_binary(
    cur: psycopg.Cursor[Any],
    rows: Iterable[Sequence[Any]],
) -> tuple[BulkCopyStats, int, int]:
    """Batch-upsert ``blob_objects`` via temp staging ``COPY BINARY`` in deterministic SHA order.

    Returns ``(copy_stats, newly_inserted_count, existing_deduped_count)``.
    """
    t0 = time.perf_counter()
    cur.execute(
        """
        CREATE TEMP TABLE IF NOT EXISTS _pgc_blob_stage (
            binary_sha256 CHAR(64) NOT NULL,
            byte_size     BIGINT NOT NULL,
            mime_type     TEXT NOT NULL,
            storage_uri   TEXT NOT NULL,
            ref_count     BIGINT NOT NULL,
            created_at    TIMESTAMPTZ NOT NULL
        ) ON COMMIT DROP
        """
    )
    cur.execute("TRUNCATE TABLE _pgc_blob_stage")

    types = ARCHIVE_TABLE_COPY_TYPES["blob_objects"]
    staged = 0
    with cur.copy(
        """
        COPY _pgc_blob_stage (
            binary_sha256, byte_size, mime_type, storage_uri, ref_count, created_at
        ) FROM STDIN (FORMAT BINARY)
        """
    ) as cp:
        cp.set_types(list(types))
        for row in rows:
            if len(row) != 6:
                raise ValueError(f"blob_objects row expects 6 columns, got {len(row)}")
            cp.write_row(
                tuple(_coerce_value(pg_t, val) for pg_t, val in zip(types, row, strict=True))
            )
            staged += 1

    if staged == 0:
        return (
            BulkCopyStats("blob_objects", 0, time.perf_counter() - t0),
            0,
            0,
        )

    cur.execute(
        """
        WITH agg AS (
            SELECT binary_sha256,
                   MAX(byte_size)::bigint AS byte_size,
                   MIN(mime_type) AS mime_type,
                   MIN(storage_uri) AS storage_uri,
                   GREATEST(1, SUM(GREATEST(1, ref_count)))::bigint AS add_refs,
                   MIN(created_at) AS created_at
              FROM _pgc_blob_stage
             GROUP BY binary_sha256
             ORDER BY binary_sha256 ASC
        ),
        upserted AS (
            INSERT INTO blob_objects (
                binary_sha256, byte_size, mime_type, storage_uri, ref_count, created_at
            )
            SELECT binary_sha256, byte_size, mime_type, storage_uri, add_refs, created_at
              FROM agg
             ORDER BY binary_sha256 ASC
            ON CONFLICT (binary_sha256)
            DO UPDATE SET ref_count = blob_objects.ref_count + EXCLUDED.ref_count
            RETURNING (xmax = 0) AS inserted_new
        )
        SELECT COUNT(*) FILTER (WHERE inserted_new)::int,
               COUNT(*) FILTER (WHERE NOT inserted_new)::int
          FROM upserted
        """
    )
    res = cur.fetchone()
    inserted_new = int(res[0]) if res is not None else 0
    deduped = int(res[1]) if res is not None else 0
    elapsed = time.perf_counter() - t0
    return BulkCopyStats("blob_objects", staged, elapsed), inserted_new, deduped


def rebuild_bm25_search_chunks_binary(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    bm25_seq: int,
    chunk_size_chars: int = DEFAULT_BM25_CHUNK_SIZE_CHARS,
    fetch_batch_size: int = 4_096,
) -> BulkCopyStats:
    """Deterministically rebuild BM25 ``search_chunks`` in ``O(batch)`` RAM via ``COPY BINARY``."""
    if type(chunk_size_chars) is not int or chunk_size_chars < 64:
        raise ValueError(f"chunk_size_chars must be an int >= 64, got {chunk_size_chars!r}")
    if type(fetch_batch_size) is not int or fetch_batch_size < 1:
        raise ValueError(f"fetch_batch_size must be an int >= 1, got {fetch_batch_size!r}")

    t0 = time.perf_counter()
    total_chunks = 0
    cur.execute(
        """
        DECLARE _pgc_bm25_src NO SCROLL CURSOR FOR
        SELECT ev.entity_id,
               ev.version,
               ev.entity_type,
               ev.parent_entity_id,
               COALESCE(p.title, '') AS parent_title,
               ev.actor_id,
               ev.commit_seq,
               ev.available_at,
               ev.superseded_seq,
               ev.superseded_available_at,
               ev.acl_tokens,
               ev.title,
               ev.body_text
          FROM entity_versions ev
          LEFT JOIN LATERAL (
              SELECT pe.title
                FROM entity_versions pe
               WHERE pe.company_id = ev.company_id
                 AND pe.entity_id = ev.parent_entity_id
                 AND pe.commit_seq <= ev.commit_seq
               ORDER BY pe.version DESC
               LIMIT 1
          ) p ON ev.parent_entity_id IS NOT NULL
         WHERE ev.company_id = %s
           AND ev.is_deleted = FALSE
         ORDER BY ev.entity_id COLLATE "C" ASC, ev.version ASC
        """,
        (company_id,),
    )
    try:
        fetch_stmt = sql.SQL("FETCH {} FROM _pgc_bm25_src").format(sql.Literal(fetch_batch_size))
        while True:
            cur.execute(fetch_stmt)
            batch_rows = cur.fetchall()
            if not batch_rows:
                break

            def _iter_batch(
                src: Sequence[tuple[Any, ...]] = batch_rows,
            ) -> Iterator[tuple[Any, ...]]:
                for (
                    eid,
                    ver,
                    etype,
                    parent_id,
                    parent_title,
                    actor_id,
                    cseq,
                    avail_at,
                    sup_seq,
                    sup_avail,
                    acl_toks,
                    title,
                    body_text,
                ) in src:
                    chunks = _split_chunks(str(body_text), chunk_size_chars)
                    for ordinal, (c_start, c_end, c_text) in enumerate(chunks):
                        yield (
                            company_id,
                            str(eid),
                            int(ver),
                            ordinal,
                            str(etype),
                            str(parent_id) if parent_id is not None else None,
                            str(parent_title),
                            str(actor_id),
                            int(cseq),
                            avail_at,
                            int(sup_seq) if sup_seq is not None else None,
                            sup_avail,
                            list(acl_toks),
                            c_start,
                            c_end,
                            str(title),
                            c_text,
                            None,
                        )

            b_stats = copy_table_binary(cur, "search_chunks", _iter_batch(), pre_coerced=True)
            total_chunks += b_stats.rows_copied
    finally:
        cur.execute("CLOSE _pgc_bm25_src")

    cur.execute(
        """
        INSERT INTO company_index_watermarks (company_id, bm25_seq, embed_seq, updated_at)
        VALUES (%s, %s, 0, now())
        ON CONFLICT (company_id)
        DO UPDATE SET bm25_seq = EXCLUDED.bm25_seq,
                      embed_seq = 0,
                      updated_at = now()
        """,
        (company_id, bm25_seq),
    )
    return BulkCopyStats("search_chunks", total_chunks, time.perf_counter() - t0)


__all__ = [
    "ARCHIVE_TABLE_COPY_TYPES",
    "DEFAULT_BM25_CHUNK_SIZE_CHARS",
    "HalfvecValue",
    "copy_entity_versions_binary",
    "copy_table_binary",
    "iter_validated_entity_versions",
    "rebuild_bm25_search_chunks_binary",
    "upsert_blob_objects_binary",
]
