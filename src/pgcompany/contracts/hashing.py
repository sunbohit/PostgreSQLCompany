"""Canonical JSON serialization and SHA-256 hashing contracts (TC-06).

Guarantees identical digests regardless of dict key insertion order, rejects non-standard
JSON numbers (``NaN``, ``Infinity``, ``-Infinity``), and normalizes ``datetime`` values to
UTC ISO-8601 so cross-timezone equivalent instants produce identical fingerprints.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping
from datetime import UTC, date, datetime
from enum import Enum
from typing import Any
from uuid import UUID


def _normalize_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float cannot be canonically hashed: {value!r}")
        return value
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError(f"Naive datetime cannot be canonically hashed: {value!r}")
        return value.astimezone(UTC).isoformat().replace("+00:00", "Z")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Enum):
        return _normalize_value(value.value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _normalize_value(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(f"Canonical JSON mapping keys must be str, got {type(k).__name__}")
            normalized[k] = _normalize_value(v)
        return normalized
    if isinstance(value, (list, tuple)):
        return [_normalize_value(item) for item in value]
    raise TypeError(f"Unsupported type for canonical JSON hashing: {type(value).__name__}")


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize ``obj`` to deterministic UTF-8 JSON bytes (sorted keys, compact, no NaN)."""
    normalized = _normalize_value(obj)
    text = json.dumps(
        normalized,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return text.encode("utf-8")


def canonical_sha256(obj: Any) -> str:
    """Return 64-character lowercase hex SHA-256 digest of ``canonical_json_bytes(obj)``."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()
