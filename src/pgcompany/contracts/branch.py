"""Optional lightweight branch/overlay context reserved from Day 1 (TC-06 / Plan 04)."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True)
class BranchScope:
    """Optional isolated branch scope; ``None`` targets the primary world tables directly."""

    base_world_id: UUID
    base_snapshot_seq: int
    branch_id: str | None = None
