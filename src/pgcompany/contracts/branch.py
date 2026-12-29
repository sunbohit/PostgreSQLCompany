"""Optional lightweight branch/overlay context reserved from Day 1 (TC-06 / Plan 04)."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True)
class BranchScope:
    """Optional isolated branch scope; ``None`` targets the primary company tables directly."""

    base_company_id: UUID
    base_snapshot_seq: int
    branch_id: str | None = None

    def __post_init__(self) -> None:
        if type(self.base_snapshot_seq) is not int or self.base_snapshot_seq < 0:
            raise ValueError(
                f"BranchScope.base_snapshot_seq must be a non-negative int, "
                f"got {self.base_snapshot_seq!r}"
            )
        if self.branch_id is not None and not self.branch_id.strip():
            raise ValueError("BranchScope.branch_id must be None or a non-empty string")

    @property
    def is_isolated(self) -> bool:
        return self.branch_id is not None
