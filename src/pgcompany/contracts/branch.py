"""Optional lightweight branch/overlay context reserved from Day 1 (TC-06 / TC-P1 / Plan 04)."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

OVERLAY_SLOT_COUNT: int = 8
MAX_BRANCH_ID_LENGTH: int = 128


@dataclass(frozen=True)
class BranchScope:
    """Optional isolated branch scope; ``None`` targets the primary company tables directly.

    When ``branch_id`` is set, writes land exclusively in pre-created pooled ``UNLOGGED``
    overlay slot partitions (``slot_id`` in ``0..OVERLAY_SLOT_COUNT - 1``) with zero WAL
    amplification and zero per-rollout DDL.
    """

    base_company_id: UUID
    base_snapshot_seq: int
    branch_id: str | None = None
    slot_id: int = 0

    def __post_init__(self) -> None:
        if type(self.base_snapshot_seq) is not int or self.base_snapshot_seq < 0:
            raise ValueError(
                f"BranchScope.base_snapshot_seq must be a non-negative int, "
                f"got {self.base_snapshot_seq!r}"
            )
        if type(self.slot_id) is not int or not (0 <= self.slot_id < OVERLAY_SLOT_COUNT):
            raise ValueError(
                f"BranchScope.slot_id must be an int in [0, {OVERLAY_SLOT_COUNT - 1}], "
                f"got {self.slot_id!r}"
            )
        if self.branch_id is not None:
            if not self.branch_id.strip() or self.branch_id != self.branch_id.strip():
                raise ValueError(
                    "BranchScope.branch_id must be None or a non-empty string "
                    "(without surrounding whitespace)"
                )
            if len(self.branch_id) > MAX_BRANCH_ID_LENGTH:
                raise ValueError(f"BranchScope.branch_id length must be <= {MAX_BRANCH_ID_LENGTH}")

    @property
    def is_isolated(self) -> bool:
        return self.branch_id is not None


__all__ = ["MAX_BRANCH_ID_LENGTH", "OVERLAY_SLOT_COUNT", "BranchScope"]
