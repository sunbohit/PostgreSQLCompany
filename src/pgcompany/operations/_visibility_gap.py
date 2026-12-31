"""Thin re-export of pure ``READ ONLY`` Dual-Lens Visibility Gap Diff engine."""

from pgcompany.simulation._visibility_gap import (
    explain_visibility_gap,
    explain_visibility_gap_on_cursor,
)

__all__ = ["explain_visibility_gap", "explain_visibility_gap_on_cursor"]
