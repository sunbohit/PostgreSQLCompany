"""Offline unit tests for TC-P1 BranchScope slot bounds, fail-closed guards & R6 decoupling."""

from __future__ import annotations

import ast
import uuid
from pathlib import Path

import pytest

from pgcompany.contracts.branch import MAX_BRANCH_ID_LENGTH, OVERLAY_SLOT_COUNT, BranchScope
from pgcompany.contracts.kernel import UnsupportedBranchError
from pgcompany.store import _overlay_reads, overlay_adapter
from pgcompany.store.overlay_adapter import OVERLAY_TABLES, OverlayStoreAdapter

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_branch_scope_slot_id_and_branch_id_validation() -> None:
    cid = uuid.uuid4()
    s0 = BranchScope(base_company_id=cid, base_snapshot_seq=5, branch_id="r-01", slot_id=0)
    assert s0.is_isolated is True
    assert s0.slot_id == 0

    s_last = BranchScope(
        base_company_id=cid,
        base_snapshot_seq=5,
        branch_id="r-02",
        slot_id=OVERLAY_SLOT_COUNT - 1,
    )
    assert s_last.slot_id == OVERLAY_SLOT_COUNT - 1

    for bad_slot in (-1, OVERLAY_SLOT_COUNT, True):
        with pytest.raises(ValueError, match="slot_id"):
            BranchScope(base_company_id=cid, base_snapshot_seq=0, branch_id="ok", slot_id=bad_slot)

    with pytest.raises(ValueError, match="non-empty string"):
        BranchScope(base_company_id=cid, base_snapshot_seq=0, branch_id=" leading")
    with pytest.raises(ValueError, match="non-empty string"):
        BranchScope(base_company_id=cid, base_snapshot_seq=0, branch_id="trailing ")
    with pytest.raises(ValueError, match=str(MAX_BRANCH_ID_LENGTH)):
        BranchScope(
            base_company_id=cid,
            base_snapshot_seq=0,
            branch_id="x" * (MAX_BRANCH_ID_LENGTH + 1),
        )


def test_validate_branch_for_company_and_slot_validation_fail_closed() -> None:
    cid_a = uuid.uuid4()
    cid_b = uuid.uuid4()
    assert _overlay_reads.validate_branch_for_company(None, cid_a) is None
    assert (
        _overlay_reads.validate_branch_for_company(BranchScope(cid_a, 1, branch_id=None), cid_a)
        is None
    )

    iso_a = BranchScope(cid_a, 3, branch_id="br-a", slot_id=2)
    assert _overlay_reads.validate_branch_for_company(iso_a, cid_a) == iso_a

    with pytest.raises(UnsupportedBranchError, match="does not match"):
        _overlay_reads.validate_branch_for_company(iso_a, cid_b)

    for bad_slot in (-1, OVERLAY_SLOT_COUNT, False):
        with pytest.raises(ValueError, match="slot_id"):
            overlay_adapter._validate_slot_id(bad_slot)


def test_overlay_store_modules_have_zero_domains_or_path_b_dependencies() -> None:
    """Stop condition check: OverlayStoreAdapter stays strictly in store/ with 0 domains/ edits."""
    assert len(OVERLAY_TABLES) == 12
    assert hasattr(OverlayStoreAdapter, "truncate_slot")
    store_dir = _REPO_ROOT / "src" / "pgcompany" / "store"
    overlay_files = [
        store_dir / "_overlay_reads.py",
        store_dir / "_overlay_tool_reads.py",
        store_dir / "_overlay_writes.py",
        store_dir / "_overlay_tail_writes.py",
        store_dir / "_overlay_verify.py",
        store_dir / "overlay_adapter.py",
    ]
    forbidden = ("pgcompany.domains", "pgcompany.operations", "pgcompany.llm", "fastapi", "httpx")
    for p in overlay_files:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    assert not node.module.startswith(bad), f"{p.name} imported {node.module}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert not alias.name.startswith(bad), f"{p.name} imported {alias.name}"
