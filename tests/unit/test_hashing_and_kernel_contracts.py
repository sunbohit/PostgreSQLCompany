"""Offline unit tests for canonical JSON hashing and KernelCommand contracts (TC-06)."""

from __future__ import annotations

import math
import uuid
from datetime import UTC, datetime, timedelta, timezone

import pytest

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.hashing import canonical_json_bytes, canonical_sha256
from pgcompany.contracts.kernel import (
    EntityWrite,
    EventSpec,
    KernelCommand,
    ObligationWrite,
    ReservationSpec,
)
from pgcompany.contracts.observation import (
    NEUTRAL_UNAVAILABLE_MESSAGE,
    AccessDeniedError,
    AuthorizationUnavailableError,
)
from pgcompany.simulation.observe import _make_snippet


def test_canonical_sha256_is_key_order_independent_and_utc_normalized() -> None:
    dt_utc = datetime(2026, 9, 15, 14, 30, 0, tzinfo=UTC)
    dt_plus2 = datetime(2026, 9, 15, 16, 30, 0, tzinfo=timezone(timedelta(hours=2)))
    uid = uuid.UUID("11111111-2222-3333-4444-555555555555")

    a = {"b": 2, "a": {"dt": dt_utc, "id": uid}, "list": [1, 2]}
    b = {"list": [1, 2], "a": {"id": uid, "dt": dt_plus2}, "b": 2}

    assert canonical_json_bytes(a) == canonical_json_bytes(b)
    assert canonical_sha256(a) == canonical_sha256(b)
    assert canonical_sha256({"list": [2, 1]}) != canonical_sha256({"list": [1, 2]})


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_canonical_sha256_rejects_non_finite_floats(bad_val: float) -> None:
    with pytest.raises(ValueError, match="Non-finite float"):
        canonical_sha256({"metric": bad_val})


def test_canonical_sha256_rejects_naive_datetime() -> None:
    naive = datetime(2026, 9, 15, 14, 30, 0)  # noqa: DTZ001
    with pytest.raises(ValueError, match="Naive datetime"):
        canonical_sha256({"at": naive})


def test_kernel_command_validates_expected_versions_and_excludes_epoch_from_digest() -> None:
    wid = uuid.uuid4()
    ts = datetime(2026, 9, 15, 14, 15, tzinfo=UTC)
    ew = EntityWrite(
        entity_id="doc:meridian_plan",
        entity_type="document",
        title="Meridian Plan",
        body_text="Review date: 2026-09-28",
        acl_tokens=(1, 2),
        available_at=ts,
    )

    # Missing expected_versions entry must fail closed
    with pytest.raises(ValueError, match="expected_versions"):
        KernelCommand(
            company_id=wid,
            command_id="cmd-1",
            worker_epoch=1,
            actor_id="actor:maya",
            actor_kind="internal",
            origin_kind="actor",
            observed_seq=0,
            occurred_at=ts,
            tool_name="publish_document",
            expected_versions={},
            entity_writes=(ew,),
            events=(EventSpec("doc_published", ("doc:meridian_plan",)),),
        )

    cmd_e1 = KernelCommand(
        company_id=wid,
        command_id="cmd-1",
        worker_epoch=1,
        actor_id="actor:maya",
        actor_kind="internal",
        origin_kind="actor",
        observed_seq=0,
        occurred_at=ts,
        tool_name="publish_document",
        expected_versions={"doc:meridian_plan": 0},
        entity_writes=(ew,),
        events=(EventSpec("doc_published", ("doc:meridian_plan",)),),
    )
    cmd_e2 = KernelCommand(
        company_id=wid,
        command_id="cmd-1",
        worker_epoch=2,
        actor_id="actor:maya",
        actor_kind="internal",
        origin_kind="actor",
        observed_seq=0,
        occurred_at=ts,
        tool_name="publish_document",
        expected_versions={"doc:meridian_plan": 0},
        entity_writes=(ew,),
        events=(EventSpec("doc_published", ("doc:meridian_plan",)),),
    )
    assert cmd_e1.payload_sha256() == cmd_e2.payload_sha256()


def test_reservation_spec_rejects_non_positive_range_and_branch_scope_fields() -> None:
    ts = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="half-open"):
        ReservationSpec(
            reservation_id=uuid.uuid4(),
            resource_id="actor:maya",
            start_at=ts,
            end_at=ts,
            activity_kind="meeting",
            owner_event_id="evt-1",
        )

    scope = BranchScope(base_company_id=uuid.uuid4(), base_snapshot_seq=10)
    assert scope.branch_id is None


def test_obligation_done_requires_close_with_witness_and_neutral_acl_errors() -> None:
    with pytest.raises(ValueError, match="close_with_witness"):
        ObligationWrite(
            obligation_id="ob:1",
            owner_id="actor:maya",
            requester_id="actor:daniel",
            source_entity_id="doc:meridian_plan",
            obligation_kind="task",
            state="done",
            close_with_witness=False,
        )

    denied = AccessDeniedError(audit_reason="Private doc $145,000 owned by priya")
    assert str(denied) == NEUTRAL_UNAVAILABLE_MESSAGE
    assert "$145,000" not in str(denied)
    assert "priya" not in str(denied)

    auth_err = AuthorizationUnavailableError(audit_reason="PG timeout reading acl_token_dict")
    assert str(auth_err) == NEUTRAL_UNAVAILABLE_MESSAGE
    assert "acl_token_dict" not in str(auth_err)


def test_make_snippet_collapses_whitespace_and_truncates_cleanly() -> None:
    assert _make_snippet("  Hello\n\t  Project   Meridian  ") == "Hello Project Meridian"
    long_body = "word " * 80
    snippet = _make_snippet(long_body, max_chars=30)
    assert len(snippet) <= 30
    assert snippet.endswith("…")
