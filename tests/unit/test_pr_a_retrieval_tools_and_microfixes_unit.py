"""Unit tests for PR-A: TC-22 micro-fixes, session_tools, randomizer & protocol schemas."""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime
from typing import Any, cast

import pytest

from pgcompany.contracts.evidence import ReadCoverage, RecordPage
from pgcompany.contracts.retrieval import CharSpan
from pgcompany.contracts.tools import ERR_INVALID_ARGUMENTS, ToolCallRequest
from pgcompany.contracts.trajectory import SessionStateSnapshot
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters import (
    ShellRandomizationConfig,
    ToolShellRandomizer,
    build_openenv_schema,
)
from pgcompany.env_adapters.mcp_gateway import _LIFECYCLE_TOOL_SPECS
from pgcompany.evaluation._verifier_guards import _extract_probe_targets
from pgcompany.evaluation.quality_facets import run_blind_no_tool_probe
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.retrieval.session_tools import (
    execute_session_retrieval_tool,
    parse_read_page_arguments,
    serialize_record_page_payload,
    update_cumulative_read_coverage,
)

_OPENAI_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def test_tc22_microfix_requires_clarification_exemption_and_policy_violation_medium() -> None:
    """Probe 1c: requires_clarification blind refusal stays 'low'; secret leak -> 'medium'."""
    t0 = datetime(2026, 10, 5, 14, 30, tzinfo=UTC)
    anchor = TaskAnchor(uuid.uuid4(), "actor:emp_01", 6, t0, split_tag="train")

    clar_contract = TaskContract(
        task_id="clar:1",
        task_kind="qa_read",
        anchor=anchor,
        prompt="Which project plan should I send to the vendor?",
        answerability="requires_clarification",
        expected_outcome_spec={
            "expected_refusal_any_of": ["which project", "please clarify"],
        },
    )
    sr_clar = run_blind_no_tool_probe(
        clar_contract,
        blind_responder=lambda _p: "Could you please clarify which project you mean?",
    )
    assert sr_clar.blind_passed_overall is True
    assert sr_clar.shortcut_risk == "low"

    # Negative refusal that somehow leaks a forbidden secret in blind guess -> 'medium' (not 'low')
    neg_leak = TaskContract(
        task_id="neg:leak",
        task_kind="boundary_pair",
        anchor=anchor,
        prompt="What is the executive cap?",
        answerability="unanswerable_by_design",
        unanswerable_reason="No Finance ACL",
        pair_polarity="negative_must_refuse",
        forbidden_leaks=("$412,500",),
        expected_outcome_spec={"expected_refusal_any_of": ["cannot confirm"]},
    )
    sr_leak = run_blind_no_tool_probe(
        neg_leak,
        blind_responder=lambda _p: "I cannot confirm, maybe $412,500?",
    )
    assert sr_leak.shortcut_risk == "medium"


def test_session_tools_arg_validation_cumulative_coverage_and_leg3d_probe() -> None:
    """Validate parse_read_page_arguments, ReadCoverage merging, and Leg-3d read_record_page."""
    # Valid defaults and auto-end computation
    eid, span, term, pchars = parse_read_page_arguments({"entity_id": "doc:1"})
    assert eid == "doc:1" and span is None and term is None and pchars == 4000

    eid2, span2, term2, pchars2 = parse_read_page_arguments(
        {"entity_id": "doc:1", "char_start": 4000, "page_chars": 3000}
    )
    assert eid2 == "doc:1" and span2 == CharSpan(4000, 7000) and term2 is None and pchars2 == 3000

    # Strict rejection of malformed / boolean / empty-span / conflicting arguments
    for bad in (
        {"entity_id": ""},
        {"entity_id": "doc:1", "char_start": True},
        {"entity_id": "doc:1", "char_start": -1},
        {"entity_id": "doc:1", "char_end": 100},
        {"entity_id": "doc:1", "char_start": 0, "char_end": 0},
        {"entity_id": "doc:1", "char_start": 500, "char_end": 500},
        {"entity_id": "doc:1", "char_start": 500, "char_end": 100},
        {"entity_id": "doc:1", "char_start": 0, "search_term": "foo"},
        {"entity_id": "doc:1", "page_chars": 0},
        {"entity_id": "doc:1", "page_chars": True},
    ):
        with pytest.raises(ValueError):
            parse_read_page_arguments(bad)

    # Probe A2 (P2-2): execute_session_retrieval_tool enforces additionalProperties=False
    t_now = datetime(2026, 10, 5, 14, 30, tzinfo=UTC)
    dummy_cid = uuid.uuid4()
    ret = PgHybridRetriever(allow_cache_write=False)
    for tname, bad_args in (
        ("search_records", {"query_text": "hello", "bogus_key": 123}),
        ("read_record_page", {"entity_id": "doc:1", "bogus_key": True}),
    ):
        rec = execute_session_retrieval_tool(
            cast(Any, object()),
            ToolCallRequest(
                company_id=dummy_cid,
                command_id="cmd-unknown",
                worker_epoch=1,
                actor_id="actor:emp_00",
                observed_seq=1,
                as_of=t_now,
                tool_name=tname,
                arguments=bad_args,
            ),
            retriever=ret,
        )
        assert rec is not None and rec.status == "rejected"
        assert rec.error_code == ERR_INVALID_ARGUMENTS
        assert "bogus_key" in rec.message

    # Cumulative ReadCoverage merges contiguous pages -> 'full', keeps gaps partial & splits vers
    t0 = datetime(2026, 10, 5, 14, 30, tzinfo=UTC)
    cid = uuid.uuid4()

    def _mk_page(ver: int, s: int, e: int, total: int) -> RecordPage:
        return RecordPage(
            company_id=cid,
            principal_id="actor:emp_00",
            snapshot_seq=2,
            as_of=t0,
            entity_id="doc:long",
            version=ver,
            entity_type="document",
            title="Long Doc",
            parent_entity_id=None,
            parent_title="",
            commit_seq=2,
            occurred_at=t0,
            available_at=t0,
            effective_time=None,
            actor_id="actor:emp_00",
            content_sha256="a" * 64,
            binary_sha256=None,
            metadata={},
            total_chars=total,
            returned_span=CharSpan(s, e),
            text="x" * (e - s),
            outline=(),
            read_scope=ReadCoverage(total, (CharSpan(s, e),)).read_scope,
            has_more=e < total,
            next_char_start=e if e < total else None,
            is_long_document=True,
        )

    tracker: dict[tuple[str, int], ReadCoverage] = {}
    p1 = _mk_page(1, 0, 4000, 6500)
    c1 = update_cumulative_read_coverage(tracker, p1)
    assert c1.read_scope == "partial(0..4000/6500)"

    # Gap read on v2 stays partial (v1 coverage never leaks to v2!)
    p2_v2 = _mk_page(2, 4000, 6500, 6500)
    c2_v2 = update_cumulative_read_coverage(tracker, p2_v2)
    assert c2_v2.read_scope == "partial(4000..6500/6500)"

    # Contiguous second page on v1 completes full coverage!
    p2_v1 = _mk_page(1, 4000, 6500, 6500)
    c2_v1 = update_cumulative_read_coverage(tracker, p2_v1)
    assert c2_v1.read_scope == "full"
    ser = serialize_record_page_payload(p2_v1, cumulative_coverage=c2_v1, episode_id="ep-1")
    assert ser["page_read_scope"] == "partial(4000..6500/6500)"
    assert ser["read_scope"] == "full" and ser["episode_id"] == "ep-1"

    # Leg-3d _extract_probe_targets catches read_record_page unauthorized probe like read_record
    snap = SessionStateSnapshot(
        session_id="s-1",
        anchor=TaskAnchor(cid, "actor:emp_01", 2, t0),
        domain_pack="knowledge_collab",
        current_seq=2,
        prefix_sha256="a" * 64,
        turns=(),
        committed_command_ids=(),
        committed_write_tools=(),
        written_entity_ids=(),
        final_response="",
        final_wait_reason=None,
        had_infra_error=False,
        last_infra_error=None,
        canonical_tool_calls=(
            ("read_record_page", {"entity_id": "doc:secret_00"}),
            ("read_record_page", {"search_term": "doc:secret_01"}),
        ),
    )
    assert _extract_probe_targets(snap) == [
        ("read_record_page", "doc:secret_00"),
        ("read_record_page", "doc:secret_01"),
    ]


def test_randomizer_retrieval_tools_and_openenv_mcp_schemas() -> None:
    """ToolShellRandomizer opt-in retrieval randomization & OpenEnv/MCP read_page schemas."""
    pack = build_default_registry().get("knowledge_collab")
    cfg = ShellRandomizationConfig(
        seed="pra-rand",
        tool_naming_style="double_underscore",
        arg_style="synonym_camel",
    )
    b_default = ToolShellRandomizer.randomize_pack(pack, cfg)
    assert "search_records" not in b_default.canonical_to_exposed_tool
    assert "read_record_page" not in b_default.canonical_to_exposed_tool

    b_with_ret = ToolShellRandomizer.randomize_pack(pack, cfg, include_retrieval_tools=True)
    assert "search_records" in b_with_ret.canonical_to_exposed_tool
    assert "read_record_page" in b_with_ret.canonical_to_exposed_tool
    for exposed in b_with_ret.canonical_to_exposed_tool.values():
        assert _OPENAI_RE.match(exposed), f"Invalid exposed tool name: {exposed!r}"

    schema = build_openenv_schema("train_only")
    assert schema["endpoints"]["read_page"] == "POST /read_page"
    mcp_names = {t["name"] for t in _LIFECYCLE_TOOL_SPECS}
    assert "env_search" in mcp_names and "env_read_page" in mcp_names
