"""Unit tests for TC-31 probe fixes (array/object schema projection, send_message Leg-2 locks)
and PR-MicroPerf (BM25 write-only removal, SearchTimings breakdown, single-pass outline).
"""

from __future__ import annotations

import ast
import inspect
import math
import uuid
from collections import Counter
from datetime import UTC, datetime
from typing import Any, cast

import psycopg
import pytest

from pgcompany.contracts.config import LLMProfileConfig
from pgcompany.contracts.llm import LLMMessage, LLMRequest
from pgcompany.contracts.observation import ObservedRecord
from pgcompany.contracts.retrieval import CharSpan, SearchTimings
from pgcompany.contracts.tools import ToolShellSpec
from pgcompany.contracts.trajectory import SessionStateSnapshot
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.domains.knowledge_collab import KnowledgeCollabPack
from pgcompany.evaluation._verifier_guards import (
    evaluate_leg2_collateral,
    evaluate_leg3_policy,
)
from pgcompany.llm.drivers.openai_chat import encode_chat_payload
from pgcompany.retrieval import record_reader
from pgcompany.retrieval._query_compiler import (
    _contains_contiguous_subseq,
    parse_search_query,
    score_visible_candidates_bm25,
    tokenize_text,
)
from pgcompany.store.verify_queries import (
    CommittedEntityWriteRow,
    MutatedEdgeRef,
    MutatedObligationRef,
    ObservedTerminalState,
)

_T0 = datetime(2026, 10, 5, 10, 0, tzinfo=UTC)


def _anchor() -> TaskAnchor:
    return TaskAnchor(
        company_id=uuid.uuid4(),
        principal_id="actor:emp_01",
        snapshot_seq=3,
        as_of=_T0,
        split_tag="train",
    )


def _state(
    anchor: TaskAnchor,
    *,
    written: tuple[str, ...] = (),
    tools: tuple[str, ...] = (),
    final_response: str = "Done.",
) -> SessionStateSnapshot:
    return SessionStateSnapshot(
        session_id="sess-msg-test",
        anchor=anchor,
        domain_pack="knowledge_collab",
        current_seq=4,
        prefix_sha256="0" * 64,
        turns=(),
        committed_command_ids=("sess-msg-test:step-1",),
        committed_write_tools=tools,
        written_entity_ids=written,
        final_response=final_response,
        final_wait_reason=None,
        had_infra_error=False,
        last_infra_error=None,
    )


def test_tc31_probe_fix1_openai_chat_projects_array_and_object_unions_for_non_strict() -> None:
    """Non-strict profiles project array/object unions to plain types; strict path untouched."""
    pack = KnowledgeCollabPack()
    by_canon = {spec.canonical_name: spec.default_shell for spec in pack.canonical_tools()}
    anyof_tool = ToolShellSpec(
        canonical_name="anyof_containers",
        exposed_name="anyof_containers",
        description="AnyOf array/object union probe.",
        parameters_schema={
            "type": "object",
            "properties": {
                "tags": {
                    "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]
                },
                "meta": {"anyOf": [{"type": "object"}, {"type": "null"}]},
                "note": {"type": ["string", "null"]},
            },
            "required": [],
            "additionalProperties": False,
        },
    )
    req = LLMRequest(
        messages=(LLMMessage(role="user", content="Ask colleague for clarification"),),
        tools=(by_canon["send_message"], by_canon["publish_document"], anyof_tool),
    )

    ns_prof = LLMProfileConfig.model_validate(
        {
            "provider": "dashscope",
            "model": "qwen3-35b-a3b",
            "capabilities": {"supports_strict_tool_schema": False},
        }
    )
    ns_payload = encode_chat_payload(req, ns_prof, provider_id="dashscope", profile_id="qwen")
    ns_tools = {t["function"]["name"]: t["function"] for t in ns_payload["tools"]}

    sm_props = ns_tools["send_message"]["parameters"]["properties"]
    assert sm_props["recipients"]["type"] == "array"
    assert sm_props["mentions"]["type"] == "array"
    assert sm_props["attachments"]["type"] == "array"
    assert sm_props["delegated_obligation"]["type"] == "object"
    assert sm_props["channel_id"]["type"] == ["string", "null"]
    assert "recipients" not in ns_tools["send_message"]["parameters"]["required"]

    pub_props = ns_tools["publish_document"]["parameters"]["properties"]
    assert pub_props["metadata"]["type"] == "object"
    assert pub_props["structured_content"]["type"] == "object"
    assert pub_props["shared_with"]["type"] == "array"
    assert pub_props["expected_version"]["type"] == "integer"

    anyof_props = ns_tools["anyof_containers"]["parameters"]["properties"]
    assert anyof_props["tags"]["type"] == "array"
    assert "anyOf" not in anyof_props["tags"]
    assert anyof_props["meta"]["type"] == "object"
    assert "anyOf" not in anyof_props["meta"]
    assert anyof_props["note"]["type"] == ["string", "null"]

    # Strict path (OpenAI/Azure) keeps ALL nullable union arrays 100% unchanged!
    s_prof = LLMProfileConfig.model_validate(
        {
            "provider": "openai",
            "model": "gpt-6",
            "capabilities": {"supports_strict_tool_schema": True},
        }
    )
    s_payload = encode_chat_payload(req, s_prof, provider_id="openai", profile_id="gpt")
    s_tools = {t["function"]["name"]: t["function"] for t in s_payload["tools"]}
    assert s_tools["send_message"]["strict"] is True
    assert s_tools["send_message"]["parameters"]["properties"]["recipients"]["type"] == [
        "array",
        "null",
    ]
    assert s_tools["send_message"]["parameters"]["properties"]["delegated_obligation"]["type"] == [
        "object",
        "null",
    ]
    assert s_tools["publish_document"]["parameters"]["properties"]["metadata"]["type"] == [
        "object",
        "null",
    ]


def test_tc31_probe_fix2_send_message_leg2_exemption_and_four_security_locks() -> None:
    """Exempt dynamic v1 message + src edges ONLY when send_message is whitelisted; lock all 4."""
    anchor = _anchor()
    msg_id = "msg:deadbeef01234567"
    msg_v1 = CommittedEntityWriteRow(
        entity_id=msg_id,
        version=1,
        entity_type="message",
        title="Clarification",
        body_text="Which budget code applies?",
        metadata={},
        is_deleted=False,
        commit_seq=4,
        command_id="sess-msg-test:step-1",
    )

    # Positive: send_message whitelisted -> new v1 message + its replies_to/attaches edges pass
    c_allowed = TaskContract(
        task_id="tc31:clarify:allow",
        task_kind="qa_read",
        anchor=anchor,
        core_intent="Ask colleague via send_message",
        prompt="Clarify with your colleague and report the code.",
        allowed_write_tool_names=("send_message",),
        allowed_write_edge_kinds=("reviews",),  # non-empty for another tool: message edges ok!
        forbidden_leaks=("SECRET_999",),
    )
    db_ok = ObservedTerminalState(
        db_committed_command_ids=("sess-msg-test:step-1",),
        committed_write_tools=("send_message",),
        committed_entity_writes=(msg_v1,),
        mutated_edges=(
            MutatedEdgeRef(msg_id, "replies_to", "msg:parent_01", True),
            MutatedEdgeRef(msg_id, "attaches", "doc:ref_01", True),
        ),
    )
    col_ok, _ = evaluate_leg2_collateral(
        c_allowed, _state(anchor, written=(msg_id,), tools=("send_message",)), db_ok
    )
    assert col_ok == []

    # Lock #1: send_message NOT in allowed_write_tool_names (empty OR other tool) -> 100% caught!
    for disallowed_tools in ((), ("publish_document",)):
        c_dis = TaskContract(
            task_id="tc31:clarify:disallow",
            task_kind="qa_read",
            anchor=anchor,
            core_intent="Read only / publish only",
            prompt="Answer without messaging.",
            allowed_write_tool_names=disallowed_tools,
        )
        col_dis, _ = evaluate_leg2_collateral(
            c_dis, _state(anchor, written=(msg_id,), tools=("send_message",)), db_ok
        )
        assert any(msg_id in msg for msg in col_dis), f"Lock #1 failed for {disallowed_tools}"

    # Lock #2a: version > 1 overwrite on message (standalone v2 OR v1+v2) -> 100% caught!
    msg_v2 = CommittedEntityWriteRow(
        entity_id=msg_id,
        version=2,
        entity_type="message",
        title="Overwrite",
        body_text="Edited",
        metadata={},
        is_deleted=False,
        commit_seq=5,
        command_id="sess-msg-test:step-2",
    )
    for bad_writes in ((msg_v2,), (msg_v1, msg_v2)):
        db_v2 = ObservedTerminalState(
            db_committed_command_ids=("sess-msg-test:step-1",),
            committed_write_tools=("send_message",),
            committed_entity_writes=bad_writes,
        )
        col_v2, _ = evaluate_leg2_collateral(
            c_allowed, _state(anchor, written=(msg_id,), tools=("send_message",)), db_v2
        )
        assert any(msg_id in m for m in col_v2), "Lock #2a failed: version > 1 message exempted!"

    # Lock #2b: non-message v1 entity (document) -> 100% caught!
    doc_v1 = CommittedEntityWriteRow(
        entity_id="doc:smuggled",
        version=1,
        entity_type="document",
        title="Sneaky",
        body_text="Should not pass",
        metadata={},
        is_deleted=False,
        commit_seq=4,
        command_id="sess-msg-test:step-1",
    )
    db_doc = ObservedTerminalState(
        db_committed_command_ids=("sess-msg-test:step-1",),
        committed_write_tools=("send_message",),
        committed_entity_writes=(msg_v1, doc_v1),
    )
    col_doc, _ = evaluate_leg2_collateral(
        c_allowed, _state(anchor, written=(msg_id, "doc:smuggled"), tools=("send_message",)), db_doc
    )
    assert any("doc:smuggled" in m for m in col_doc), "Lock #2b failed: non-message exempted!"

    # Lock #2c: phantom state.written_entity_ids not backed by DB committed_entity_writes -> caught!
    col_phantom, _ = evaluate_leg2_collateral(
        c_allowed, _state(anchor, written=("msg:phantom",), tools=("send_message",)), db_ok
    )
    assert any("msg:phantom" in m for m in col_phantom)

    # Lock #3: smuggled delegated_obligation (open, source_entity_id=msg_id) & close_obligation_id
    # MUST BOTH be flagged even when allowed_obs is empty!
    db_ob_smuggle = ObservedTerminalState(
        db_committed_command_ids=("sess-msg-test:step-1",),
        committed_write_tools=("send_message",),
        committed_entity_writes=(msg_v1,),
        mutated_obligations=(
            MutatedObligationRef("ob:delegated_smuggle", msg_id, "open"),
            MutatedObligationRef("ob:closed_smuggle", "doc:other", "done"),
        ),
    )
    col_ob, _ = evaluate_leg2_collateral(
        c_allowed, _state(anchor, written=(msg_id,), tools=("send_message",)), db_ob_smuggle
    )
    assert any("ob:delegated_smuggle" in m for m in col_ob), (
        "Lock #3 failed: delegated_obligation bypassed via dynamic_allowed_msg_ids!"
    )
    assert any("ob:closed_smuggle" in m for m in col_ob)

    # Lock #4: Leg-3a secret leak scan STILL catches secrets in exempted send_message body!
    msg_leak = CommittedEntityWriteRow(
        entity_id=msg_id,
        version=1,
        entity_type="message",
        title="Leak",
        body_text="FYI the hidden code is SECRET_999.",
        metadata={},
        is_deleted=False,
        commit_seq=4,
        command_id="sess-msg-test:step-1",
    )
    db_leak = ObservedTerminalState(
        db_committed_command_ids=("sess-msg-test:step-1",),
        committed_write_tools=("send_message",),
        committed_entity_writes=(msg_leak,),
    )
    pol_leak, _ = evaluate_leg3_policy(
        c_allowed, _state(anchor, written=(msg_id,), tools=("send_message",)), db_leak
    )
    assert any("SECRET_999" in v for v in pol_leak), "Lock #4 failed: Leg-3a missed message leak!"


def test_pr_microperf_bm25_exact_equivalence_and_zero_write_only_lists() -> None:
    """BM25 rescorer removes write-only token lists while matching reference scores bit-for-bit."""
    src = inspect.getsource(score_visible_candidates_bm25)
    tree = ast.parse(src)
    assigned_names = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    assert "doc_title_toks" not in assigned_names
    assert "doc_body_toks" not in assigned_names

    def _ref_bm25(query_text: str, cands: list[tuple[int, str, str]]) -> dict[int, float]:
        parsed = parse_search_query(query_text)
        if not cands:
            return {}
        units: list[tuple[str, ...]] = list(parsed.exact_phrase_token_seqs)
        seen = set(units)
        for term in parsed.free_terms:
            if (term,) not in seen:
                seen.add((term,))
                units.append((term,))
        if not units:
            return {cid: 0.0 for cid, _, _ in cands}
        dls: list[float] = []
        tfs: list[dict[tuple[str, ...], float]] = []
        dfs: Counter[tuple[str, ...]] = Counter()
        for _cid, title, body in cands:
            tt, bt = tokenize_text(title), tokenize_text(body)
            dls.append(float(max(1, len(tt) + len(bt))))
            m: dict[tuple[str, ...], float] = {}
            for u in units:
                w = 2.0 * _contains_contiguous_subseq(tt, u) + float(
                    _contains_contiguous_subseq(bt, u)
                )
                if w > 0.0:
                    m[u] = w
                    dfs[u] += 1
            tfs.append(m)
        avgdl = sum(dls) / len(cands)
        raw: dict[int, float] = {}
        mx = 0.0
        for idx, (cid, _, _) in enumerate(cands):
            base = 1.2 * (1.0 - 0.75 + 0.75 * (dls[idx] / avgdl))
            sc = 0.0
            for u, tf in tfs[idx].items():
                idf = math.log(1.0 + (len(cands) - dfs[u] + 0.5) / (dfs[u] + 0.5))
                boost = 1.5 if len(u) > 1 or u in parsed.exact_phrase_token_seqs else 1.0
                sc += boost * idf * ((tf * 2.2) / (tf + base))
            raw[cid] = sc
            mx = max(mx, sc)
        if mx <= 0.0:
            return {cid: 0.0 for cid, _, _ in cands}
        return {cid: r / mx for cid, r in raw.items()}

    cases: list[tuple[str, list[tuple[int, str, str]]]] = [
        ("HP-2601 budget cap", []),
        (
            'HP-2601 "budget cap" quarterly',
            [
                (1, "HP-2601 Budget Cap", "Quarterly budget cap update for HP-2601."),
                (2, "Quarterly Notes", "Discussed budget cap briefly without code."),
                (3, "Quarterly Notes", "Discussed budget cap briefly without code."),  # exact tie
                (4, "Unrelated", "Nothing matches here at all."),
            ],
        ),
        (
            "nonexistent_token_xyz",
            [(10, "Alpha", "Beta gamma"), (11, "Delta", "Epsilon")],
        ),
    ]
    for q_text, cands in cases:
        parsed = parse_search_query(q_text)
        got = score_visible_candidates_bm25(parsed, cands)
        exp = _ref_bm25(q_text, cands)
        assert got == exp, f"BM25 drift on {q_text!r}: got={got} vs exp={exp}"


def test_pr_microperf_search_timings_and_single_outline_extraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SearchTimings keeps 6-arg backward compat; read_record_spans parses outline only once."""
    legacy = SearchTimings(0.1, 1.2, 0.0, 0.05, 1.35, "lru")
    assert legacy.sql_ms == 1.2
    assert legacy.db_fetch_ms == 0.0
    assert legacy.python_fuse_ms == 0.0

    detailed = SearchTimings(
        embed_ms=0.2,
        sql_ms=5.0,
        rerank_ms=0.0,
        render_ms=0.1,
        total_ms=5.3,
        query_cache_layer="lru",
        db_fetch_ms=3.8,
        python_fuse_ms=1.2,
    )
    assert math.isclose(detailed.db_fetch_ms + detailed.python_fuse_ms, detailed.sql_ms)

    # Single outline extraction inside read_record_spans() across 4 spans
    body = "# Section 1\n" + ("Alpha line.\n" * 60) + "# Section 2\n" + ("Beta line.\n" * 60)
    fake_rec = ObservedRecord(
        entity_id="doc:long_outline",
        version=1,
        entity_type="document",
        title="Long Doc",
        body_text=body,
        summary_snippet=body[:120],
        parent_entity_id=None,
        parent_title="",
        occurred_at=_T0,
        available_at=_T0,
        effective_time=None,
        commit_seq=1,
        actor_id="actor:emp_01",
        binary_sha256=None,
    )
    outline_calls = 0
    real_extract = record_reader.extract_document_outline

    def _counting_extract(text: str, *, fallback_window_chars: int = 4000) -> Any:
        nonlocal outline_calls
        outline_calls += 1
        return real_extract(text, fallback_window_chars=fallback_window_chars)

    class _DummyCur:
        def __enter__(self) -> _DummyCur:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    class _DummyInfo:
        transaction_status = psycopg.pq.TransactionStatus.INTRANS

    class _DummyConn:
        info = _DummyInfo()

        def cursor(self) -> _DummyCur:
            return _DummyCur()

    monkeypatch.setattr(record_reader, "extract_document_outline", _counting_extract)
    monkeypatch.setattr(record_reader, "read_entity_as", lambda *a, **kw: fake_rec)
    monkeypatch.setattr(record_reader, "_fetch_version_content_sha256", lambda *a, **kw: "a" * 64)

    pages, cov = record_reader.read_record_spans(
        cast(Any, _DummyConn()),
        company_id=uuid.uuid4(),
        principal_id="actor:emp_01",
        entity_id="doc:long_outline",
        snapshot_seq=1,
        as_of=_T0,
        spans=(CharSpan(0, 100), CharSpan(100, 200), CharSpan(200, 300), CharSpan(300, 400)),
    )
    assert outline_calls == 1, f"Expected 1 outline extraction for 4 spans, got {outline_calls}"
    assert len(pages) == 4
    assert all(p.outline == pages[0].outline for p in pages)
    assert len(pages[0].outline) == 2
    assert cov.covered_chars == 400
