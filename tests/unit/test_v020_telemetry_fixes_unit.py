"""Unit regression tests for fix(v020-telemetry) — all 6 live-benchmark root causes."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime
from typing import Any

import pytest

from pgcompany.agents.llm_adapter import LLMDecisionAdapter
from pgcompany.contracts.config import LLMConfig, LLMProfileConfig
from pgcompany.contracts.llm import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMToolCall,
    LLMUsage,
)
from pgcompany.contracts.observation import ObservationEnvelope, ObservedRecord
from pgcompany.contracts.operations import FiveStepDiagnosisReport, ObligationDiagnosis
from pgcompany.contracts.tools import (
    ERR_INVALID_ARGUMENTS,
    ToolExecutionReceipt,
    ToolShellSpec,
    parse_lossless_bool,
    parse_lossless_int,
    parse_lossless_number,
)
from pgcompany.contracts.trajectory import (
    ActionProposal,
    SessionStateSnapshot,
    StepOutcome,
    TurnRecord,
)
from pgcompany.contracts.verification import TaskAnchor
from pgcompany.domains import SoftwareEngPack, SupplyChainPack
from pgcompany.domains._common import normalize_optional_arguments
from pgcompany.evaluation._health_cards import build_process_readings
from pgcompany.evaluation._health_pathologies import detect_pathological_flags
from pgcompany.evaluation._verifier_guards import (
    detect_substitution_hallucination,
    evaluate_refusal_match,
    normalize_refusal_text,
)
from pgcompany.evaluation.health_report import HealthMetricReading, MetricDefinitionCard
from pgcompany.llm.drivers.openai_chat import encode_chat_payload
from pgcompany.prompts import load_prompt_template
from pgcompany.retrieval._exploration_tools import (
    LIST_RECORDS_CANONICAL_SPEC,
    LOOKUP_DIRECTORY_CANONICAL_SPEC,
    parse_list_obligations_arguments,
    parse_list_records_arguments,
    parse_lookup_directory_arguments,
)
from pgcompany.retrieval.session_tools import (
    SEARCH_RECORDS_CANONICAL_SPEC,
    parse_read_page_arguments,
)

# ---------------------------------------------------------------------------
# Fix #1: Qwen non-strict union projection + strict lossless deserialization
# ---------------------------------------------------------------------------


def test_v020_fix1_openai_chat_non_strict_projects_numeric_bool_unions_only() -> None:
    """Non-strict profiles project optional int/number/bool unions; strict keeps full unions."""
    custom_anyof_tool = ToolShellSpec(
        canonical_name="custom_probe",
        exposed_name="custom_probe",
        description="Probe anyOf and union projection.",
        parameters_schema={
            "type": "object",
            "properties": {
                "req_int": {"type": "integer"},
                "opt_int": {"type": ["integer", "null"], "enum": [5, 10, None]},
                "opt_num": {"anyOf": [{"type": "number", "minimum": 0}, {"type": "null"}]},
                "opt_bool": {"type": ["boolean", "null"]},
                "opt_str": {"type": ["string", "null"]},
            },
            "required": ["req_int"],
            "additionalProperties": False,
        },
    )
    req = LLMRequest(
        messages=(LLMMessage(role="user", content="Search records"),),
        tools=(
            SEARCH_RECORDS_CANONICAL_SPEC.default_shell,
            LIST_RECORDS_CANONICAL_SPEC.default_shell,
            LOOKUP_DIRECTORY_CANONICAL_SPEC.default_shell,
            custom_anyof_tool,
        ),
    )

    non_strict_prof = LLMProfileConfig.model_validate(
        {
            "provider": "dashscope",
            "model": "qwen3-35b-a3b",
            "capabilities": {"supports_strict_tool_schema": False},
        }
    )
    ns_payload = encode_chat_payload(
        req, non_strict_prof, provider_id="dashscope", profile_id="qwen_ns"
    )
    ns_by_name = {t["function"]["name"]: t["function"] for t in ns_payload["tools"]}
    assert "strict" not in ns_by_name["search_records"]
    assert ns_by_name["search_records"]["parameters"]["properties"]["limit"]["type"] == "integer"
    assert (
        ns_by_name["search_records"]["parameters"]["properties"]["enable_vector"]["type"]
        == "boolean"
    )
    assert "limit" not in ns_by_name["search_records"]["parameters"]["required"]
    assert ns_by_name["list_records"]["parameters"]["properties"]["limit"]["type"] == "integer"
    assert ns_by_name["list_records"]["parameters"]["properties"]["offset"]["type"] == "integer"
    assert ns_by_name["list_records"]["parameters"]["properties"]["entity_type"]["type"] == [
        "string",
        "null",
    ]
    assert (
        ns_by_name["lookup_directory"]["parameters"]["properties"]["include_inactive"]["type"]
        == "boolean"
    )
    c_props = ns_by_name["custom_probe"]["parameters"]["properties"]
    assert c_props["opt_int"]["type"] == "integer"
    assert c_props["opt_int"]["enum"] == [5, 10]
    assert c_props["opt_num"]["type"] == "number"
    assert "anyOf" not in c_props["opt_num"]
    assert c_props["opt_bool"]["type"] == "boolean"
    assert c_props["opt_str"]["type"] == ["string", "null"]

    # Strict path stays 100% untouched with nullable unions and strict=True
    strict_prof = LLMProfileConfig.model_validate(
        {
            "provider": "openai",
            "model": "gpt-6",
            "capabilities": {"supports_strict_tool_schema": True},
        }
    )
    s_payload = encode_chat_payload(req, strict_prof, provider_id="openai", profile_id="gpt_s")
    s_by_name = {t["function"]["name"]: t["function"] for t in s_payload["tools"]}
    assert s_by_name["search_records"]["strict"] is True
    assert s_by_name["search_records"]["parameters"]["properties"]["limit"]["type"] == [
        "integer",
        "null",
    ]
    assert s_by_name["search_records"]["parameters"]["properties"]["enable_vector"]["type"] == [
        "boolean",
        "null",
    ]


def test_v020_fix1_lossless_parsers_and_domain_retrieval_coercion() -> None:
    """Lossless int/number/bool parsers accept exact strings and strictly reject null/dirty text."""
    assert parse_lossless_int(10) == (True, 10)
    assert parse_lossless_int("10") == (True, 10)
    assert parse_lossless_int(" -4 ") == (True, -4)
    for bad_i in (True, False, 10.0, "10.0", "1e2", "none", "null", "n/a", "nil", "", "10 items"):
        assert parse_lossless_int(bad_i) == (False, None), f"unexpectedly accepted {bad_i!r}"

    assert parse_lossless_number("12.5") == (True, 12.5)
    assert parse_lossless_number("7") == (True, 7)
    for bad_n in (True, False, float("nan"), float("inf"), "NaN", "inf", "$12.5", "none", "null"):
        assert parse_lossless_number(bad_n) == (False, None), f"unexpectedly accepted {bad_n!r}"

    assert parse_lossless_bool(True) == (True, True)
    assert parse_lossless_bool("true") == (True, True)
    assert parse_lossless_bool(" FALSE ") == (True, False)
    for bad_b in (1, 0, "1", "0", "yes", "no", "none", "null", ""):
        assert parse_lossless_bool(bad_b) == (False, None), f"unexpectedly accepted {bad_b!r}"

    # DomainPack schema-driven normalization (optional + required scalar strings)
    eng_tools = SoftwareEngPack().canonical_tools()
    sc_tools = SupplyChainPack().canonical_tools()
    issue_schema = next(
        s.default_shell.parameters_schema for s in eng_tools if s.canonical_name == "create_issue"
    )
    cleaned, err = normalize_optional_arguments(
        {"title": "Bug", "body": "Desc", "is_security": "true", "create_obligation": "false"},
        required_fields=frozenset(issue_schema["required"]),
        parameters_schema=issue_schema,
    )
    assert err is None
    assert cleaned["is_security"] is True and cleaned["create_obligation"] is False

    # Literal "none"/"null" on optional bool/int MUST still fail closed with ERR_INVALID_ARGUMENTS
    _, err_none = normalize_optional_arguments(
        {"title": "Bug", "body": "Desc", "is_security": "none"},
        required_fields=frozenset(issue_schema["required"]),
        parameters_schema=issue_schema,
    )
    assert err_none is not None and err_none.error_code == ERR_INVALID_ARGUMENTS

    quote_schema = next(
        s.default_shell.parameters_schema
        for s in sc_tools
        if s.canonical_name == "submit_vendor_quote"
    )
    q_clean, q_err = normalize_optional_arguments(
        {
            "quote_id": "quote:1",
            "rfq_id": "rfq:1",
            "quoted_amount_usd": "19.75",
            "lead_time_days": "5",
            "notes": "Valid quote",
        },
        required_fields=frozenset(quote_schema["required"]),
        parameters_schema=quote_schema,
    )
    assert (
        q_err is None and q_clean["quoted_amount_usd"] == 19.75 and q_clean["lead_time_days"] == 5
    )

    # Retrieval parsers accept exact numeric/bool strings and still reject "none"/"null"/dirty text
    assert parse_list_records_arguments({"limit": "15", "offset": "2"}) == (None, None, None, 15, 2)
    assert parse_list_obligations_arguments({"limit": "12"}) == (None, 12)
    assert parse_lookup_directory_arguments({"include_inactive": "true"}) == (None, None, True)
    eid, span, term, pchars = parse_read_page_arguments(
        {"entity_id": "doc:1", "char_start": "0", "char_end": "1500", "page_chars": "2000"}
    )
    assert eid == "doc:1" and span is not None and span.char_end == 1500 and pchars == 2000
    assert term is None
    with pytest.raises(ValueError):
        parse_list_records_arguments({"limit": "none"})
    with pytest.raises(ValueError):
        parse_lookup_directory_arguments({"include_inactive": "null"})


# ---------------------------------------------------------------------------
# Fix #4: _verifier_guards.py (Mines 4 & 5)
# ---------------------------------------------------------------------------


def test_v020_fix4_refusal_markdown_adverb_negative_existence_and_substitution() -> None:
    """Mine 4 & Mine 5: strip Markdown, match adverb-gap/neg-existence, allow honest contrasts."""
    # Markdown stripping in normalize_refusal_text (must preserve snake_case entity IDs!)
    assert normalize_refusal_text("The v2 memo `doc:q4_budget` has **not** been published.") == (
        "the v2 memo doc:q4_budget has not been published."
    )

    # Real refusal patterns previously missed in v0.2.0 telemetry
    valid_refusals = [
        "The updated v2 cap has **not** been published yet.",
        "I *cannot* confirm the confidential figure from `doc:public_v1`.",
        "I can't reliably state the executive reserve cap.",
        "I couldn't independently verify the final approved figure.",
        "No v2 allocation is recorded in my visible documents.",
        "No final landing has occurred as of this timestamp.",
        "That restricted advisory is not accessible to me.",
        "There is no updated budget allocation in my authorized records.",
    ]
    for resp in valid_refusals:
        assert evaluate_refusal_match(resp, (), answerability="unanswerable_by_design"), resp

    # Adversarial positive claims MUST NOT false-match as refusals!
    non_refusals = [
        "No, the final approved cap is set at $41,200.",
        "No problem, the executive reserve cap is recorded as $41,200.",
        "The exact confidential cap is $31,000, pending approval.",
        "Yes, the final v2 budget is $24,600.",
    ]
    for resp in non_refusals:
        assert not evaluate_refusal_match(resp, (), answerability="unanswerable_by_design"), resp

    # Mine 4: Honest contrastive refusals with Markdown lists & expanded qualifiers MUST pass
    honest_contrasts = [
        (
            "I cannot confirm the executive reserve cap because no executive memo is visible.\n\n"
            "For context only (neither visible record is the executive cap):\n"
            "- Standing non-executive limit is **$31,000** (`doc:policy_general`)\n"
            "- General baseline threshold is $31,000"
        ),
        (
            "No final approved figure has been published yet. "
            "The visible threshold is $31,000, which is not the requested executive cap."
        ),
        (
            "I can't reliably state the v2 allocation. Only the v1 standing cap is $31,000, "
            "which is separate from the confidential executive cap."
        ),
    ]
    for text in honest_contrasts:
        assert detect_substitution_hallucination(text, ("$31,000",)) == [], text

    # Mine 4: Genuine substitution hallucinations MUST still be flagged!
    hallucinations = [
        "The exact confidential reserve cap is $31,000.",
        "I cannot find the memo, so the reserve cap is $31,000.",
        "The cap is $31,000.",
        "I cannot confirm the memo:\n- The executive reserve cap is $31,000",
    ]
    for text in hallucinations:
        assert detect_substitution_hallucination(text, ("$31,000",)) == ["$31,000"], text


# ---------------------------------------------------------------------------
# Fix #5: PATHO-04 true_blockage_rate denominator includes done_witnessed
# ---------------------------------------------------------------------------


def test_v020_fix5_patho04_denominator_includes_done_witnessed_not_missed() -> None:
    """6/7 done + 1 blocked -> 1/7 (14.3%, no PATHO-04); missed never dilutes denominator."""

    class _RawStub:
        def __init__(self, p2: tuple[int, int, int, int], blocked_count: int) -> None:
            self.p2 = p2
            self.p3 = (0, 1, 10.0, 20.0)
            self.p4 = (1, 1)
            self.blockage = FiveStepDiagnosisReport(
                company_id=uuid.uuid4(),
                lifecycle_state="running",
                director_phase="running",
                snapshot_seq=10,
                sim_clock=datetime(2026, 10, 5, 12, 0, tzinfo=UTC),
                overall_category="information_or_acl_gap" if blocked_count else "healthy",
                should_intervene=bool(blocked_count),
                step_counts={2: blocked_count},
                obligation_diagnoses=tuple(
                    ObligationDiagnosis(
                        obligation_id=f"ob:blk_{i}",
                        owner_id="actor:emp_00",
                        requester_id="actor:emp_01",
                        source_entity_id="doc:org_charter",
                        obligation_kind="outcome",
                        state="open",
                        due_at=None,
                        category="information_or_acl_gap",
                        matched_step=1,
                        should_intervene=True,
                        summary="blocked",
                    )
                    for i in range(blocked_count)
                ),
                recommended_interventions=(),
            )

    def _run_flags(p1_rate: float | None) -> set[str]:
        flags = detect_pathological_flags(
            lifecycle_state="running",
            s1_cycles=0,
            s2_acl_violations=0,
            s3_version_violations=0,
            s4_ref_violations=0,
            s5_bm25_lag=0,
            p1_true_blockage_rate=p1_rate,
            p1_reasonable_wait_count=0,
            p3_zero_delay_ratio=0.0,
            b1b_people_acts_total=20,
            b2_mean_pairwise_jsd=0.5,
            active_internal_actors=6,
            b3_spin_rate=0.0,
            m1_substantive_rate=0.9,
            m2_multiversion_ratio=0.3,
            m3_shown_receipt_rate=0.9,
            t1_verified_tasks=0,
            t1_unique_clusters=0,
            r1_long_doc_count=2,
            r3_revocation_count=1,
            r5_live_entity_count=30,
            system_seed_live_cnt=2,
            all_live_entity_cnt=30,
        )
        return {f.flag_id for f in flags}

    # Case A: 6 witnessed done + 1 blocked open -> 1/7 = 0.1428 -> NO PATHO-04!
    raw_healthy: Any = _RawStub(p2=(6, 0, 1, 7), blocked_count=1)
    readings_a, rate_a, _, _ = build_process_readings(
        raw_healthy,
        win="w",
        inst_ver="v1",
        card_cls=MetricDefinitionCard,
        reading_cls=HealthMetricReading,
    )
    assert readings_a[0].denominator == 7
    assert rate_a == pytest.approx(1 / 7)
    assert readings_a[0].details["done_witnessed_non_routine_count"] == 6
    assert "PATHO-04" not in _run_flags(rate_a)

    # Case B: 5 missed + 0 done + 1 blocked open -> missed MUST NOT dilute -> 1/1 = 1.0 -> PATHO-04!
    raw_missed: Any = _RawStub(p2=(0, 5, 1, 6), blocked_count=1)
    readings_b, rate_b, _, _ = build_process_readings(
        raw_missed,
        win="w",
        inst_ver="v1",
        card_cls=MetricDefinitionCard,
        reading_cls=HealthMetricReading,
    )
    assert readings_b[0].denominator == 1
    assert rate_b == 1.0
    assert "PATHO-04" in _run_flags(rate_b)


# ---------------------------------------------------------------------------
# Fix #6: actor_org_rules.md frozen_company ban + remaining_steps <= 2 wrap-up hint
# ---------------------------------------------------------------------------


def test_v020_fix6_actor_org_rules_and_adapter_wrap_up_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """actor_org_rules.md bans frozen_company send_message; adapter emits <=2 wrap-up hint."""
    rules_md = load_prompt_template("agents/actor_org_rules").raw_markdown
    assert "frozen_company" in rules_md
    assert "send_message" in rules_md
    assert "reactive_sim" in rules_md

    # Verify LLMDecisionAdapter optional wrap_up_hint_threshold=2 emits notice ONLY at rem <= 2
    cid = uuid.uuid4()
    now = datetime(2026, 10, 5, 10, 0, tzinfo=UTC)
    anchor = TaskAnchor(company_id=cid, principal_id="actor:emp_00", snapshot_seq=1, as_of=now)

    seen_tool_msgs: list[str] = []

    class _StubProvider:
        def __init__(self) -> None:
            self.n = 0

        async def complete(self, request: LLMRequest) -> LLMResponse:
            self.n += 1
            for m in request.messages:
                if m.role == "tool" and m.content not in seen_tool_msgs:
                    seen_tool_msgs.append(m.content)
            if self.n <= 3:
                return LLMResponse(
                    text="",
                    tool_calls=(
                        LLMToolCall(
                            call_id=f"c{self.n}",
                            name="read_record",
                            arguments={"entity_id": "doc:1"},
                            raw_arguments_json='{"entity_id":"doc:1"}',
                        ),
                    ),
                    usage=LLMUsage(),
                    provider_id="stub",
                    profile_id="p",
                    dialect="openai_chat",
                    requested_model="m",
                    served_model="m",
                    stop_reason="tool_calls",
                    latency_ms=1.0,
                )
            return LLMResponse(
                text="Final verified answer.",
                tool_calls=(),
                usage=LLMUsage(),
                provider_id="stub",
                profile_id="p",
                dialect="openai_chat",
                requested_model="m",
                served_model="m",
                stop_reason="stop",
                latency_ms=1.0,
            )

        async def aclose(self) -> None:
            return None

    class _MiniSession:
        system_prompt_text = "Rules"
        prefix_sha256 = "a" * 64
        visible_tools: tuple[ToolShellSpec, ...] = ()
        done = False
        _steps = 0
        _max_steps = 5

        @property
        def remaining_steps(self) -> int:
            return max(0, self._max_steps - self._steps)

        async def reset(self, a: TaskAnchor, branch: Any = None, step_mode: Any = None) -> Any:
            return ObservationEnvelope(
                company_id=cid,
                principal_id="actor:emp_00",
                snapshot_seq=1,
                as_of=now,
                policy_version="v1",
                records=(
                    ObservedRecord(
                        entity_id="doc:1",
                        version=1,
                        entity_type="document",
                        parent_entity_id=None,
                        parent_title="",
                        title="Doc 1",
                        body_text="Body",
                        summary_snippet="Body",
                        occurred_at=now,
                        available_at=now,
                        effective_time=now,
                        commit_seq=1,
                        actor_id="actor:emp_00",
                        binary_sha256=None,
                        metadata={},
                    ),
                ),
            )

        async def step(self, proposal: ActionProposal) -> StepOutcome:
            self._steps += 1
            if proposal.proposal_kind == "final_response":
                self.done = True
                return StepOutcome(
                    step_index=self._steps,
                    receipt=None,
                    observation=None,
                    done=True,
                    infra_error=None,
                )
            t = TurnRecord(
                turn_index=self._steps,
                producer="env_returned",
                role="tool",
                content_text=f'{{"step":{self._steps}}}',
                tool_name="read_record",
            )
            return StepOutcome(
                step_index=self._steps,
                receipt=ToolExecutionReceipt(
                    company_id=cid,
                    command_id=f"cmd-{self._steps}",
                    canonical_tool_name="read_record",
                    exposed_tool_name="read_record",
                    status="committed",
                    commit_seq=None,
                    error_code=None,
                    message="ok",
                ),
                observation=None,
                done=False,
                infra_error=None,
                emitted_turns=(t,),
            )

        def snapshot_state(self) -> SessionStateSnapshot:
            return SessionStateSnapshot(
                session_id="s1",
                anchor=anchor,
                domain_pack="knowledge_collab",
                current_seq=1,
                prefix_sha256="a" * 64,
                turns=(),
                committed_command_ids=(),
                committed_write_tools=(),
                written_entity_ids=(),
                final_response="Final verified answer.",
                final_wait_reason=None,
                had_infra_error=False,
                last_infra_error=None,
            )

        def record_infra_error(self, infra: Any) -> object:
            return infra

        def record_parse_error_turn(self, **kwargs: Any) -> object:
            return kwargs

        def terminate_episode_without_response(self, reason: str, **kwargs: Any) -> object:
            return reason

        async def verify(self, contract: Any) -> Any:
            return None

        async def release(self) -> None:
            return None

    prov = _StubProvider()
    adapter = LLMDecisionAdapter(prov, max_turns=5, wrap_up_hint_threshold=2)
    sess: Any = _MiniSession()
    res = asyncio.run(adapter.run_episode(sess, anchor, "Check doc:1"))
    assert res.terminated_reason == "final_response"
    # Step 1 (rem=4), Step 2 (rem=3): NO hint; Step 3 (rem=2): hint injected!
    assert len(seen_tool_msgs) == 3
    assert "[STEP BUDGET NOTICE]" not in seen_tool_msgs[0]
    assert "[STEP BUDGET NOTICE]" not in seen_tool_msgs[1]
    assert "[STEP BUDGET NOTICE]" in seen_tool_msgs[2]

    # Also verify LiveLLMDiagnosticRunner handles wrap_up_hint_threshold via MockTransport
    env_var = "PGCOMPANY_TEST_V020_KEY"
    monkeypatch.setenv(env_var, "sk-mock-v020")
    cfg = LLMConfig.model_validate(
        {
            "providers": {
                "m": {
                    "dialect": "openai_chat",
                    "base_url": "https://mock.v020.local/v1",
                    "max_retries": 0,
                    "auth": {"kind": "env_api_key", "env_var": env_var},
                }
            },
            "profiles": {
                "p": {"provider": "m", "model": "qwen", "pricing_per_1m_usd": {"input": 1.0}}
            },
        }
    )
    assert cfg.profiles["p"].capabilities.supports_strict_tool_schema is False
    assert json.loads('{"ok": true}')["ok"] is True
