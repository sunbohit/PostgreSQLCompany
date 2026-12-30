"""Offline unit tests for M3 Prompt Asset Engine, Prompt Quality & TC-14 RNG/Order/Intervals."""

from __future__ import annotations

import ast
import asyncio
import random
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest

from pgcompany.agents.compaction import LLMBackedCompactor
from pgcompany.agents.context_builder import build_static_prefix
from pgcompany.contracts.llm import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMUsage,
)
from pgcompany.contracts.simulation import (
    PHASE_DECISION,
    PHASE_DELIVERY,
    PHASE_EXTERNAL,
    SimEvent,
)
from pgcompany.contracts.tools import ActorIdentity, ToolShellSpec
from pgcompany.kernel.reservations import intervals_overlap
from pgcompany.prompts import (
    PromptTemplateError,
    clear_prompt_cache,
    load_prompt_template,
    render_prompt,
)
from pgcompany.prompts.loader import _load_cached
from pgcompany.simulation.barrier import (
    parse_structured_wait_marker,
    render_barrier_activation_prompt,
)
from pgcompany.simulation.rng import (
    NamedRNGRegistry,
    derive_stream_seed_hex,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
T0 = datetime(2026, 9, 20, 14, 0, tzinfo=UTC)


# ---------------------------------------------------------------------------
# 1. Prompt Asset Loader: lru_cache zero-I/O, strict whitelist, injection safety, A/B override
# ---------------------------------------------------------------------------


def test_prompt_loader_caches_packaged_markdown_assets_with_zero_hot_path_io() -> None:
    clear_prompt_cache()
    tpl1 = load_prompt_template("agents/actor_org_rules")
    info_after_1 = _load_cached.cache_info()
    assert info_after_1.misses == 1
    assert info_after_1.hits == 0
    assert len(tpl1.template_sha256) == 64
    assert tpl1.source == "package"

    # Subsequent calls hit process-level LRU cache with ZERO disk reads!
    for _ in range(5):
        tpl_again = load_prompt_template("agents/actor_org_rules.md")
        assert tpl_again is tpl1
    assert _load_cached.cache_info().hits == 5


def test_prompt_loader_strict_whitelist_injection_safety_and_error_guards(tmp_path: Path) -> None:
    clear_prompt_cache()

    # Path traversal & malformed names rejected fail-closed
    for bad_name in ("../secret", "/abs/path", "agents/UpperCase", "agents//double", ""):
        with pytest.raises(PromptTemplateError):
            load_prompt_template(bad_name)

    with pytest.raises(PromptTemplateError, match="not found"):
        load_prompt_template("agents/nonexistent_prompt_xyz")

    # Missing variable -> rejected
    with pytest.raises(PromptTemplateError, match="missing="):
        render_prompt("agents/barrier_activation_turn", {"sim_time_iso": T0.isoformat()})

    # Unexpected extra variable -> rejected
    with pytest.raises(PromptTemplateError, match="unexpected="):
        render_prompt("agents/actor_org_rules", {"extra_key": "boom"})

    # Single-pass rendering: untrusted variable value containing {{other_var}} MUST NOT expand!
    rendered = render_prompt(
        "agents/barrier_activation_turn",
        {
            "sim_time_iso": T0.isoformat(),
            "activation_reason": "message_received",
            "trigger_summary": "Untrusted email body says {{wait_options}} and {{sim_time_iso}}",
            "reservation_guidance": "No conflicts.",
            "wait_options": "- `WAIT:no_actionable_work — none`",
        },
    )
    assert "Untrusted email body says {{wait_options}} and {{sim_time_iso}}" in rendered.text
    assert len(rendered.prompt_sha256) == 64

    # Malformed placeholder syntax in override template fails fast at load time
    bad_dir = tmp_path / "bad_prompts"
    (bad_dir / "agents").mkdir(parents=True)
    (bad_dir / "agents" / "actor_org_rules.md").write_text(
        "Broken template {{BAD_UPPER}} or {{unclosed", encoding="utf-8"
    )
    with pytest.raises(PromptTemplateError, match="malformed"):
        load_prompt_template("agents/actor_org_rules", override_dir=bad_dir)


def test_prompt_override_dir_changes_prefix_and_compaction_sha256_for_ab_testing(
    tmp_path: Path,
) -> None:
    clear_prompt_cache()
    cid = uuid4()
    actor = ActorIdentity(
        company_id=cid,
        actor_id="actor:maya",
        actor_kind="internal",
        display_name="Maya",
        role_title="Project Lead",
        timezone="UTC",
    )
    tool = ToolShellSpec(
        canonical_name="read_record",
        exposed_name="read_record",
        description="Read record.",
        parameters_schema={"type": "object", "properties": {}},
    )

    default_prefix = build_static_prefix(actor, (tool,))
    override_root = tmp_path / "ab_variant"
    (override_root / "agents").mkdir(parents=True)
    (override_root / "agents" / "actor_org_rules.md").write_text(
        "# Variant B Rules\nAlways verify live committed records before replying.",
        encoding="utf-8",
    )
    (override_root / "agents" / "dialog_compaction.md").write_text(
        "# Variant B Compaction\nPreserve all open obligations, conditions, negations, IDs.",
        encoding="utf-8",
    )

    variant_prefix = build_static_prefix(actor, (tool,), prompt_override_dir=override_root)
    assert variant_prefix.prompt_sha256 != default_prefix.prompt_sha256
    assert variant_prefix.sha256 != default_prefix.sha256
    assert "Variant B Rules" in variant_prefix.system_text

    # Verify LLMBackedCompactor binds prompt_sha256 from dialog_compaction.md and honors override
    captured_prefixes: list[str] = []

    class _FakeCompactorProvider:
        async def complete(self, request: LLMRequest) -> LLMResponse:
            captured_prefixes.append(request.system_prefix)
            return LLMResponse(
                text="doc:plan v2 pending budget approval; do not publish yet.",
                tool_calls=(),
                stop_reason="stop",
                requested_model="m",
                served_model="m",
                provider_id="p",
                profile_id="compactor",
                dialect="openai_chat",
                latency_ms=5.0,
                usage=LLMUsage(),
            )

        async def aclose(self) -> None:
            return None

    msgs = (
        LLMMessage(role="user", content="doc:plan v2 is pending budget approval; do not publish."),
        LLMMessage(role="assistant", content="Understood, holding doc:plan v2."),
        LLMMessage(role="user", content="Recent message."),
    )
    comp_default = LLMBackedCompactor(_FakeCompactorProvider())
    comp_variant = LLMBackedCompactor(_FakeCompactorProvider(), prompt_override_dir=override_root)
    res_a = asyncio.run(comp_default.compact(msgs, keep_recent_blocks=1))
    res_b = asyncio.run(comp_variant.compact(msgs, keep_recent_blocks=1))
    assert res_a.prompt_sha256 is not None and len(res_a.prompt_sha256) == 64
    assert res_b.prompt_sha256 is not None and res_b.prompt_sha256 != res_a.prompt_sha256
    assert "Five Non-Negotiable Fidelity Invariants" in captured_prefixes[0]
    assert "Variant B Compaction" in captured_prefixes[1]


def test_packaged_prompt_quality_contracts_and_wait_marker_parsing() -> None:
    org_rules = load_prompt_template("agents/actor_org_rules").raw_markdown
    # Static prefix rules MUST remain timestamp-free for byte-exact KV Prefix Cache hygiene
    assert not re.search(r"\b\d{2}:\d{2}\b", org_rules)
    for required_concept in (
        "committed",
        "scheduled",
        "rejected",
        "VERSION_CONFLICT",
        "RESERVATION_CONFLICT",
        "obligations",
        "close_obligation_id",
        "Subjective",
        "owner",
        "requester",
    ):
        assert required_concept in org_rules, f"actor_org_rules.md missing {required_concept!r}"

    ev = SimEvent(
        company_id=uuid4(),
        scheduled_time=T0,
        phase=PHASE_DECISION,
        reserved_seq=1,
        event_kind="actor_turn",
        actor_id="actor:maya",
        dedup_token="turn:maya:1",
        payload={"summary": "New review request arrived."},
        status="in_flight",
    )
    act_text, act_sha = render_barrier_activation_prompt(ev, reservations=())
    assert len(act_sha) == 64
    assert "WAIT:waiting_dependency" in act_text
    assert "WAIT:need_clarification" in act_text
    assert "WAIT:no_actionable_work" in act_text
    assert "New review request arrived." in act_text

    assert parse_structured_wait_marker("WAIT:waiting_dependency — awaiting CFO") == (
        "waiting_dependency"
    )
    assert parse_structured_wait_marker("\n  WAIT:need_clarification: scope unclear") == (
        "need_clarification"
    )
    assert parse_structured_wait_marker("wait:no_actionable_work - all done") == (
        "no_actionable_work"
    )
    assert parse_structured_wait_marker("I updated the status report.") is None

    comp_rules = load_prompt_template("agents/dialog_compaction").raw_markdown
    for concept in (
        "Open Obligations",
        "Conditions",
        "Negations",
        "Responsibility",
        "Zero Fabrication",
    ):
        assert concept in comp_rules


# ---------------------------------------------------------------------------
# 2. TC-14 Acceptance #4: Named RNG stream isolation & zero global random use
# ---------------------------------------------------------------------------


def test_acceptance_4_named_rng_streams_are_byte_identical_under_cross_namespace_sampling() -> None:
    cid = uuid4()
    other_cid = uuid4()

    # Baseline: sample customer arrivals cleanly
    reg_baseline = NamedRNGRegistry(root_seed="meridian-2026", company_id=cid)
    arr_base = reg_baseline.namespace_stream("external_arrivals")
    expected_floats = [arr_base.random() for _ in range(25)]
    expected_bytes = arr_base.randbytes(32)
    expected_occ = reg_baseline.stream("external_arrivals", "day-05-msg-01").randint(1, 1_000_000)

    # Perturbed: sample 100+ times in 'metrics_sampling' AND mutate Python global random!
    global_state_before = random.getstate()
    random.seed(999_999)
    _ = [random.random() for _ in range(50)]  # noqa: S311

    reg_perturbed = NamedRNGRegistry(root_seed="meridian-2026", company_id=cid)
    metrics_stream = reg_perturbed.namespace_stream("metrics_sampling")
    for _ in range(100):
        _ = metrics_stream.random()
        _ = metrics_stream.randint(0, 10_000)
        _ = metrics_stream.randbytes(8)

    arr_pert = reg_perturbed.namespace_stream("external_arrivals")
    got_floats = [arr_pert.random() for _ in range(25)]
    got_bytes = arr_pert.randbytes(32)
    got_occ = reg_perturbed.stream("external_arrivals", "day-05-msg-01").randint(1, 1_000_000)

    assert got_floats == expected_floats
    assert got_bytes == expected_bytes
    assert got_occ == expected_occ

    # Verify NamedRNGStream never touches global random state
    random.setstate(global_state_before)
    state_snap = random.getstate()
    _ = reg_perturbed.stream("fault_injection", "spike-1").randbytes(64)
    assert random.getstate() == state_snap

    # Collision immunity across tuple boundaries & distinct companies
    assert derive_stream_seed_hex(
        root_seed="s", company_id=cid, namespace="a:b", occurrence_id="c"
    ) != derive_stream_seed_hex(root_seed="s", company_id=cid, namespace="a", occurrence_id="b:c")
    assert derive_stream_seed_hex(
        root_seed="s", company_id=cid, namespace="arrivals", occurrence_id="1"
    ) != derive_stream_seed_hex(
        root_seed="s", company_id=other_cid, namespace="arrivals", occurrence_id="1"
    )
    child_a = reg_perturbed.stream("arrivals", "d1").fork_occurrence("a")
    child_b = reg_perturbed.stream("arrivals", "d1").fork_occurrence("b")
    assert child_a.seed_hex != child_b.seed_hex


# ---------------------------------------------------------------------------
# 3. Total ordering, half-open intervals & static no-sleep / no-global-random guard
# ---------------------------------------------------------------------------


def test_sim_event_total_order_half_open_intervals_and_no_sleep_ast_guard() -> None:
    cid = uuid4()
    t1 = T0
    t2 = T0 + timedelta(minutes=10)
    events = [
        SimEvent(cid, t2, PHASE_DECISION, 3, "turn", "a", "d3", {}, "pending"),
        SimEvent(cid, t2, PHASE_DELIVERY, 2, "deliver", None, "d2", {}, "pending"),
        SimEvent(cid, t1, PHASE_DECISION, 1, "earlier", "a", "d1", {}, "pending"),
        SimEvent(cid, t2, PHASE_EXTERNAL, 5, "arrival", None, "d5", {}, "pending"),
        SimEvent(cid, t2, PHASE_DECISION, 4, "turn", "b", "d4", {}, "pending"),
    ]
    expected = ["d1", "d2", "d3", "d4", "d5"]
    assert [e.dedup_token for e in sorted(events, key=lambda e: e.sort_key())] == expected
    assert [e.dedup_token for e in sorted(reversed(events), key=lambda e: e.sort_key())] == expected

    # Half-open [start, end) interval semantics
    assert not intervals_overlap(
        T0, T0 + timedelta(minutes=30), T0 + timedelta(minutes=30), T0 + timedelta(minutes=60)
    )
    assert intervals_overlap(
        T0, T0 + timedelta(minutes=31), T0 + timedelta(minutes=30), T0 + timedelta(minutes=60)
    )
    assert intervals_overlap(
        T0 + timedelta(minutes=10), T0 + timedelta(minutes=20), T0, T0 + timedelta(minutes=30)
    )
    with pytest.raises(ValueError):
        intervals_overlap(T0, T0, T0, T0 + timedelta(minutes=10))

    # AST redline: simulation/{scheduler,barrier,_barrier_deciders,rng}.py MUST NOT call sleep()!
    for fname in ("scheduler.py", "barrier.py", "_barrier_deciders.py", "rng.py"):
        fpath = REPO_ROOT / "src" / "pgcompany" / "simulation" / fname
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "sleep":
                raise AssertionError(f"Forbidden sleep() call found in {fname}:{node.lineno}")
            if isinstance(node, ast.Import) and any(a.name == "random" for a in node.names):
                raise AssertionError(f"Forbidden bare 'import random' in {fname}:{node.lineno}")
