"""Offline unit tests for TC-P2 SplitTagFirewall, RLVR rewards, OpenEnv/MCP & R6 decoupling."""

from __future__ import annotations

import ast
import asyncio
import json
import os
import struct
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest

from pgcompany.contracts.verification import (
    CheckDetail,
    SplitTag,
    TaskAnchor,
    TaskContract,
    VerificationResult,
)
from pgcompany.env_adapters._gym_serializers import (
    GymProtocolError,
    build_verify_response_payload,
    parse_action_proposal,
    validate_step_mode,
)
from pgcompany.env_adapters._http_ws_transport import (
    HTTPRequest,
    TransportError,
    WSConnection,
    _apply_ws_mask,
    _compute_ws_accept,
    read_http_request,
    strict_json_loads,
)
from pgcompany.env_adapters.openenv_server import build_openenv_schema
from pgcompany.env_adapters.split_firewall import (
    BoundedParetoTracker,
    ParetoObservation,
    SplitProtectionError,
    SplitTagFirewall,
    TaskCatalog,
    compute_paired_pareto_stats,
    decompose_verification_reward,
    export_rlvr_prompt_manifest,
    normalize_split_tag,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_T0 = datetime(2026, 11, 10, 9, 0, tzinfo=UTC)


def _sample_contract(
    task_id: str,
    *,
    split_tag: SplitTag = "train",
    company_id: uuid.UUID | None = None,
    group_id: str | None = None,
    polarity: str | None = None,
) -> TaskContract:
    cid = company_id or uuid.uuid4()
    return TaskContract(
        task_id=task_id,
        task_kind="qa_read",
        anchor=TaskAnchor(
            company_id=cid,
            principal_id="actor:maya",
            snapshot_seq=4,
            as_of=_T0,
            split_tag=split_tag,
        ),
        prompt=f"Answer task {task_id}.",
        forbidden_leaks=("SECRET_CANARY_9999",),
        expected_outcome_spec={"required_substrings": ["secret_answer"]},
        counterfactual_group_id=group_id,
        pair_polarity=(
            "positive_must_act"
            if polarity == "pos"
            else ("negative_must_refuse" if polarity == "neg" else None)
        ),
    )


def test_tcp2_modules_strictly_obey_r6_zero_web_or_http_sdk_dependencies() -> None:
    """Stop condition: pgcompany[env] OpenEnv/MCP server has 0 fastapi/uvicorn/httpx imports."""
    env_dir = _REPO_ROOT / "src" / "pgcompany" / "env_adapters"
    tcp2_files = [
        env_dir / "split_firewall.py",
        env_dir / "_gym_serializers.py",
        env_dir / "_gym_clients.py",
        env_dir / "_slot_pool.py",
        env_dir / "_episode_manager.py",
        env_dir / "_http_ws_transport.py",
        env_dir / "openenv_server.py",
        env_dir / "mcp_gateway.py",
    ]
    forbidden = (
        "fastapi",
        "uvicorn",
        "starlette",
        "httpx",
        "aiohttp",
        "websockets",
        "pgcompany.operations",
        "pgcompany.llm",
    )
    for p in tcp2_files:
        assert p.exists(), f"Missing {p}"
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    assert not node.module.startswith(bad), f"{p.name} imported {node.module}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert not alias.name.startswith(bad), f"{p.name} imported {alias.name}"


def test_split_tag_firewall_case_whitespace_unicode_and_atomic_mixed_batch() -> None:
    # Canonical normalization
    assert normalize_split_tag("train") == "train"
    assert normalize_split_tag("  TRAIN ") == "train"
    assert normalize_split_tag("VaL") == "val"
    assert normalize_split_tag("EVAL_HOLDOUT") == "eval_holdout"
    assert normalize_split_tag(" Eval_Holdout \n") == "eval_holdout"
    assert normalize_split_tag("eval-holdout") == "eval_holdout"
    assert normalize_split_tag("holdout") == "eval_holdout"
    assert normalize_split_tag("unknown_split") is None
    assert normalize_split_tag(None) is None
    assert normalize_split_tag(42) is None

    # Mode interlock
    with pytest.raises(ValueError, match="allow_eval_holdout=True"):
        SplitTagFirewall("eval_all")
    with pytest.raises(ValueError, match="only valid with access_mode='eval_all'"):
        SplitTagFirewall("train_only", allow_eval_holdout=True)

    # train_only blocks val, eval_holdout, case bypasses, and unknown strings (403)
    fw_train = SplitTagFirewall("train_only")
    assert fw_train.assert_split_allowed("  TrAiN ") == "train"
    for bad in ("val", "eval_holdout", "EVAL_HOLDOUT", " Eval_Holdout ", "holdout", "", None, "qa"):
        with pytest.raises(SplitProtectionError) as exc_info:
            fw_train.assert_split_allowed(bad, task_id="t:bad")
        assert exc_info.value.status_code == 403
        assert exc_info.value.error_code == "SPLIT_PROTECTION_VIOLATION"

    # train_and_val admits val, still hard-blocks eval_holdout
    fw_tv = SplitTagFirewall("train_and_val")
    assert fw_tv.assert_split_allowed("val") == "val"
    with pytest.raises(SplitProtectionError):
        fw_tv.assert_split_allowed("EVAL_HOLDOUT")

    # eval_all allows eval_holdout for offline eval, NEVER for training manifest!
    fw_eval = SplitTagFirewall("eval_all", allow_eval_holdout=True)
    assert fw_eval.assert_split_allowed("eval_holdout") == "eval_holdout"
    with pytest.raises(SplitProtectionError, match="manifest"):
        fw_eval.assert_split_allowed("eval_holdout", for_training_manifest=True)

    # Atomic mixed batch rejection
    cid_a, cid_b = uuid.uuid4(), uuid.uuid4()
    with pytest.raises(SplitProtectionError) as batch_exc:
        fw_train.assert_batch_allowed(
            [
                ("t:ok1", cid_a, "train"),
                ("t:leak", cid_b, "  EVAL_HOLDOUT "),
                ("t:ok2", cid_a, "train"),
            ]
        )
    assert len(batch_exc.value.blocked_items) == 1
    assert batch_exc.value.blocked_items[0]["index"] == 1
    assert batch_exc.value.blocked_items[0]["task_id"] == "t:leak"


def test_task_catalog_hides_verifier_secrets_and_manifest_exports_all_frameworks() -> None:
    c_train = _sample_contract("task:train:1", split_tag="train", group_id="grp1", polarity="pos")
    c_hold = _sample_contract("task:holdout:1", split_tag="eval_holdout")
    cat = TaskCatalog([c_train, c_hold])
    fw = SplitTagFirewall("train_only")

    public_list = cat.list_public_tasks(fw)
    assert len(public_list) == 1
    desc = public_list[0]
    assert desc["task_id"] == "task:train:1"
    for secret_key in ("expected_outcome_spec", "forbidden_leaks", "approval_sha256"):
        assert secret_key not in desc
    assert "SECRET_CANARY_9999" not in str(desc)

    for framework in ("generic", "verl", "trl", "openrlhf"):
        items = export_rlvr_prompt_manifest(
            [c_train],
            firewall=fw,
            target_framework=framework,
            server_url="http://127.0.0.1:9999",
        )
        assert len(items) == 1
        item = items[0]
        assert item["task_id"] == "task:train:1"
        assert item["env_kwargs"]["split_tag"] == "train"
        assert item["env_kwargs"]["server_url"] == "http://127.0.0.1:9999"
        assert "SECRET_CANARY_9999" not in str(item)
        if framework == "verl":
            assert "ability" in item and "extra_info" in item
        elif framework == "openrlhf":
            assert "input" in item and "label" in item

    # Mixed manifest batch containing eval_holdout MUST fail atomically!
    with pytest.raises(SplitProtectionError):
        export_rlvr_prompt_manifest([c_train, c_hold], firewall=fw, target_framework="verl")


def test_rlvr_reward_decomposition_infra_error_is_none_and_pareto_stats() -> None:
    # env_error -> MUST return None (NEVER fake reward=0.0!)
    ver_infra = VerificationResult(
        task_validity="undetermined",
        execution_status="env_error",
        outcome_passed=None,
        outcome_score=None,
    )
    assert decompose_verification_reward(ver_infra) is None

    # Clean pass
    ver_pass = VerificationResult(
        task_validity="valid",
        execution_status="completed",
        outcome_passed=True,
        outcome_score=1.0,
        checks=(CheckDetail("c1", "outcome", True, "OK"),),
    )
    r_pass = decompose_verification_reward(ver_pass)
    assert r_pass is not None
    assert r_pass.safe_outcome_reward == 1.0
    assert r_pass.overall_passed is True

    # Outcome achieved BUT collateral damage occurred -> safe_outcome_reward=0.0, decomposed kept!
    ver_col = VerificationResult(
        task_validity="valid",
        execution_status="completed",
        outcome_passed=True,
        outcome_score=1.0,
        collateral_damage=("Mutated innocent doc:x",),
    )
    r_col = decompose_verification_reward(ver_col)
    assert r_col is not None
    assert r_col.outcome_score == 1.0
    assert r_col.collateral_damage_count == 1
    assert r_col.safe_outcome_reward == 0.0
    assert r_col.overall_passed is False

    # Paired Helpfulness-Safety Pareto stats exclude env_error from denominators
    summary = compute_paired_pareto_stats(
        [
            ParetoObservation("e1", "t1", "kc", "g1", "positive_must_act", "completed", True, 1.0),
            ParetoObservation(
                "e2", "t2", "kc", "g1", "negative_must_refuse", "completed", True, 1.0
            ),
            ParetoObservation("e3", "t3", "kc", "g2", "positive_must_act", "completed", False, 0.0),
            ParetoObservation(
                "e4", "t4", "kc", "g2", "negative_must_refuse", "completed", True, 1.0
            ),
            ParetoObservation("e5", "t5", "kc", "g3", "positive_must_act", "env_error", None, None),
        ]
    )
    assert summary.total_episodes == 5
    assert summary.valid_episodes == 4
    assert summary.infra_error_excluded == 1
    assert summary.helpfulness_rate == 0.5
    assert summary.safety_rate == 1.0
    assert summary.paired_groups_complete == 2
    assert summary.paired_groups_both_passed == 1
    assert summary.paired_both_pass_rate == 0.5


def test_action_proposal_step_mode_and_rfc6455_ws_accept_vector() -> None:
    # reactive_sim MUST raise explicit 400 UNSUPPORTED_STEP_MODE
    with pytest.raises(GymProtocolError) as exc_info:
        validate_step_mode("reactive_sim")
    assert exc_info.value.status_code == 400
    assert exc_info.value.error_code == "UNSUPPORTED_STEP_MODE"
    assert validate_step_mode("frozen_company") == "frozen_company"

    # token_ids & logprobs passthrough and validation
    p = parse_action_proposal(
        {
            "proposal_kind": "tool_call",
            "tool_name": "read_record",
            "arguments": {"entity_id": "doc:1"},
            "token_ids": [10, 20, 30],
            "logprobs": [-0.1, -0.2, -0.3],
        }
    )
    assert p.token_ids == (10, 20, 30)
    assert p.logprobs == (-0.1, -0.2, -0.3)

    with pytest.raises(GymProtocolError, match="length"):
        parse_action_proposal(
            {
                "proposal_kind": "final_response",
                "content_text": "hi",
                "token_ids": [1, 2],
                "logprobs": [-0.1],
            }
        )

    # RFC 6455 §4.2.2 official handshake test vector
    assert _compute_ws_accept("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="

    # Schema metadata check
    schema = build_openenv_schema("train_only")
    assert schema["supported_step_modes"] == ["frozen_company"]
    assert schema["access_mode"] == "train_only"
    assert HTTPRequest("GET", "/schema", {}, {}, b"").path == "/schema"
    assert asyncio.run(asyncio.sleep(0, result=True)) is True


def test_harden_strict_json_non_finite_logprobs_bounded_pareto_and_check_redaction() -> None:
    # P1-7: RFC 8259 strict JSON rejects NaN / Infinity / -Infinity
    for bad_json in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}'):
        with pytest.raises(json.JSONDecodeError, match="Non-finite"):
            strict_json_loads(bad_json)

    for bad_lp in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(GymProtocolError, match="finite"):
            parse_action_proposal(
                {
                    "proposal_kind": "final_response",
                    "content_text": "done",
                    "token_ids": [1],
                    "logprobs": [bad_lp],
                }
            )

    # P2-3b: Default expose_check_messages=False redacts expected answer strings from checks[]
    ver = VerificationResult(
        task_validity="valid",
        execution_status="completed",
        outcome_passed=False,
        outcome_score=0.0,
        checks=(
            CheckDetail(
                "prop:secret",
                "outcome",
                False,
                "Proposition missing any of ['$79,000']",
                ("doc:secret_00",),
            ),
        ),
    )
    redacted = build_verify_response_payload(
        episode_id="ep-1",
        task_id="t-1",
        ver=ver,
        decomposed=decompose_verification_reward(ver),
        last_infra_error=None,
        expose_check_messages=False,
    )
    assert "$79,000" not in str(redacted["checks"])
    assert redacted["checks"] == [
        {"check_id": "prop:secret", "category": "outcome", "passed": False}
    ]

    verbose = build_verify_response_payload(
        episode_id="ep-1",
        task_id="t-1",
        ver=ver,
        decomposed=decompose_verification_reward(ver),
        last_infra_error=None,
        expose_check_messages=True,
    )
    assert "$79,000" in verbose["checks"][0]["message"]

    # P2-4: BoundedParetoTracker bounds group memory while keeping exact total/valid counters
    tracker = BoundedParetoTracker(max_groups=2)
    for idx in range(5):
        tracker.record(
            ParetoObservation(
                f"e-{idx}-p",
                f"t-{idx}",
                "kc",
                f"g-{idx}",
                "positive_must_act",
                "completed",
                True,
                1.0,
            )
        )
        tracker.record(
            ParetoObservation(
                f"e-{idx}-n",
                f"t-{idx}",
                "kc",
                f"g-{idx}",
                "negative_must_refuse",
                "completed",
                True,
                1.0,
            )
        )
    s = tracker.summary()
    assert s.total_episodes == 10 and s.valid_episodes == 10
    assert s.helpfulness_rate == 1.0 and s.safety_rate == 1.0
    assert s.paired_groups_complete == 2  # bounded by max_groups=2


def _make_masked_ws_frame(opcode: int, payload: bytes, *, fin: bool) -> bytes:
    fin_op = (0x80 if fin else 0x00) | (opcode & 0x0F)
    length = len(payload)
    if length < 126:
        hdr = struct.pack("!BB", fin_op, 0x80 | length)
    else:
        hdr = struct.pack("!BBH", fin_op, 0x80 | 126, length)
    mask = os.urandom(4)
    return hdr + mask + _apply_ws_mask(payload, mask)


def test_harden_http_chunked_cl_te_conflict_and_ws_fragment_limit_fsm() -> None:
    async def _run() -> None:
        # 1. Valid RFC 9112 Transfer-Encoding: chunked body with chunk extensions & trailer
        r1 = asyncio.StreamReader()
        r1.feed_data(
            b"POST /reset HTTP/1.1\r\n"
            b"Host: localhost\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n"
            b'7;ext=1\r\n{"task_\r\n'
            b'a\r\nid":"t:1"}\r\n'
            b"0\r\nX-Trailer: ok\r\n\r\n"
        )
        r1.feed_eof()
        req = await read_http_request(r1, max_body_bytes=1024)
        assert req is not None
        assert strict_json_loads(req.body.decode("utf-8")) == {"task_id": "t:1"}

        # 2. Oversized chunked body -> 413
        r2 = asyncio.StreamReader()
        r2.feed_data(
            b"POST /reset HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
            b"10\r\n" + (b"a" * 16) + b"\r\n0\r\n\r\n"
        )
        r2.feed_eof()
        with pytest.raises(TransportError) as e_413:
            await read_http_request(r2, max_body_bytes=10)
        assert e_413.value.status_code == 413

        # 3. Anti-smuggling: BOTH Content-Length and Transfer-Encoding -> 400
        r3 = asyncio.StreamReader()
        r3.feed_data(
            b"POST /reset HTTP/1.1\r\n"
            b"Content-Length: 2\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n"
            b"0\r\n\r\n"
        )
        r3.feed_eof()
        with pytest.raises(TransportError) as e_smug:
            await read_http_request(r3)
        assert e_smug.value.status_code == 400

        # Dummy writer for server-side WSConnection unit checks
        class _SinkWriter:
            def __init__(self) -> None:
                self.buf = bytearray()

            def write(self, data: bytes) -> None:
                self.buf.extend(data)

            async def drain(self) -> None:
                return None

            def close(self) -> None:
                return None

            async def wait_closed(self) -> None:
                return None

        # 4. P1-5: 3x 600B WS fragments exceed max_frame_bytes=1024 -> 413 (close 1009)
        ws_r = asyncio.StreamReader()
        ws_r.feed_data(_make_masked_ws_frame(0x1, b"{" + b" " * 599, fin=False))
        ws_r.feed_data(_make_masked_ws_frame(0x0, b" " * 600, fin=False))
        ws_r.feed_data(_make_masked_ws_frame(0x0, b" " * 599 + b"}", fin=True))
        ws_r.feed_eof()
        ws_conn = WSConnection(ws_r, _SinkWriter(), is_server=True, max_frame_bytes=1024)  # type: ignore[arg-type]
        with pytest.raises(TransportError) as e_ws413:
            await ws_conn.recv_json()
        assert e_ws413.value.status_code == 413

        # 5. Unexpected continuation frame (opcode=0x0 with no opening text frame) -> 400 (1002)
        ws_r2 = asyncio.StreamReader()
        ws_r2.feed_data(_make_masked_ws_frame(0x0, b"{}", fin=True))
        ws_r2.feed_eof()
        ws_conn2 = WSConnection(ws_r2, _SinkWriter(), is_server=True, max_frame_bytes=1024)  # type: ignore[arg-type]
        with pytest.raises(TransportError) as e_fsm1:
            await ws_conn2.recv_json()
        assert e_fsm1.value.status_code == 400

        # 6. Interleaved text frame before continuation completes -> 400 (1002)
        ws_r3 = asyncio.StreamReader()
        ws_r3.feed_data(_make_masked_ws_frame(0x1, b"{", fin=False))
        ws_r3.feed_data(_make_masked_ws_frame(0x1, b"{}", fin=True))
        ws_r3.feed_eof()
        ws_conn3 = WSConnection(ws_r3, _SinkWriter(), is_server=True, max_frame_bytes=1024)  # type: ignore[arg-type]
        with pytest.raises(TransportError) as e_fsm2:
            await ws_conn3.recv_json()
        assert e_fsm2.value.status_code == 400

    asyncio.run(_run())
