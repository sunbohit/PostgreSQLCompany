"""Exhaustive offline unit tests for TC-28: nullable schemas, literal sentinels, closures & shel."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from pgcompany.contracts.observation import ObservedRecord
from pgcompany.contracts.tools import (
    ERR_INVALID_ARGUMENTS,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    ActorIdentity,
    AuthorizedEntityHead,
    GroupInfo,
    ObligationSnapshot,
    RecipientCandidate,
    RecipientResolution,
    is_forbidden_crud_tool_name,
)
from pgcompany.domains import build_default_registry
from pgcompany.domains._common import (
    LITERAL_NULL_SENTINELS,
    OPTIONAL_REF_ID_FIELDS,
    compile_optional_obligation_closure,
    make_optional_fields_nullable_schema,
    normalize_optional_arguments,
)
from pgcompany.domains.knowledge_collab.pack import KnowledgeCollabPack
from pgcompany.domains.software_eng.pack import SoftwareEngPack
from pgcompany.domains.supply_chain.pack import SupplyChainPack
from pgcompany.env_adapters._mcp_tool_schemas import LIFECYCLE_TOOL_SPECS
from pgcompany.env_adapters.shell_randomizer import (
    ArgStyle,
    NamingStyle,
    ShellRandomizationConfig,
    ToolShellRandomizer,
)
from pgcompany.retrieval.session_tools import (
    SESSION_RETRIEVAL_CANONICAL_TOOLS,
    parse_list_obligations_arguments,
    parse_list_records_arguments,
    parse_lookup_directory_arguments,
    parse_read_page_arguments,
)

T0 = datetime(2026, 9, 15, 10, 0, tzinfo=UTC)


@dataclass
class _FakeCtx:
    actor: ActorIdentity
    as_of: datetime = T0
    company_id: uuid.UUID = field(default_factory=uuid.uuid4)
    command_id: str = "cmd-tc28-unit"
    worker_epoch: int = 1
    observed_seq: int = 5
    origin_kind: Any = "actor"
    heads: dict[str, AuthorizedEntityHead] = field(default_factory=dict)
    records: dict[str, ObservedRecord] = field(default_factory=dict)
    obligations: dict[str, ObligationSnapshot] = field(default_factory=dict)
    groups: dict[str, GroupInfo] = field(default_factory=dict)
    group_members: set[tuple[str, str]] = field(default_factory=set)
    recipients: dict[str, RecipientResolution] = field(default_factory=dict)
    actor_tokens: dict[str, int] = field(default_factory=lambda: {"actor:a": 10, "actor:b": 11})
    internal_token: int = 1
    existing_blobs: set[str] = field(default_factory=set)

    def resolve_recipient(self, ref: str) -> RecipientResolution:
        return self.recipients.get(ref, RecipientResolution(status="not_found", query=ref))

    def read_authorized_entity(self, entity_id: str) -> ObservedRecord | None:
        return self.records.get(entity_id)

    def fetch_authorized_entity_head(self, entity_id: str) -> AuthorizedEntityHead | None:
        return self.heads.get(entity_id)

    def entity_exists_any_version(self, entity_id: str) -> bool:
        return entity_id in self.heads or entity_id in self.records

    def has_case_insensitive_path_conflict(
        self,
        path: str,
        *,
        exclude_entity_id: str | None = None,
        parent_entity_id: str | None = None,
    ) -> bool:
        return False

    def get_group_info(self, group_id: str) -> GroupInfo | None:
        return self.groups.get(group_id)

    def is_actor_in_group(self, actor_id: str, group_id: str) -> bool:
        return (actor_id, group_id) in self.group_members

    def get_actor_token(self, actor_id: str) -> int | None:
        return self.actor_tokens.get(actor_id)

    def get_internal_token(self) -> int | None:
        return self.internal_token

    def freeze_mail_group_tokens(self, group_id: str) -> tuple[int, ...]:
        return (self.internal_token,)

    def fetch_obligation(self, obligation_id: str) -> ObligationSnapshot | None:
        return self.obligations.get(obligation_id)

    def blob_exists(self, binary_sha256: str) -> bool:
        return binary_sha256 in self.existing_blobs

    def fetch_actor_identity(self, actor_id: str) -> ActorIdentity | None:
        return self.actor if actor_id == self.actor.actor_id else None

    def list_child_entity_heads(
        self,
        parent_entity_id: str,
        *,
        entity_types: Any = None,
    ) -> tuple[AuthorizedEntityHead, ...]:
        return ()


def _assert_schema_optional_fields_nullable(tool_label: str, schema: dict[str, Any]) -> None:
    """Assert EVERY non-required field is nullable, has NO minLength on string|null, and
    includes None inside enum when enum is declared."""
    props = schema.get("properties", {})
    assert isinstance(props, dict), f"{tool_label}: properties must be a dict"
    required = set(schema.get("required") or ())

    for pname, pdef in props.items():
        assert isinstance(pdef, dict), f"{tool_label}.{pname}: property def must be dict"
        if pname in required:
            continue
        ptype = pdef.get("type")
        assert isinstance(ptype, list) and "null" in ptype, (
            f"{tool_label}.{pname}: optional property must allow null in type, got {ptype!r}"
        )
        if "string" in ptype:
            assert "minLength" not in pdef, (
                f"{tool_label}.{pname}: ['string', 'null'] MUST NOT carry minLength ({pdef!r})"
            )
        if "enum" in pdef:
            assert None in pdef["enum"], (
                f"{tool_label}.{pname}: optional enum must include None, got {pdef['enum']!r}"
            )


def test_tc28_a2_all_30_canonical_5_session_11_mcp_tools_nullable_schema_scanner() -> None:
    """Acceptance #2 (automated scanner): ALL 30 DomainPack canonical tools + 5 session
    exploration/retrieval tools + 11 MCP tools enforce defensive nullable schemas, and every
    canonical tool accepts explicit JSON null on all optional fields without type errors."""
    reg = build_default_registry()
    total_domain_tools = 0
    for pack_id in reg.list_packs():
        pack = reg.get(pack_id)
        for spec in pack.canonical_tools():
            total_domain_tools += 1
            _assert_schema_optional_fields_nullable(
                f"{pack_id}.{spec.canonical_name}",
                spec.default_shell.parameters_schema,
            )
    assert total_domain_tools == 30

    assert len(SESSION_RETRIEVAL_CANONICAL_TOOLS) == 5
    for spec in SESSION_RETRIEVAL_CANONICAL_TOOLS:
        _assert_schema_optional_fields_nullable(
            f"session.{spec.canonical_name}",
            spec.default_shell.parameters_schema,
        )

    assert len(LIFECYCLE_TOOL_SPECS) == 11
    for mcp_tool in LIFECYCLE_TOOL_SPECS:
        _assert_schema_optional_fields_nullable(
            f"mcp.{mcp_tool['name']}",
            mcp_tool["inputSchema"],
        )

    # Nested anyOf normalization helper check
    nested = make_optional_fields_nullable_schema(
        {
            "type": "object",
            "properties": {
                "req": {"type": "string", "minLength": 1},
                "opt_str": {"type": "string", "minLength": 1},
                "opt_enum": {"type": "string", "enum": ["a", "b"]},
                "opt_union": {"type": ["string", "integer"]},
            },
            "required": ["req"],
        }
    )
    assert nested["properties"]["req"]["type"] == "string"
    assert nested["properties"]["req"]["minLength"] == 1
    assert nested["properties"]["opt_str"] == {"type": ["string", "null"]}
    assert nested["properties"]["opt_enum"] == {
        "type": ["string", "null"],
        "enum": ["a", "b", None],
    }
    assert nested["properties"]["opt_union"]["type"] == ["string", "integer", "null"]

    # Smoke-test every single canonical tool with explicit None on ALL optional properties
    cid = uuid.uuid4()
    actor = ActorIdentity(
        company_id=cid,
        actor_id="actor:a",
        actor_kind="internal",
        display_name="Alice",
        role_title="Lead",
        timezone="UTC",
        profile={
            "capabilities": [
                "budget_approver",
                "group_admin",
                "release_manager",
                "oncall_scheduler",
                "procurement_approver",
            ]
        },
    )
    ctx = _FakeCtx(actor=actor, company_id=cid)
    for pack_id in reg.list_packs():
        pack = reg.get(pack_id)
        for spec in pack.canonical_tools():
            schema = spec.default_shell.parameters_schema
            req_fields = frozenset(str(x) for x in (schema.get("required") or ()))
            all_opt_null: dict[str, Any] = {
                pname: None for pname in schema["properties"] if pname not in req_fields
            }
            # normalize_optional_arguments strips every optional None cleanly
            cleaned, err = normalize_optional_arguments(all_opt_null, required_fields=req_fields)
            assert err is None and cleaned == {}
            # Compiling with explicit None for all optional fields must never raise an exception
            res = pack.compile_tool(ctx, spec.canonical_name, all_opt_null)
            assert res.kind in ("rejected", "read", "command")


def test_tc28_a2_ref_id_normalization_literal_sentinel_rejection_and_read_page_fix() -> None:
    """Acceptance #2: Whitelisted optional ref IDs normalize '' -> None, reject literal
    'none'/'null'/'n/a'/'nil' with clear ERR_INVALID_ARGUMENTS (never UNAUTHORIZED_ACTION),
    leave required & free-text fields untouched, and fix read_record_page (0, None, term)."""
    # 1. Empty/whitespace on whitelisted optional ref IDs normalizes to None
    for ref_key in sorted(OPTIONAL_REF_ID_FIELDS):
        cleaned, err = normalize_optional_arguments({ref_key: "   "}, required_fields=())
        assert err is None and ref_key not in cleaned

    # 2. Literal sentinels on whitelisted optional ref IDs fail closed with exact message
    for raw_bad in ("none", "None", "NULL", "n/a", "N/A", "nil", "  NiL  "):
        cleaned, err = normalize_optional_arguments(
            {"close_obligation_id": raw_bad}, required_fields=()
        )
        assert err is not None
        assert err.error_code == ERR_INVALID_ARGUMENTS
        assert f"Omit 'close_obligation_id' or pass JSON null instead of literal '{raw_bad}'" in (
            err.error_message
        )

    # 3. Required fields and free-text fields are NEVER swallowed or falsely rejected!
    cleaned_req, err_req = normalize_optional_arguments(
        {"group_id": "none", "entity_id": ""},
        required_fields=("group_id", "entity_id"),
    )
    assert err_req is None
    assert cleaned_req == {"group_id": "none", "entity_id": ""}

    cleaned_txt, err_txt = normalize_optional_arguments(
        {"body": "none", "note": "N/A", "reason": "null", "merge_note": "nil", "title": "None"},
        required_fields=("body",),
    )
    assert err_txt is None
    assert cleaned_txt == {
        "body": "none",
        "note": "N/A",
        "reason": "null",
        "merge_note": "nil",
        "title": "None",
    }

    # 4. merge_pull_request(close_obligation_id="none") -> ERR_INVALID_ARGUMENTS (NOT UNAUTHORIZED)
    cid = uuid.uuid4()
    alice = ActorIdentity(
        company_id=cid,
        actor_id="actor:a",
        actor_kind="internal",
        display_name="Alice",
        role_title="Staff Eng",
        timezone="UTC",
    )
    pr_head = AuthorizedEntityHead(
        entity_id="pr:415",
        version=2,
        entity_type="pull_request",
        parent_entity_id=None,
        parent_title="",
        title="Fix auth",
        body_text="Approved PR",
        metadata={
            "status": "approved",
            "author_id": "actor:b",
            "approvals": ["actor:a"],
            "required_approvals": 1,
            "linked_issue_ids": [],
        },
        acl_tokens=(1, 10),
        content_sha256="a" * 64,
        available_at=T0,
        binary_sha256=None,
        actor_id="actor:b",
    )
    ctx = _FakeCtx(actor=alice, company_id=cid, heads={"pr:415": pr_head})
    se_pack = SoftwareEngPack()

    rej_none = se_pack.compile_tool(
        ctx, "merge_pull_request", {"pr_id": "pr:415", "close_obligation_id": "none"}
    )
    assert rej_none.kind == "rejected"
    assert rej_none.error_code == ERR_INVALID_ARGUMENTS
    assert "Omit 'close_obligation_id' or pass JSON null instead of literal 'none'" in (
        rej_none.error_message
    )

    ok_null = se_pack.compile_tool(
        ctx,
        "merge_pull_request",
        {"pr_id": "pr:415", "close_obligation_id": None, "merge_note": None},
    )
    assert ok_null.kind == "command" and ok_null.command is not None
    assert ok_null.command.obligation_writes == ()

    ok_empty = se_pack.compile_tool(
        ctx, "merge_pull_request", {"pr_id": "pr:415", "close_obligation_id": ""}
    )
    assert ok_empty.kind == "command" and ok_empty.command is not None
    assert ok_empty.command.obligation_writes == ()

    # 5. read_record_page (char_start=0, char_end=None, search_term="<non-empty>") fix
    assert parse_read_page_arguments(
        {"entity_id": "doc:1", "char_start": 0, "char_end": None, "search_term": "exception"}
    ) == ("doc:1", None, "exception", 4000)
    # Free-text search_term="null" is legitimately allowed (searching code for literal "null")!
    assert parse_read_page_arguments({"entity_id": "doc:1", "search_term": "null"}) == (
        "doc:1",
        None,
        "null",
        4000,
    )
    with pytest.raises(ValueError, match="at most one"):
        parse_read_page_arguments({"entity_id": "doc:1", "char_start": 25, "search_term": "x"})
    with pytest.raises(ValueError, match="at most one"):
        parse_read_page_arguments(
            {"entity_id": "doc:1", "char_start": 0, "char_end": 100, "search_term": "x"}
        )

    # 6. Exploration tools argument parsers (nullable defaults + literal sentinel rejection)
    assert parse_list_records_arguments({}) == (None, None, None, 25, 0)
    assert parse_list_records_arguments(
        {
            "entity_type": None,
            "status": None,
            "parent_entity_id": "  ",
            "limit": None,
            "offset": None,
        }
    ) == (None, None, None, 25, 0)
    assert parse_list_records_arguments(
        {
            "entity_type": "pull_request",
            "status": "open",
            "parent_entity_id": "sp:1",
            "limit": 10,
            "offset": 5,
        }
    ) == ("pull_request", "open", "sp:1", 10, 5)
    for bad_lr in (
        {"parent_entity_id": "none"},
        {"entity_type": "null"},
        {"status": "N/A"},
        {"limit": 0},
        {"limit": 101},
        {"limit": True},
        {"offset": -1},
        {"entity_type": 42},
    ):
        with pytest.raises(ValueError):
            parse_list_records_arguments(bad_lr)

    assert parse_list_obligations_arguments({}) == (None, 25)
    assert parse_list_obligations_arguments({"state": "ALL", "limit": 50}) == ("all", 50)
    for bad_lo in ({"state": "none"}, {"state": "bogus"}, {"limit": 0}, {"limit": False}):
        with pytest.raises(ValueError):
            parse_list_obligations_arguments(bad_lo)

    assert parse_lookup_directory_arguments({}) == (None, None, False)
    assert parse_lookup_directory_arguments(
        {"group_id": "  ", "role_query": None, "include_inactive": None}
    ) == (None, None, False)
    assert parse_lookup_directory_arguments(
        {"group_id": "grp:1", "role_query": "Alex", "include_inactive": True}
    ) == ("grp:1", "Alex", True)
    for bad_ld in (
        {"group_id": "null"},
        {"role_query": "n/a"},
        {"include_inactive": "yes"},
    ):
        with pytest.raises(ValueError):
            parse_lookup_directory_arguments(bad_ld)
    assert "none" in LITERAL_NULL_SENTINELS


def test_tc28_a3_all_14_deliverable_write_tools_obligation_closure_and_create_issue_matrix() -> (
    None
):
    """Acceptance #3 (unit): All 14 deliverable write tools across all 3 packs support nullable
    close_obligation_id via domains/_common.py, plus create_issue create_obligation matrix."""
    cid = uuid.uuid4()
    alice = ActorIdentity(
        company_id=cid,
        actor_id="actor:a",
        actor_kind="internal",
        display_name="Alice",
        role_title="VP Ops",
        timezone="UTC",
        profile={
            "capabilities": [
                "budget_approver",
                "group_admin",
                "release_manager",
                "oncall_scheduler",
                "procurement_approver",
            ]
        },
    )
    ob_open = ObligationSnapshot(
        "ob:work_1", "actor:a", "actor:b", "msg:req", "outcome", "open", T0, "artifact", None, None
    )
    ob_other = ObligationSnapshot(
        "ob:other", "actor:b", "actor:a", "msg:req", "outcome", "open", T0, "artifact", None, None
    )
    ob_done = ObligationSnapshot(
        "ob:done", "actor:a", "actor:b", "msg:req", "outcome", "done", T0, "artifact", 4, None
    )
    ob_po = ObligationSnapshot(
        "ob:po_1", "actor:a", "actor:b", "rfq:1", "outcome", "open", T0, "po:1", None, None
    )

    ctx = _FakeCtx(
        actor=alice,
        company_id=cid,
        obligations={
            "ob:work_1": ob_open,
            "ob:other": ob_other,
            "ob:done": ob_done,
            "ob:po_1": ob_po,
        },
        groups={
            "grp:eng": GroupInfo(
                cid, "grp:eng", "team", "Engineering", 20, {"allow_external": False}
            )
        },
        group_members={("actor:a", "grp:eng")},
        recipients={
            "actor:b": RecipientResolution(
                "resolved", "actor:b", RecipientCandidate("actor:b", "actor", "Bob", "internal")
            )
        },
        heads={
            "req:1": AuthorizedEntityHead(
                "req:1",
                1,
                "approval_request",
                None,
                "",
                "Budget Req",
                "Approve?",
                {"status": "pending", "requester_id": "actor:b"},
                (1, 10),
                "a" * 64,
                T0,
                None,
                "actor:b",
            ),
            "mtg:1": AuthorizedEntityHead(
                "mtg:1",
                1,
                "meeting",
                None,
                "",
                "Sync",
                "Agenda",
                {
                    "status": "scheduled",
                    "start_at": (T0 - timedelta(hours=2)).isoformat(),
                    "end_at": (T0 - timedelta(hours=1)).isoformat(),
                    "attendees": ["actor:a", "actor:b"],
                    "organizer_id": "actor:a",
                    "completion_dedup_token": "meeting_complete:mtg:1",
                },
                (1, 10),
                "b" * 64,
                T0 - timedelta(hours=2),
                None,
                "actor:a",
            ),
            "pr:open": AuthorizedEntityHead(
                "pr:open",
                1,
                "pull_request",
                None,
                "",
                "PR Open",
                "Diff",
                {
                    "status": "open",
                    "author_id": "actor:b",
                    "approvals": [],
                    "required_approvals": 1,
                },
                (1, 10),
                "c" * 64,
                T0,
                None,
                "actor:b",
            ),
            "pr:merged": AuthorizedEntityHead(
                "pr:merged",
                2,
                "pull_request",
                None,
                "",
                "PR Merged",
                "Diff",
                {"status": "merged", "author_id": "actor:b", "approvals": ["actor:a"]},
                (1, 10),
                "d" * 64,
                T0,
                None,
                "actor:b",
            ),
            "pr:appr": AuthorizedEntityHead(
                "pr:appr",
                2,
                "pull_request",
                None,
                "",
                "PR Appr",
                "Diff",
                {
                    "status": "approved",
                    "author_id": "actor:b",
                    "approvals": ["actor:a"],
                    "required_approvals": 1,
                    "linked_issue_ids": [],
                },
                (1, 10),
                "e" * 64,
                T0,
                None,
                "actor:b",
            ),
            "rfq:1": AuthorizedEntityHead(
                "rfq:1",
                1,
                "rfq",
                None,
                "",
                "RFQ 1",
                "Need widgets",
                {"status": "open", "budget_cap_usd": 50_000.0},
                (1, 10),
                "f" * 64,
                T0,
                None,
                "actor:b",
            ),
            "quote:1": AuthorizedEntityHead(
                "quote:1",
                1,
                "vendor_quote",
                "rfq:1",
                "RFQ 1",
                "Quote 1",
                "Offer",
                {
                    "rfq_id": "rfq:1",
                    "vendor_actor_id": "actor:b",
                    "quoted_amount_usd": 25_000.0,
                    "status": "submitted",
                },
                (1, 10),
                "1" * 64,
                T0,
                None,
                "actor:b",
            ),
        },
    )

    # Direct helper edge checks
    w_none, e_none = compile_optional_obligation_closure(ctx, None)
    assert w_none is None and e_none is None
    _, e_type = compile_optional_obligation_closure(ctx, 12345)
    assert e_type is not None and e_type.error_code == ERR_INVALID_ARGUMENTS
    _, e_miss = compile_optional_obligation_closure(
        ctx, "ob:missing", missing_error_code=ERR_RESOURCE_UNAVAILABLE
    )
    assert e_miss is not None and e_miss.error_code == ERR_RESOURCE_UNAVAILABLE
    _, e_other = compile_optional_obligation_closure(ctx, "ob:other")
    assert e_other is not None and e_other.error_code == ERR_UNAUTHORIZED_ACTION
    _, e_done = compile_optional_obligation_closure(ctx, "ob:done")
    assert e_done is not None and e_done.error_code == ERR_INVALID_ARGUMENTS
    _, e_link = compile_optional_obligation_closure(
        ctx, "ob:work_1", expected_entity_ids=("doc:unrelated",)
    )
    assert e_link is not None and e_link.error_code == ERR_INVALID_ARGUMENTS

    kc = KnowledgeCollabPack()
    se = SoftwareEngPack()
    sc = SupplyChainPack()

    cases: list[tuple[Any, str, dict[str, Any], str]] = [
        (
            kc,
            "publish_document",
            {"entity_id": "doc:new", "title": "T", "body": "B", "close_obligation_id": "ob:work_1"},
            "ob:work_1",
        ),
        (
            kc,
            "approve_request",
            {
                "request_entity_id": "req:1",
                "decision": "approved",
                "close_obligation_id": "ob:work_1",
            },
            "ob:work_1",
        ),
        (
            kc,
            "send_message",
            {"recipients": ["actor:b"], "body": "Done", "close_obligation_id": "ob:work_1"},
            "ob:work_1",
        ),
        (
            kc,
            "complete_meeting",
            {"meeting_id": "mtg:1", "minutes_body": "Notes", "close_obligation_id": "ob:work_1"},
            "ob:work_1",
        ),
        (
            kc,
            "manage_group_membership",
            {
                "group_id": "grp:eng",
                "member": "actor:b",
                "action": "add",
                "close_obligation_id": "ob:work_1",
            },
            "ob:work_1",
        ),
        (
            se,
            "submit_code_review",
            {
                "pr_id": "pr:open",
                "decision": "approved",
                "body": "LGTM",
                "close_obligation_id": "ob:work_1",
            },
            "ob:work_1",
        ),
        (
            se,
            "merge_pull_request",
            {"pr_id": "pr:appr", "close_obligation_id": "ob:work_1"},
            "ob:work_1",
        ),
        (
            se,
            "create_release",
            {
                "release_id": "rel:1",
                "release_tag": "v1.0.0",
                "pr_ids": ["pr:merged"],
                "close_obligation_id": "ob:work_1",
            },
            "ob:work_1",
        ),
        (
            se,
            "schedule_oncall_shift",
            {
                "rotation_id": "primary",
                "assignee": "actor:b",
                "start_at": (T0 + timedelta(hours=1)).isoformat(),
                "end_at": (T0 + timedelta(hours=9)).isoformat(),
                "close_obligation_id": "ob:work_1",
            },
            "ob:work_1",
        ),
        (
            sc,
            "issue_rfq",
            {
                "rfq_id": "rfq:new",
                "title": "RFQ",
                "body": "Spec",
                "budget_cap_usd": 5000.0,
                "close_obligation_id": "ob:work_1",
            },
            "ob:work_1",
        ),
        (
            sc,
            "submit_vendor_quote",
            {
                "quote_id": "quote:new",
                "rfq_id": "rfq:1",
                "quoted_amount_usd": 1000.0,
                "lead_time_days": 5,
                "notes": "Bid",
                "close_obligation_id": "ob:work_1",
            },
            "ob:work_1",
        ),
        (
            sc,
            "approve_purchase_order",
            {
                "po_id": "po:1",
                "rfq_id": "rfq:1",
                "quote_id": "quote:1",
                "approved_amount_usd": 20_000.0,
                "rationale": "OK",
                "close_obligation_id": "ob:po_1",
            },
            "ob:po_1",
        ),
        (
            sc,
            "allocate_inventory_lot",
            {
                "lot_id": "lot:1",
                "sku": "SKU-1",
                "warehouse_code": "WH-1",
                "allocated_units": 50,
                "close_obligation_id": "ob:work_1",
            },
            "ob:work_1",
        ),
        (
            sc,
            "reserve_warehouse_dock",
            {
                "slot_id": "slot:1",
                "dock_id": "dock:A",
                "start_at": (T0 + timedelta(hours=1)).isoformat(),
                "end_at": (T0 + timedelta(hours=3)).isoformat(),
                "carrier_name": "FastFreight",
                "close_obligation_id": "ob:work_1",
            },
            "ob:work_1",
        ),
    ]
    assert len(cases) == 14
    for pack_obj, tname, targs, expected_ob in cases:
        out = pack_obj.compile_tool(ctx, tname, targs)
        assert out.kind == "command" and out.command is not None, (
            f"{tname} failed: {out.error_code} {out.error_message}"
        )
        assert any(
            ow.obligation_id == expected_ob and ow.state == "done" and ow.close_with_witness
            for ow in out.command.obligation_writes
        ), f"{tname} did not emit closing ObligationWrite for {expected_ob}"

    # approve_purchase_order rejects conflicting obligation_id vs close_obligation_id
    conflict_po = sc.compile_tool(
        ctx,
        "approve_purchase_order",
        {
            "po_id": "po:2",
            "rfq_id": "rfq:1",
            "quote_id": "quote:1",
            "approved_amount_usd": 20_000.0,
            "rationale": "OK",
            "obligation_id": "ob:po_1",
            "close_obligation_id": "ob:work_1",
        },
    )
    assert conflict_po.kind == "rejected" and conflict_po.error_code == ERR_INVALID_ARGUMENTS

    # create_issue create_obligation matrix (4 cells + invalid type)
    c_unassigned = se.compile_tool(ctx, "create_issue", {"title": "Bug", "body": "Details"})
    assert c_unassigned.command is not None and c_unassigned.command.obligation_writes == ()

    c_assigned = se.compile_tool(
        ctx, "create_issue", {"title": "Bug", "body": "Details", "assignee": "actor:b"}
    )
    assert c_assigned.command is not None and len(c_assigned.command.obligation_writes) == 1
    assert c_assigned.command.obligation_writes[0].owner_id == "actor:b"

    c_assigned_no_ob = se.compile_tool(
        ctx,
        "create_issue",
        {"title": "Bug", "body": "Details", "assignee": "actor:b", "create_obligation": False},
    )
    assert c_assigned_no_ob.command is not None
    assert c_assigned_no_ob.command.obligation_writes == ()
    assert len(c_assigned_no_ob.command.edge_writes) == 1

    c_explicit_ob = se.compile_tool(
        ctx, "create_issue", {"title": "Bug", "body": "Details", "create_obligation": True}
    )
    assert c_explicit_ob.command is not None and len(c_explicit_ob.command.obligation_writes) == 1
    assert c_explicit_ob.command.obligation_writes[0].owner_id == "actor:a"

    c_bad_flag = se.compile_tool(
        ctx, "create_issue", {"title": "Bug", "body": "Details", "create_obligation": "yes"}
    )
    assert c_bad_flag.kind == "rejected" and c_bad_flag.error_code == ERR_INVALID_ARGUMENTS


def test_tc28_a4_tool_shell_randomizer_zero_collisions_for_new_exploration_tools() -> None:
    """Acceptance #4 (unit): ToolShellRandomizer handles all 5 session tools + all 3 packs
    across 4 naming styles x 4 arg styles with ZERO arg collisions and ZERO CRUD names."""
    reg = build_default_registry()
    naming_styles: tuple[NamingStyle, ...] = (
        "snake_case",
        "camelCase",
        "kebab-case",
        "double_underscore",
    )
    arg_styles: tuple[ArgStyle, ...] = (
        "snake_case",
        "camelCase",
        "synonym_snake",
        "synonym_camel",
    )
    expected_new = {"list_records", "list_obligations", "lookup_directory"}

    for pack_id in ("knowledge_collab", "software_eng", "supply_chain"):
        for nstyle in naming_styles:
            for astyle in arg_styles:
                cfg = ShellRandomizationConfig(
                    seed=f"tc28-{pack_id}-{nstyle}-{astyle}",
                    tool_naming_style=nstyle,
                    arg_style=astyle,
                )
                bundle = ToolShellRandomizer.randomize_pack(
                    reg.get(pack_id), cfg, include_retrieval_tools=True
                )
                assert expected_new.issubset(bundle.canonical_to_exposed_tool.keys())
                # All exposed tool names strictly unique and non-CRUD
                exp_names = list(bundle.canonical_to_exposed_tool.values())
                assert len(exp_names) == len(set(exp_names))
                assert all(not is_forbidden_crud_tool_name(n) for n in exp_names)
                # Each of the 3 new tools has bijective parameter mapping & preserved nullable
                # schema
                for spec in SESSION_RETRIEVAL_CANONICAL_TOOLS:
                    sh = bundle.profile.resolve_shell(spec)
                    orig_keys = set(spec.default_shell.parameters_schema["properties"].keys())
                    new_keys = set(sh.parameters_schema["properties"].keys())
                    assert len(new_keys) == len(orig_keys)
                    _assert_schema_optional_fields_nullable(
                        f"{pack_id}.{nstyle}.{astyle}.{spec.canonical_name}",
                        sh.parameters_schema,
                    )
                    # Round-trip argument translation preserves every key losslessly
                    sample_exposed = {k: None for k in new_keys}
                    translated, ignored = bundle.profile.translate_arguments(sh, sample_exposed)
                    assert ignored == ()
                    assert set(translated.keys()) == orig_keys


def test_tc28_hardening_p1_1_org_outcome_p1_4_all_11_id_fields_and_p2_3_descriptions() -> None:
    """Hardening unit regressions:
    - P1-1: approve_purchase_order closes OutcomeBootstrapSpec (outcome + doc:org_charter)
      while STILL rejecting unrelated task obligations (task + rfq:small).
    - P1-4: All 11 newly covered optional ID/hash/assignee fields reject literal 'none' with
      ERR_INVALID_ARGUMENTS (never creating literal entity 'none'!), and empty '' normalizes
      cleanly on assignee / binary_sha256 / issue_id / etc.
    - P2-3: list_obligations & lookup_directory tool descriptions clarify default behaviors."""
    cid = uuid.uuid4()
    alice = ActorIdentity(
        company_id=cid,
        actor_id="actor:a",
        actor_kind="internal",
        display_name="Alice",
        role_title="VP Ops",
        timezone="UTC",
        profile={"capabilities": ["procurement_approver"]},
    )
    ctx = _FakeCtx(
        actor=alice,
        company_id=cid,
        recipients={
            "actor:b": RecipientResolution(
                "resolved", "actor:b", RecipientCandidate("actor:b", "actor", "Bob", "internal")
            )
        },
        obligations={
            "ob:outcome_01": ObligationSnapshot(
                "ob:outcome_01",
                "actor:a",
                "actor:b",
                "doc:org_charter",
                "outcome",
                "open",
                T0,
                "po",
                None,
                None,
            ),
            "ob:unrelated_task": ObligationSnapshot(
                "ob:unrelated_task",
                "actor:a",
                "actor:b",
                "rfq:small",
                "task",
                "open",
                T0,
                "po",
                None,
                None,
            ),
        },
        heads={
            "rfq:1": AuthorizedEntityHead(
                "rfq:1",
                1,
                "rfq",
                None,
                "",
                "RFQ 1",
                "Spec",
                {"status": "open", "budget_cap_usd": 50_000.0},
                (1, 10),
                "a" * 64,
                T0,
                None,
                "actor:b",
            ),
            "quote:1": AuthorizedEntityHead(
                "quote:1",
                1,
                "vendor_quote",
                "rfq:1",
                "RFQ 1",
                "Quote 1",
                "Bid",
                {
                    "rfq_id": "rfq:1",
                    "vendor_actor_id": "actor:b",
                    "quoted_amount_usd": 25_000.0,
                    "status": "submitted",
                },
                (1, 10),
                "b" * 64,
                T0,
                None,
                "actor:b",
            ),
        },
    )

    sc = SupplyChainPack()
    ok_org = sc.compile_tool(
        ctx,
        "approve_purchase_order",
        {
            "po_id": "po:org1",
            "rfq_id": "rfq:1",
            "quote_id": "quote:1",
            "approved_amount_usd": 20_000.0,
            "rationale": "Closes startup outcome",
            "close_obligation_id": "ob:outcome_01",
        },
    )
    assert ok_org.kind == "command" and ok_org.command is not None
    assert ok_org.command.obligation_writes[0].obligation_id == "ob:outcome_01"

    rej_unrel = sc.compile_tool(
        ctx,
        "approve_purchase_order",
        {
            "po_id": "po:org2",
            "rfq_id": "rfq:1",
            "quote_id": "quote:1",
            "approved_amount_usd": 20_000.0,
            "rationale": "Wrong task link",
            "close_obligation_id": "ob:unrelated_task",
        },
    )
    assert rej_unrel.kind == "rejected" and rej_unrel.error_code == ERR_INVALID_ARGUMENTS

    # P1-4: Literal 'none' rejected on message_id, issue_id, assignee, binary_sha256, etc.!
    kc = KnowledgeCollabPack()
    se = SoftwareEngPack()

    rej_msg_none = kc.compile_tool(
        ctx,
        "send_message",
        {"recipients": ["actor:b"], "body": "Hi", "message_id": "none"},
    )
    assert rej_msg_none.kind == "rejected" and rej_msg_none.error_code == ERR_INVALID_ARGUMENTS
    assert "Omit 'message_id' or pass JSON null" in rej_msg_none.error_message

    rej_issue_none = se.compile_tool(
        ctx, "create_issue", {"title": "Bug", "body": "Body", "issue_id": "none"}
    )
    assert rej_issue_none.kind == "rejected" and rej_issue_none.error_code == ERR_INVALID_ARGUMENTS
    assert "Omit 'issue_id' or pass JSON null" in rej_issue_none.error_message

    rej_assignee_none = se.compile_tool(
        ctx, "create_issue", {"title": "Bug", "body": "Body", "assignee": "none"}
    )
    assert rej_assignee_none.kind == "rejected"
    assert rej_assignee_none.error_code == ERR_INVALID_ARGUMENTS
    assert "Omit 'assignee' or pass JSON null" in rej_assignee_none.error_message

    # Empty '' normalizes cleanly on assignee, issue_id, binary_sha256
    ok_assignee_empty = se.compile_tool(
        ctx, "create_issue", {"title": "Bug", "body": "Body", "assignee": "", "issue_id": " "}
    )
    assert ok_assignee_empty.kind == "command" and ok_assignee_empty.command is not None

    ok_sha_empty = kc.compile_tool(
        ctx,
        "publish_document",
        {"entity_id": "doc:clean_sha", "title": "T", "body": "B", "binary_sha256": ""},
    )
    assert ok_sha_empty.kind == "command" and ok_sha_empty.command is not None
    assert ok_sha_empty.command.entity_writes[0].binary_sha256 is None

    # All 11 newly covered fields reject literal 'null'/'none' cleanly when optional
    for fld in (
        "message_id",
        "comment_id",
        "meeting_id",
        "minutes_entity_id",
        "transcript_entity_id",
        "venue_receipt_id",
        "issue_id",
        "review_id",
        "shift_id",
        "assignee",
        "binary_sha256",
    ):
        _, err = normalize_optional_arguments({fld: "null"}, required_fields=())
        assert err is not None and err.error_code == ERR_INVALID_ARGUMENTS

    # P2-3: Clarifying tool descriptions present on both session & MCP schemas
    lo_spec = next(
        s for s in SESSION_RETRIEVAL_CANONICAL_TOOLS if s.canonical_name == "list_obligations"
    )
    ld_spec = next(
        s for s in SESSION_RETRIEVAL_CANONICAL_TOOLS if s.canonical_name == "lookup_directory"
    )
    assert "state='all'" in lo_spec.default_shell.description
    assert "Omit role_query and group_id" in ld_spec.default_shell.description
    mcp_lo = next(t for t in LIFECYCLE_TOOL_SPECS if t["name"] == "env_list_obligations")
    mcp_ld = next(t for t in LIFECYCLE_TOOL_SPECS if t["name"] == "env_lookup_directory")
    assert "state='all'" in mcp_lo["description"]
    assert "Omit role_query and group_id" in mcp_ld["description"]
