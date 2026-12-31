"""Declarative ``ToolShellRandomizer`` for domain randomization & Tier-0 skinning (TC-P3).

Randomizes Agent-facing tool names, parameter naming styles (``snake_case`` / ``camelCase`` /
safe semantic synonyms), response field presentation layouts, and controlled recoverable fault
injection (rate limits / optimistic version conflicts) WITHOUT altering canonical kernel
command semantics or modifying any ``DomainPack`` implementation.
"""

from __future__ import annotations

import copy
import hashlib
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import yaml

from pgcompany.contracts.hashing import canonical_json_bytes
from pgcompany.contracts.tools import (
    ERR_VERSION_CONFLICT,
    SPOOFABLE_SYSTEM_ARG_KEYS,
    ToolCallRequest,
    ToolExecutionReceipt,
    ToolShellProfile,
    ToolShellSpec,
    is_forbidden_crud_tool_name,
)
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.kernel.domain_pack import DomainPack, DomainPackRegistry
from pgcompany.retrieval.session_tools import SESSION_RETRIEVAL_CANONICAL_TOOLS

NamingStyle = Literal["snake_case", "camelCase", "kebab-case", "double_underscore", "dot_namespace"]
ArgStyle = Literal["snake_case", "camelCase", "synonym_snake", "synonym_camel"]
ResponseLayoutStyle = Literal[
    "json_compact",
    "json_envelope_camel",
    "yaml_block",
    "markdown_kv",
]
DescriptionVariant = Literal["default", "terse", "enterprise_formal"]
InjectedFaultKind = Literal["rate_limited", "version_conflict", "transient_busy"]

ERR_INJECTED_RATE_LIMITED = "RATE_LIMITED"
ERR_INJECTED_TRANSIENT_BUSY = "TRANSIENT_TOOL_BUSY"

_VALID_NAMING_STYLES: frozenset[str] = frozenset(
    {"snake_case", "camelCase", "kebab-case", "double_underscore", "dot_namespace"}
)
_VALID_ARG_STYLES: frozenset[str] = frozenset(
    {"snake_case", "camelCase", "synonym_snake", "synonym_camel"}
)
_VALID_RESPONSE_LAYOUTS: frozenset[str] = frozenset(
    {"json_compact", "json_envelope_camel", "yaml_block", "markdown_kv"}
)
_VALID_FAULT_KINDS: frozenset[str] = frozenset(
    {"rate_limited", "version_conflict", "transient_busy"}
)
_CAMEL_TO_SNAKE_RE = re.compile(r"(?<=[a-z0-9])([A-Z])")

_VERB_SYNONYMS: dict[str, tuple[str, ...]] = {
    "read": ("fetch", "inspect", "retrieve", "lookup"),
    "send": ("dispatch", "deliver", "post", "transmit"),
    "publish": ("commit", "submit", "release", "post"),
    "approve": ("authorize", "signoff", "endorse", "confirm"),
    "merge": ("integrate", "land", "finalize"),
    "review": ("audit", "evaluate", "inspect"),
    "create": ("file", "open", "register", "log"),
    "issue": ("draft", "publish", "emit", "launch"),
    "submit": ("lodge", "file", "register", "tender"),
    "allocate": ("assign", "earmark", "reserve"),
    "reserve": ("book", "hold", "lock"),
    "cancel": ("revoke", "void", "abort"),
    "schedule": ("book", "plan", "arrange"),
    "comment": ("annotate", "note", "reply"),
    "manage": ("configure", "administer", "adjust"),
    "update": ("revise", "modify", "adjust"),
    "complete": ("finalize", "close", "conclude"),
    "record": ("log", "capture", "register"),
    "disclose": ("unembargo", "expose", "share"),
    "promote": ("advance", "ship", "elevate"),
    "acknowledge": ("accept", "confirm", "claim"),
    "open": ("initiate", "raise", "propose"),
    "delete": ("archive", "retire", "remove"),
    "search": ("find", "query", "discover", "locate"),
    "list": ("enumerate", "browse", "catalog", "index"),
    "lookup": ("resolve", "query", "inspect", "find"),
}

_ARG_SYNONYMS: dict[str, tuple[str, ...]] = {
    "entity_id": ("record_id", "item_ref", "target_id"),
    "expected_version": ("base_version", "lock_revision", "prior_revision"),
    "request_entity_id": ("approval_ref", "request_id", "signoff_target_id"),
    "body": ("content", "details", "narrative"),
    "title": ("heading", "subject_line", "label"),
    "decision": ("verdict", "disposition", "ruling"),
    "note": ("commentary", "memo", "remark"),
    "rationale": ("justification", "reason_note", "review_basis"),
    "visibility": ("access_tier", "sharing_scope", "acl_scope"),
    "shared_with": ("granted_principals", "extra_readers"),
    "pr_id": ("pull_request_ref", "change_request_id"),
    "issue_id": ("ticket_ref", "defect_id"),
    "rfq_id": ("bid_request_id", "quote_solicitation_id"),
    "quote_id": ("vendor_bid_id", "quotation_ref"),
    "po_id": ("purchase_order_ref", "order_ref"),
    "lot_id": ("inventory_batch_id", "stock_lot_ref"),
    "budget_cap_usd": ("spending_ceiling_usd", "max_budget_usd"),
    "approved_amount_usd": ("authorized_amount_usd", "awarded_usd"),
    "quoted_amount_usd": ("bid_amount_usd", "offer_usd"),
    "obligation_id": ("commitment_ref", "linked_task_id"),
    "close_obligation_id": ("resolve_commitment_id", "complete_task_ref"),
    "merge_commit_sha": ("final_commit_sha", "landing_sha"),
    "head_sha": ("tip_commit_sha", "branch_head_sha"),
    "source_branch": ("feature_branch", "head_branch"),
    "target_branch": ("base_branch", "destination_branch"),
    "dock_id": ("loading_bay_id", "warehouse_bay_id"),
    "room_id": ("conference_space_id", "meeting_room_ref"),
    "query_text": ("search_query", "keywords", "lookup_terms"),
    "char_start": ("offset_start", "start_pos", "from_char"),
    "char_end": ("offset_end", "end_pos", "to_char"),
    "search_term": ("match_phrase", "focus_term", "needle"),
    "page_chars": ("window_size", "chunk_chars", "max_chars"),
    "entity_type": ("record_kind", "item_type", "object_category"),
    "status": ("lifecycle_status", "current_status", "item_status"),
    "parent_entity_id": ("container_ref", "parent_ref", "folder_id"),
    "limit": ("max_results", "page_size", "top_n"),
    "offset": ("start_index", "skip_count", "cursor_offset"),
    "state": ("obligation_state", "status_filter", "lifecycle_filter"),
    "group_id": ("team_ref", "container_group_id", "space_ref"),
    "role_query": ("person_or_role", "directory_filter", "member_query"),
    "include_inactive": ("show_departed", "with_inactive", "include_former"),
}

_NAMESPACE_PREFIXES: tuple[str, ...] = ("ops", "corp", "svc", "org", "hub", "desk")


def _to_snake(name: str) -> str:
    return _CAMEL_TO_SNAKE_RE.sub(r"_\1", name.replace("-", "_").replace(".", "_")).lower()


def _to_camel(snake_name: str) -> str:
    parts = [p for p in snake_name.split("_") if p]
    if not parts:
        return snake_name
    return parts[0].lower() + "".join(p[:1].upper() + p[1:].lower() for p in parts[1:])


def _to_kebab(snake_name: str) -> str:
    return "-".join(p.lower() for p in snake_name.split("_") if p)


def _format_identifier(snake_name: str, style: NamingStyle, namespace_prefix: str) -> str:
    if style == "snake_case":
        raw = snake_name
    elif style == "camelCase":
        raw = _to_camel(snake_name)
    elif style == "kebab-case":
        raw = _to_kebab(snake_name)
    elif style == "double_underscore":
        raw = f"{namespace_prefix}__{_to_camel(snake_name)}"
    else:
        raw = f"{namespace_prefix}.{_to_camel(snake_name)}"
    return raw[:64]


def _is_safe_arg_key(name: str) -> bool:
    if not name or not name.strip():
        return False
    low = name.strip().lower()
    if low in SPOOFABLE_SYSTEM_ARG_KEYS:
        return False
    return _to_snake(name.strip()) not in SPOOFABLE_SYSTEM_ARG_KEYS


def _camel_keys_recursive(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {_to_camel(str(k)): _camel_keys_recursive(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_camel_keys_recursive(x) for x in obj]
    return obj


def format_receipt_for_layout(
    receipt: ToolExecutionReceipt,
    layout: ResponseLayoutStyle,
) -> str:
    """Render ``ToolExecutionReceipt`` into the configured presentation layout."""
    payload: dict[str, Any] = {
        "status": receipt.status,
        "message": receipt.message,
    }
    if receipt.error_code is not None:
        payload["error_code"] = receipt.error_code
    if receipt.result:
        payload["result"] = dict(receipt.result)

    if layout == "json_compact":
        return canonical_json_bytes(payload).decode("utf-8")

    if layout == "json_envelope_camel":
        envelope: dict[str, Any] = {
            "ok": receipt.status in ("committed", "scheduled"),
            "receiptStatus": receipt.status,
            "tool": receipt.exposed_tool_name,
            "detail": receipt.message,
        }
        if receipt.error_code is not None:
            envelope["errorCode"] = receipt.error_code
        if receipt.result:
            envelope["payload"] = _camel_keys_recursive(receipt.result)
        return canonical_json_bytes(envelope).decode("utf-8")

    if layout == "yaml_block":
        return yaml.safe_dump(payload, sort_keys=True, allow_unicode=True).strip()

    # markdown_kv
    lines = [
        f"### Tool Response ({receipt.exposed_tool_name})",
        f"- **status**: `{receipt.status}`",
        f"- **message**: {receipt.message}",
    ]
    if receipt.error_code is not None:
        lines.append(f"- **error_code**: `{receipt.error_code}`")
    if receipt.result:
        lines.append(f"- **result**: `{canonical_json_bytes(receipt.result).decode('utf-8')}`")
    return "\n".join(lines)


@dataclass(frozen=True)
class ControlledFaultSpec:
    """Declarative, bounded transient tool fault schedule (zero DB mutation when triggered)."""

    fault_kind: InjectedFaultKind = "rate_limited"
    max_injections: int = 1
    trigger_on_step_indices: tuple[int, ...] = ()
    target_canonical_tools: tuple[str, ...] | None = None
    probability: float = 1.0
    seed: str = "fault-seed"

    def __post_init__(self) -> None:
        if self.fault_kind not in _VALID_FAULT_KINDS:
            raise ValueError(f"Unsupported fault_kind={self.fault_kind!r}")
        if type(self.max_injections) is not int or self.max_injections < 0:
            raise ValueError("max_injections must be an integer >= 0")
        if not (0.0 <= self.probability <= 1.0):
            raise ValueError("probability must be in [0.0, 1.0]")
        for s in self.trigger_on_step_indices:
            if type(s) is not int or s < 1:
                raise ValueError(f"trigger_on_step_indices values must be >= 1, got {s!r}")


@dataclass(frozen=True)
class ShellRandomizationConfig:
    """Declarative configuration driving ``ToolShellRandomizer``."""

    seed: str = "shell-default"
    profile_id: str | None = None
    tool_naming_style: NamingStyle = "camelCase"
    arg_style: ArgStyle = "camelCase"
    response_layout: ResponseLayoutStyle = "json_compact"
    description_variant: DescriptionVariant = "default"
    use_tool_verb_synonyms: bool = True
    fault_spec: ControlledFaultSpec | None = None
    custom_tool_aliases: dict[str, str] = field(default_factory=dict)
    custom_arg_aliases: dict[str, str] = field(default_factory=dict)
    description_prefix: str = ""

    def __post_init__(self) -> None:
        if not self.seed.strip():
            raise ValueError("ShellRandomizationConfig.seed must be non-empty")
        if self.tool_naming_style not in _VALID_NAMING_STYLES:
            raise ValueError(f"Unsupported tool_naming_style={self.tool_naming_style!r}")
        if self.arg_style not in _VALID_ARG_STYLES:
            raise ValueError(f"Unsupported arg_style={self.arg_style!r}")
        if self.response_layout not in _VALID_RESPONSE_LAYOUTS:
            raise ValueError(f"Unsupported response_layout={self.response_layout!r}")


FaultInjectorFn = Callable[[int, ActionProposal, ToolCallRequest], ToolExecutionReceipt | None]


@dataclass(frozen=True)
class RandomizedShellBundle:
    """Complete randomized shell profile, bijective translation maps, formatter & fault hook."""

    domain_pack: str
    profile: ToolShellProfile
    config: ShellRandomizationConfig
    canonical_to_exposed_tool: dict[str, str]
    exposed_to_canonical_tool: dict[str, str]
    canonical_to_exposed_args: dict[str, dict[str, str]]
    response_layout: ResponseLayoutStyle

    @property
    def response_formatter(self) -> Callable[[ToolExecutionReceipt], str]:
        layout = self.response_layout
        return lambda receipt: format_receipt_for_layout(receipt, layout)

    def translate_action(self, proposal: ActionProposal) -> ActionProposal:
        """Project a canonical ``ActionProposal`` onto this randomized tool shell."""
        if proposal.proposal_kind != "tool_call" or proposal.tool_name is None:
            return proposal
        canon_tool = proposal.tool_name
        exposed_tool = self.canonical_to_exposed_tool.get(canon_tool, canon_tool)
        arg_map = self.canonical_to_exposed_args.get(canon_tool, {})
        exposed_args = {arg_map.get(k, k): v for k, v in proposal.arguments.items()}
        return ActionProposal.tool_call(
            exposed_tool,
            exposed_args,
            command_id=proposal.command_id,
            content_text=proposal.content_text,
            token_ids=proposal.token_ids,
            logprobs=proposal.logprobs,
        )

    def build_fault_injector(self) -> StatefulFaultInjector | None:
        """Return a fresh, resettable per-episode fault injector matching ``config.fault_spec``."""
        spec = self.config.fault_spec
        if spec is None or spec.max_injections <= 0:
            return None
        return StatefulFaultInjector(
            profile_id=self.profile.profile_id,
            spec=spec,
            exposed_to_canonical_tool=self.exposed_to_canonical_tool,
        )


class StatefulFaultInjector:
    """Resettable per-episode fault injector (safe across repeated ``LocalEnvSession.reset()``)."""

    def __init__(
        self,
        *,
        profile_id: str,
        spec: ControlledFaultSpec,
        exposed_to_canonical_tool: Mapping[str, str],
    ) -> None:
        self._profile_id = profile_id
        self._spec = spec
        self._exp_to_canon = dict(exposed_to_canonical_tool)
        self._target_set = (
            frozenset(spec.target_canonical_tools)
            if spec.target_canonical_tools is not None
            else None
        )
        self._injected_count = 0
        self._rng = self._make_rng()

    def _make_rng(self) -> random.Random:
        digest = hashlib.sha256(f"{self._profile_id}:{self._spec.seed}".encode()).digest()
        return random.Random(int.from_bytes(digest[:8], "big"))  # noqa: S311

    def reset(self) -> None:
        """Reset injection counter and deterministic RNG at the start of each new episode."""
        self._injected_count = 0
        self._rng = self._make_rng()

    def __call__(
        self,
        step_idx: int,
        proposal: ActionProposal,
        req: ToolCallRequest,
    ) -> ToolExecutionReceipt | None:
        spec = self._spec
        if self._injected_count >= spec.max_injections:
            return None
        canon_name = self._exp_to_canon.get(req.tool_name, req.tool_name)
        if self._target_set is not None and canon_name not in self._target_set:
            return None
        if spec.trigger_on_step_indices and step_idx not in spec.trigger_on_step_indices:
            return None
        if spec.probability < 1.0 and self._rng.random() > spec.probability:
            return None

        self._injected_count += 1
        if spec.fault_kind == "rate_limited":
            code = ERR_INJECTED_RATE_LIMITED
            msg = "Transient rate limit exceeded; retry this tool call."
        elif spec.fault_kind == "version_conflict":
            code = ERR_VERSION_CONFLICT
            msg = "Simulated transient optimistic version conflict; re-read and retry."
        else:
            code = ERR_INJECTED_TRANSIENT_BUSY
            msg = "Transient downstream service busy; retry shortly."

        return ToolExecutionReceipt(
            company_id=req.company_id,
            command_id=req.command_id,
            canonical_tool_name=canon_name,
            exposed_tool_name=req.tool_name,
            status="rejected",
            commit_seq=None,
            error_code=code,
            message=msg,
            result={
                "injected_fault": True,
                "fault_kind": spec.fault_kind,
                "retryable": True,
                "step_index": step_idx,
            },
            replayed=False,
        )


def _rng_from_seed(*parts: str) -> random.Random:
    digest = hashlib.sha256("::".join(parts).encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))  # noqa: S311


def _randomize_tool_name(
    canonical_name: str,
    *,
    config: ShellRandomizationConfig,
    rng: random.Random,
    ns_prefix: str,
    used_names: set[str],
) -> str:
    if canonical_name in config.custom_tool_aliases:
        custom = config.custom_tool_aliases[canonical_name].strip()
        if not custom or is_forbidden_crud_tool_name(custom):
            raise ValueError(
                f"Invalid/forbidden custom tool alias {custom!r} for {canonical_name!r}"
            )
        if custom in used_names:
            raise ValueError(f"Duplicate custom tool alias {custom!r}")
        used_names.add(custom)
        return custom

    tokens = [t for t in canonical_name.split("_") if t]
    candidates: list[str] = []
    if config.use_tool_verb_synonyms and tokens and tokens[0] in _VERB_SYNONYMS:
        verb_alts = list(_VERB_SYNONYMS[tokens[0]])
        rng.shuffle(verb_alts)
        for v in verb_alts:
            candidates.append("_".join([v, *tokens[1:]]))
    candidates.append(canonical_name)
    candidates.append(f"org_{canonical_name}")

    for base_snake in candidates:
        formatted = _format_identifier(base_snake, config.tool_naming_style, ns_prefix)
        if formatted not in used_names and not is_forbidden_crud_tool_name(formatted):
            used_names.add(formatted)
            return formatted

    # Guaranteed unique non-CRUD fallback
    suffix = 1
    while True:
        fb = _format_identifier(f"{canonical_name}_v{suffix}", config.tool_naming_style, ns_prefix)
        if fb not in used_names and not is_forbidden_crud_tool_name(fb):
            used_names.add(fb)
            return fb
        suffix += 1


def _randomize_description(
    raw_desc: str,
    *,
    variant: DescriptionVariant,
    prefix: str,
) -> str:
    base = raw_desc.strip()
    if variant == "terse":
        first_sent = base.split(".", 1)[0].strip()
        out = f"{first_sent}." if first_sent else base
    elif variant == "enterprise_formal":
        out = f"[Authorized Enterprise Operation] {base}"
    else:
        out = base
    return f"{prefix.strip()} {out}".strip() if prefix.strip() else out


def _randomize_parameters_schema(
    default_shell: ToolShellSpec,
    *,
    config: ShellRandomizationConfig,
    rng: random.Random,
) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    """Return ``(new_schema, exposed_to_canonical_arg_map, canonical_to_exposed_arg_map)``."""
    schema = copy.deepcopy(default_shell.parameters_schema)
    raw_props = schema.get("properties")
    if not isinstance(raw_props, dict):
        return schema, {}, {}

    use_synonyms = config.arg_style in ("synonym_snake", "synonym_camel")
    use_camel = config.arg_style in ("camelCase", "synonym_camel")

    # Pre-reserve all unprocessed original keys & custom aliases so a synonym never collides
    # with a sibling parameter appearing later in ``raw_props``.
    remaining_original: set[str] = {str(k) for k in raw_props}
    remaining_camel: set[str] = {_to_camel(str(k)) for k in raw_props} if use_camel else set()
    custom_targets: set[str] = {
        v.strip() for k, v in config.custom_arg_aliases.items() if k in raw_props
    }

    new_props: dict[str, Any] = {}
    exp_to_canon: dict[str, str] = {}
    canon_to_exp: dict[str, str] = {}
    used_exposed: set[str] = set()

    for canon_key, prop_schema in raw_props.items():
        remaining_original.discard(canon_key)
        remaining_camel.discard(_to_camel(canon_key))
        blocked = used_exposed | remaining_original | remaining_camel | custom_targets
        if canon_key in config.custom_arg_aliases:
            cand = config.custom_arg_aliases[canon_key].strip()
            if not _is_safe_arg_key(cand):
                raise ValueError(f"Unsafe/spoofable custom arg alias {cand!r} for {canon_key!r}")
            if cand in used_exposed:
                raise ValueError(
                    f"Duplicate exposed argument key {cand!r} on tool "
                    f"{default_shell.canonical_name!r}"
                )
            exposed_key = cand
        else:
            base_snake = canon_key
            if use_synonyms and canon_key in _ARG_SYNONYMS:
                alts = list(_ARG_SYNONYMS[canon_key])
                rng.shuffle(alts)
                for alt in alts:
                    cand_try = _to_camel(alt) if use_camel else alt
                    if cand_try not in blocked and _is_safe_arg_key(cand_try):
                        base_snake = alt
                        break
            exposed_key = _to_camel(base_snake) if use_camel else base_snake
            if not _is_safe_arg_key(exposed_key) or exposed_key in (
                used_exposed | remaining_original
            ):
                exposed_key = canon_key
            if exposed_key in used_exposed:
                suffix = 1
                while f"{canon_key}_{suffix}" in (used_exposed | remaining_original):
                    suffix += 1
                exposed_key = f"{canon_key}_{suffix}"

        used_exposed.add(exposed_key)
        new_props[exposed_key] = prop_schema
        canon_to_exp[canon_key] = exposed_key
        if exposed_key != canon_key:
            exp_to_canon[exposed_key] = canon_key

    schema["properties"] = new_props
    raw_req = schema.get("required")
    if isinstance(raw_req, list):
        schema["required"] = [canon_to_exp.get(str(k), str(k)) for k in raw_req]
    return schema, exp_to_canon, canon_to_exp


class ToolShellRandomizer:
    """Declarative domain-randomizer generating semantically equivalent ``ToolShellProfile``s."""

    @classmethod
    def randomize_pack(
        cls,
        pack: DomainPack,
        config: ShellRandomizationConfig,
        *,
        include_retrieval_tools: bool = False,
    ) -> RandomizedShellBundle:
        rng = _rng_from_seed("shell_rand", pack.pack_id, config.seed)
        ns_prefix = rng.choice(_NAMESPACE_PREFIXES)
        profile_id = (
            config.profile_id
            or f"{pack.pack_id}:{config.tool_naming_style}:{config.arg_style}:{config.seed}"
        )

        overrides: dict[str, ToolShellSpec] = {}
        canon_to_exp_tool: dict[str, str] = {}
        exp_to_canon_tool: dict[str, str] = {}
        canon_to_exp_args: dict[str, dict[str, str]] = {}
        used_tool_names: set[str] = set()

        all_specs = (
            (*pack.canonical_tools(), *SESSION_RETRIEVAL_CANONICAL_TOOLS)
            if include_retrieval_tools
            else pack.canonical_tools()
        )
        for spec in all_specs:
            exposed_name = _randomize_tool_name(
                spec.canonical_name,
                config=config,
                rng=rng,
                ns_prefix=ns_prefix,
                used_names=used_tool_names,
            )
            new_schema, exp_to_canon_arg, c_to_e_arg = _randomize_parameters_schema(
                spec.default_shell, config=config, rng=rng
            )
            new_desc = _randomize_description(
                spec.default_shell.description,
                variant=config.description_variant,
                prefix=config.description_prefix,
            )
            shell_spec = ToolShellSpec(
                canonical_name=spec.canonical_name,
                exposed_name=exposed_name,
                description=new_desc,
                parameters_schema=new_schema,
                arg_map=exp_to_canon_arg,
            )
            overrides[spec.canonical_name] = shell_spec
            canon_to_exp_tool[spec.canonical_name] = exposed_name
            exp_to_canon_tool[exposed_name] = spec.canonical_name
            canon_to_exp_args[spec.canonical_name] = c_to_e_arg

        profile = ToolShellProfile(profile_id=profile_id, overrides=overrides)
        return RandomizedShellBundle(
            domain_pack=pack.pack_id,
            profile=profile,
            config=config,
            canonical_to_exposed_tool=canon_to_exp_tool,
            exposed_to_canonical_tool=exp_to_canon_tool,
            canonical_to_exposed_args=canon_to_exp_args,
            response_layout=config.response_layout,
        )

    @classmethod
    def randomize_registry(
        cls,
        registry: DomainPackRegistry,
        config: ShellRandomizationConfig,
        *,
        pack_ids: Sequence[str] | None = None,
    ) -> dict[str, RandomizedShellBundle]:
        targets = tuple(pack_ids) if pack_ids is not None else registry.list_packs()
        return {pid: cls.randomize_pack(registry.get(pid), config) for pid in targets}

    @classmethod
    def sample_distinct_profiles(
        cls,
        pack: DomainPack,
        *,
        root_seed: str,
        count: int = 2,
        include_fault_on_last: bool = False,
    ) -> tuple[RandomizedShellBundle, ...]:
        """Generate ``count`` deterministically distinct randomized shells for equivalence/OOD."""
        if type(count) is not int or count < 1:
            raise ValueError("count must be an integer >= 1")
        style_presets: tuple[
            tuple[NamingStyle, ArgStyle, ResponseLayoutStyle, DescriptionVariant], ...
        ] = (
            ("camelCase", "camelCase", "json_envelope_camel", "terse"),
            ("kebab-case", "synonym_camel", "yaml_block", "enterprise_formal"),
            ("double_underscore", "synonym_snake", "markdown_kv", "default"),
            ("snake_case", "synonym_camel", "json_compact", "enterprise_formal"),
        )
        bundles: list[RandomizedShellBundle] = []
        for idx in range(count):
            t_style, a_style, r_layout, d_var = style_presets[idx % len(style_presets)]
            fault_spec: ControlledFaultSpec | None = None
            if include_fault_on_last and idx == count - 1:
                fault_spec = ControlledFaultSpec(
                    fault_kind="rate_limited",
                    max_injections=1,
                    trigger_on_step_indices=(1,),
                    seed=f"{root_seed}:fault:{idx}",
                )
            cfg = ShellRandomizationConfig(
                seed=f"{root_seed}:shell:{idx}",
                tool_naming_style=t_style,
                arg_style=a_style,
                response_layout=r_layout,
                description_variant=d_var,
                fault_spec=fault_spec,
            )
            bundles.append(cls.randomize_pack(pack, cfg))
        return tuple(bundles)


__all__ = [
    "ERR_INJECTED_RATE_LIMITED",
    "ERR_INJECTED_TRANSIENT_BUSY",
    "ArgStyle",
    "ControlledFaultSpec",
    "DescriptionVariant",
    "FaultInjectorFn",
    "InjectedFaultKind",
    "NamingStyle",
    "RandomizedShellBundle",
    "ResponseLayoutStyle",
    "ShellRandomizationConfig",
    "StatefulFaultInjector",
    "ToolShellRandomizer",
    "format_receipt_for_layout",
]
