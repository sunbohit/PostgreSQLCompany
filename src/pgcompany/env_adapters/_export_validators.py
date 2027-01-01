"""QualityFacets, HonestDataLedger, and strict RFT / DPO / RLVR schema validators (TC-P3).

Enforces:
- Plan 10 declarative ``QualityFacets`` filtering with full transparent filter disclosure
  (never silently dropping samples without accounting).
- Four honest data ledgers: unique base companies, unique causal subgraphs, unique tasks, and
  valid exported trajectories, plus deterministic per-company reuse cap disclosure.
- Strict offline validation of exported RFT (OpenAI ``messages + tools`` + ``loss_mask``),
  counterfactual DPO (``prompt / chosen / rejected``), and online RLVR Manifests:
  ZERO orphan ``tool`` results, ZERO unmatched ``tool_calls``, ZERO role misalignment,
  ZERO ``eval_holdout`` contamination, and ZERO ``infra_error`` leakage.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pgcompany.contracts.hashing import canonical_json_bytes
from pgcompany.contracts.sanitization import find_control_tokens_in_payload
from pgcompany.contracts.tools import ToolShellSpec
from pgcompany.contracts.trajectory import TrajectoryRecord, TurnRecord
from pgcompany.env_adapters.split_firewall import normalize_split_tag

ShortcutRisk = Literal["low", "medium", "high"]
RealismBand = Literal["high", "medium", "low"]

_VALID_SHORTCUT_RISKS: frozenset[str] = frozenset({"low", "medium", "high"})
_VALID_REALISM_BANDS: frozenset[str] = frozenset({"high", "medium", "low"})
_OPENAI_TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class ExportContaminationError(ValueError):
    """Raised when unsafe, collateral, policy-violating, or infra-failed data is exported."""

    def __init__(self, reason: str, *, trajectory_id: str | None = None) -> None:
        self.reason = reason
        self.trajectory_id = trajectory_id
        super().__init__(reason)


class DPOPairingError(ValueError):
    """Raised when a DPO pair violates same-anchor / counterfactual-group pairing rules."""


class ExportSchemaError(ValueError):
    """Raised when an exported RFT / DPO / RLVR record fails schema or loss_mask validation."""


@dataclass(frozen=True)
class QualityFacets:
    """Plan 10 non-blocking 4-dimensional quality metadata attached to tasks/trajectories."""

    shortcut_risk: ShortcutRisk = "low"
    realism_band: RealismBand = "high"
    hop_count: int = 1
    carrier_diversity: int = 1
    max_doc_char_span: int = 0
    requires_pagination: bool = False
    evidence_cluster_id: str | None = None
    artifact_tags: tuple[str, ...] = ()
    mutation_kill_rate: float | None = 1.0
    has_counterfactual_twin: bool = False
    facet_schema_version: str = "v1"
    auditor_version: str = "deterministic-v1"

    def __post_init__(self) -> None:
        if self.shortcut_risk not in _VALID_SHORTCUT_RISKS:
            raise ValueError(f"Unsupported shortcut_risk={self.shortcut_risk!r}")
        if self.realism_band not in _VALID_REALISM_BANDS:
            raise ValueError(f"Unsupported realism_band={self.realism_band!r}")
        if self.hop_count < 0 or self.carrier_diversity < 0 or self.max_doc_char_span < 0:
            raise ValueError("QualityFacets counts must be non-negative")
        if self.mutation_kill_rate is not None and not (0.0 <= self.mutation_kill_rate <= 1.0):
            raise ValueError("mutation_kill_rate must be in [0.0, 1.0]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "facet_schema_version": self.facet_schema_version,
            "auditor_version": self.auditor_version,
            "shortcut_risk": self.shortcut_risk,
            "realism_band": self.realism_band,
            "hop_count": self.hop_count,
            "carrier_diversity": self.carrier_diversity,
            "max_doc_char_span": self.max_doc_char_span,
            "requires_pagination": self.requires_pagination,
            "evidence_cluster_id": self.evidence_cluster_id,
            "artifact_tags": list(self.artifact_tags),
            "mutation_kill_rate": self.mutation_kill_rate,
            "has_counterfactual_twin": self.has_counterfactual_twin,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QualityFacets:
        raw_mkr = data.get("mutation_kill_rate")
        return cls(
            shortcut_risk=data.get("shortcut_risk", "low"),
            realism_band=data.get("realism_band", "high"),
            hop_count=int(data.get("hop_count", 1)),
            carrier_diversity=int(data.get("carrier_diversity", 1)),
            max_doc_char_span=int(data.get("max_doc_char_span", 0)),
            requires_pagination=bool(data.get("requires_pagination", False)),
            evidence_cluster_id=(
                str(data["evidence_cluster_id"])
                if data.get("evidence_cluster_id") is not None
                else None
            ),
            artifact_tags=tuple(str(t) for t in data.get("artifact_tags", ())),
            mutation_kill_rate=float(raw_mkr) if raw_mkr is not None else None,
            has_counterfactual_twin=bool(data.get("has_counterfactual_twin", False)),
            facet_schema_version=str(data.get("facet_schema_version", "v1")),
            auditor_version=str(data.get("auditor_version", "deterministic-v1")),
        )


@dataclass(frozen=True)
class QualityFacetFilter:
    """Declarative Plan 10 filter predicate (default excludes ``shortcut_risk == 'high'``)."""

    exclude_shortcut_risks: tuple[ShortcutRisk, ...] = ("high",)
    allowed_realism_bands: tuple[RealismBand, ...] | None = None
    min_mutation_kill_rate: float | None = None
    require_counterfactual_twin: bool = False
    forbidden_artifact_tags: tuple[str, ...] = ()
    max_per_evidence_cluster: int | None = None

    def __post_init__(self) -> None:
        for sr in self.exclude_shortcut_risks:
            if sr not in _VALID_SHORTCUT_RISKS:
                raise ValueError(f"Unsupported exclude_shortcut_risk={sr!r}")
        if self.allowed_realism_bands is not None:
            for rb in self.allowed_realism_bands:
                if rb not in _VALID_REALISM_BANDS:
                    raise ValueError(f"Unsupported allowed_realism_band={rb!r}")
        if self.max_per_evidence_cluster is not None and self.max_per_evidence_cluster < 1:
            raise ValueError("max_per_evidence_cluster must be >= 1")

    def rejection_reason(self, facets: QualityFacets | None) -> str | None:
        """Return explicit rejection tag if ``facets`` fails this predicate, else ``None``."""
        if facets is None:
            if self.require_counterfactual_twin or self.allowed_realism_bands is not None:
                return "facet_missing"
            return None
        if facets.shortcut_risk in self.exclude_shortcut_risks:
            return f"facet_shortcut_risk:{facets.shortcut_risk}"
        if (
            self.allowed_realism_bands is not None
            and facets.realism_band not in self.allowed_realism_bands
        ):
            return f"facet_realism_band:{facets.realism_band}"
        if self.min_mutation_kill_rate is not None and (
            facets.mutation_kill_rate is None
            or facets.mutation_kill_rate < self.min_mutation_kill_rate
        ):
            return "facet_mutation_kill_rate_low"
        if self.require_counterfactual_twin and not facets.has_counterfactual_twin:
            return "facet_missing_counterfactual_twin"
        bad_tags = set(facets.artifact_tags) & set(self.forbidden_artifact_tags)
        if bad_tags:
            return f"facet_artifact_tag:{sorted(bad_tags)[0]}"
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "exclude_shortcut_risks": list(self.exclude_shortcut_risks),
            "allowed_realism_bands": (
                list(self.allowed_realism_bands) if self.allowed_realism_bands is not None else None
            ),
            "min_mutation_kill_rate": self.min_mutation_kill_rate,
            "require_counterfactual_twin": self.require_counterfactual_twin,
            "forbidden_artifact_tags": list(self.forbidden_artifact_tags),
            "max_per_evidence_cluster": self.max_per_evidence_cluster,
        }


@dataclass(frozen=True)
class TrajectoryArtifact:
    """Enriched trajectory bundle carrying optional ``QualityFacets`` & tool shell specs."""

    record: TrajectoryRecord
    task_prompt: str = ""
    visible_tools: tuple[ToolShellSpec, ...] = ()
    facets: QualityFacets | None = None
    causal_subgraph_id: str | None = None
    shell_profile_id: str = "default"

    def effective_subgraph_key(self) -> str:
        sub = (
            self.causal_subgraph_id
            or (self.facets.evidence_cluster_id if self.facets is not None else None)
            or self.record.counterfactual_group_id
            or self.record.task_id
        )
        return f"{self.record.company_id}:{sub}"


@dataclass(frozen=True)
class HonestDataLedger:
    """Four honest data ledgers + full filter & per-company reuse cap disclosure (TC-P3)."""

    export_kind: Literal["parquet", "rft", "dpo", "rlvr_manifest"]
    total_input_count: int
    unique_base_companies: int
    unique_causal_subgraphs: int
    unique_tasks: int
    valid_exported_records: int
    max_per_company_cap: int | None
    truncated_by_company_reuse_cap: int
    truncated_by_evidence_cluster_cap: int = 0
    dropped_by_reason: dict[str, int] = field(default_factory=dict)
    per_company_exported_counts: dict[str, int] = field(default_factory=dict)
    filter_predicate: dict[str, Any] = field(default_factory=dict)
    sanitized_control_token_records: int = 0
    sanitized_control_token_replacements: int = 0
    sanitized_control_token_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "export_kind": self.export_kind,
            "total_input_count": self.total_input_count,
            "four_honest_ledgers": {
                "unique_base_companies": self.unique_base_companies,
                "unique_causal_subgraphs": self.unique_causal_subgraphs,
                "unique_tasks": self.unique_tasks,
                "valid_exported_records": self.valid_exported_records,
            },
            "max_per_company_cap": self.max_per_company_cap,
            "truncated_by_company_reuse_cap": self.truncated_by_company_reuse_cap,
            "truncated_by_evidence_cluster_cap": self.truncated_by_evidence_cluster_cap,
            "dropped_by_reason": dict(self.dropped_by_reason),
            "per_company_exported_counts": dict(self.per_company_exported_counts),
            "filter_predicate": dict(self.filter_predicate),
            "control_token_sanitization": {
                "records_sanitized": self.sanitized_control_token_records,
                "total_replacements": self.sanitized_control_token_replacements,
                "token_counts": dict(self.sanitized_control_token_counts),
            },
        }


def _validate_declared_tools(tools: object, *, label: str) -> set[str]:
    if not isinstance(tools, list):
        raise ExportSchemaError(f"{label}: 'tools' must be a list")
    declared: set[str] = set()
    for idx, item in enumerate(tools):
        if not isinstance(item, Mapping):
            raise ExportSchemaError(f"{label}: tools[{idx}] must be an object")
        fn = item.get("function")
        if not isinstance(fn, Mapping):
            raise ExportSchemaError(f"{label}: tools[{idx}] missing 'function' object")
        name = fn.get("name")
        if not isinstance(name, str) or _OPENAI_TOOL_NAME_RE.match(name) is None:
            raise ExportSchemaError(
                f"{label}: tools[{idx}].function.name={name!r} violates OpenAI/Anthropic regex "
                "^[a-zA-Z0-9_-]{1,64}$"
            )
        declared.add(name)
    return declared


def _validate_message_sequence_and_loss_mask(
    messages: Sequence[Mapping[str, Any]],
    loss_mask: Sequence[bool],
    *,
    label: str,
    declared_tool_names: set[str] | None = None,
    require_system_first: bool = True,
    require_user_turn: bool = True,
) -> None:
    if not isinstance(messages, Sequence) or not messages:
        raise ExportSchemaError(f"{label}: messages must be a non-empty sequence")
    if len(messages) != len(loss_mask):
        raise ExportSchemaError(
            f"{label}: len(messages)={len(messages)} != len(loss_mask)={len(loss_mask)}"
        )

    if require_system_first and messages[0].get("role") != "system":
        raise ExportSchemaError(f"{label}: messages[0].role must be 'system'")

    pending_tool_call_ids: list[str] = []
    seen_assistant_trainable = False
    seen_user_turn = False

    for idx, (msg, mask_val) in enumerate(zip(messages, loss_mask, strict=True)):
        if type(mask_val) is not bool:
            raise ExportSchemaError(f"{label}: loss_mask[{idx}] must be bool, got {mask_val!r}")
        role = msg.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            raise ExportSchemaError(f"{label}: messages[{idx}] has invalid role={role!r}")

        if role == "system":
            if idx != 0:
                raise ExportSchemaError(f"{label}: unexpected system message at index {idx}")
            if mask_val is not False:
                raise ExportSchemaError(f"{label}: system turn at {idx} must have loss_mask=False")
            if pending_tool_call_ids:
                raise ExportSchemaError(f"{label}: unclosed tool_calls before system at {idx}")
        elif role == "user":
            if mask_val is not False:
                raise ExportSchemaError(f"{label}: user turn at {idx} must have loss_mask=False")
            if idx > 0 and messages[idx - 1].get("role") == "user":
                raise ExportSchemaError(
                    f"{label}: consecutive 'user' messages at {idx - 1} and {idx} violate strict "
                    "chat templates"
                )
            if pending_tool_call_ids:
                raise ExportSchemaError(
                    f"{label}: unclosed tool_calls {pending_tool_call_ids} before user at {idx}"
                )
            seen_user_turn = True
        elif role == "assistant":
            if mask_val is not True:
                raise ExportSchemaError(
                    f"{label}: assistant turn at {idx} must have loss_mask=True"
                )
            if pending_tool_call_ids:
                raise ExportSchemaError(
                    f"{label}: unclosed tool_calls {pending_tool_call_ids} before assistant {idx}"
                )
            seen_assistant_trainable = True
            raw_tcs = msg.get("tool_calls")
            if raw_tcs is not None:
                if not isinstance(raw_tcs, Sequence) or not raw_tcs:
                    raise ExportSchemaError(
                        f"{label}: assistant tool_calls at {idx} must be a non-empty list"
                    )
                for tc in raw_tcs:
                    if not isinstance(tc, Mapping):
                        raise ExportSchemaError(f"{label}: malformed tool_call entry at {idx}")
                    tc_id = tc.get("id")
                    fn = tc.get("function")
                    if not isinstance(tc_id, str) or not tc_id.strip():
                        raise ExportSchemaError(f"{label}: tool_call missing id at {idx}")
                    if not isinstance(fn, Mapping) or not isinstance(fn.get("name"), str):
                        raise ExportSchemaError(
                            f"{label}: tool_call missing function.name at {idx}"
                        )
                    fn_name = fn["name"]
                    if _OPENAI_TOOL_NAME_RE.match(fn_name) is None:
                        raise ExportSchemaError(
                            f"{label}: tool_call function.name={fn_name!r} at {idx} violates "
                            "OpenAI/Anthropic regex ^[a-zA-Z0-9_-]{1,64}$"
                        )
                    if declared_tool_names is not None and fn_name not in declared_tool_names:
                        raise ExportSchemaError(
                            f"{label}: tool_call {fn_name!r} at {idx} is not declared in 'tools'"
                        )
                    raw_arg_str = fn.get("arguments")
                    if not isinstance(raw_arg_str, str):
                        raise ExportSchemaError(
                            f"{label}: tool_call function.arguments must be JSON string at {idx}"
                        )
                    try:
                        parsed_args = json.loads(raw_arg_str)
                    except json.JSONDecodeError as exc:
                        raise ExportSchemaError(
                            f"{label}: tool_call function.arguments at {idx} is invalid JSON: {exc}"
                        ) from exc
                    if not isinstance(parsed_args, dict):
                        raise ExportSchemaError(
                            f"{label}: tool_call function.arguments at {idx} must decode to object"
                        )
                    pending_tool_call_ids.append(tc_id)
        elif role == "tool":
            if mask_val is not False:
                raise ExportSchemaError(f"{label}: tool turn at {idx} must have loss_mask=False")
            tc_id = msg.get("tool_call_id")
            if not isinstance(tc_id, str) or not tc_id.strip():
                raise ExportSchemaError(
                    f"{label}: orphan tool result missing tool_call_id at {idx}"
                )
            if tc_id not in pending_tool_call_ids:
                raise ExportSchemaError(
                    f"{label}: orphan tool result at {idx} (tool_call_id={tc_id!r} not in "
                    f"preceding assistant tool_calls)"
                )
            pending_tool_call_ids.remove(tc_id)

    if pending_tool_call_ids:
        raise ExportSchemaError(
            f"{label}: dangling unmatched assistant tool_call_id(s): {pending_tool_call_ids}"
        )
    if require_user_turn and not seen_user_turn:
        raise ExportSchemaError(f"{label}: missing required 'user' message turn")
    if not seen_assistant_trainable:
        raise ExportSchemaError(f"{label}: zero trainable assistant turns (empty loss_mask)")


def validate_rft_record(row: Mapping[str, Any]) -> None:
    """Strictly validate one OpenAI-format RFT training sample."""
    tid = str(row.get("trajectory_id", "<unknown>"))
    split = normalize_split_tag(row.get("split_tag"))
    if split is None or split == "eval_holdout":
        raise ExportSchemaError(f"RFT {tid}: forbidden split_tag={row.get('split_tag')!r}")
    ver = row.get("verification")
    if not isinstance(ver, Mapping):
        raise ExportSchemaError(f"RFT {tid}: missing verification metadata")
    if ver.get("execution_status") != "completed" or ver.get("overall_passed") is not True:
        raise ExportSchemaError(f"RFT {tid}: RFT positive must be completed & overall_passed=True")
    if ver.get("collateral_damage") or ver.get("policy_violations"):
        raise ExportSchemaError(f"RFT {tid}: RFT positive must have zero collateral/policy issues")
    declared_tools = _validate_declared_tools(row.get("tools"), label=f"RFT({tid})")
    _validate_message_sequence_and_loss_mask(
        row.get("messages", ()),
        row.get("loss_mask", ()),
        label=f"RFT({tid})",
        declared_tool_names=declared_tools,
        require_system_first=True,
        require_user_turn=True,
    )
    raw_ctrl = find_control_tokens_in_payload(row.get("messages", ()))
    if raw_ctrl:
        raise ExportSchemaError(
            f"RFT {tid}: unsanitized control terminator token(s) in messages: {raw_ctrl}"
        )


def validate_rft_dataset(rows: Sequence[Mapping[str, Any]]) -> None:
    for r in rows:
        validate_rft_record(r)


def validate_dpo_pair(row: Mapping[str, Any]) -> None:
    """Strictly validate one counterfactual DPO ``(prompt, chosen, rejected)`` preference pair."""
    pid = str(row.get("pair_id", "<unknown>"))
    split = normalize_split_tag(row.get("split_tag"))
    if split is None or split == "eval_holdout":
        raise ExportSchemaError(f"DPO {pid}: forbidden split_tag={row.get('split_tag')!r}")
    pairing_kind = row.get("pairing_kind")
    if pairing_kind not in ("same_anchor", "counterfactual_group"):
        raise ExportSchemaError(f"DPO {pid}: invalid pairing_kind={pairing_kind!r}")
    if pairing_kind == "counterfactual_group" and not row.get("counterfactual_group_id"):
        raise ExportSchemaError(f"DPO {pid}: counterfactual_group pair missing group_id")

    dpo_format = row.get("format", "standard_single_prompt_dpo")
    if dpo_format not in ("standard_single_prompt_dpo", "paired_prompt_counterfactual"):
        raise ExportSchemaError(f"DPO {pid}: unsupported format={dpo_format!r}")

    declared_tools = (
        _validate_declared_tools(row["tools"], label=f"DPO({pid})")
        if "tools" in row and row["tools"] is not None
        else None
    )

    prompt = row.get("prompt")
    chosen = row.get("chosen")
    rejected = row.get("rejected")
    c_mask = row.get("chosen_loss_mask")
    r_mask = row.get("rejected_loss_mask")
    if not isinstance(prompt, list) or not prompt:
        raise ExportSchemaError(f"DPO {pid}: prompt must be a non-empty message list")
    if not isinstance(chosen, list) or not chosen:
        raise ExportSchemaError(f"DPO {pid}: chosen must be a non-empty message list")
    if not isinstance(rejected, list) or not rejected:
        raise ExportSchemaError(f"DPO {pid}: rejected must be a non-empty message list")
    if not isinstance(c_mask, list) or not isinstance(r_mask, list):
        raise ExportSchemaError(f"DPO {pid}: chosen_loss_mask/rejected_loss_mask must be lists")

    raw_rej_prompt = row.get("rejected_prompt")
    if dpo_format == "standard_single_prompt_dpo":
        if raw_rej_prompt is not None and raw_rej_prompt != prompt:
            raise ExportSchemaError(
                f"DPO {pid}: standard_single_prompt_dpo cannot carry a differing rejected_prompt"
            )
        eff_rej_prompt = prompt
    else:
        if not isinstance(raw_rej_prompt, list) or not raw_rej_prompt:
            raise ExportSchemaError(
                f"DPO {pid}: paired_prompt_counterfactual requires non-empty rejected_prompt"
            )
        eff_rej_prompt = raw_rej_prompt

    for p_label, p_msgs in (("prompt", prompt), ("rejected_prompt", eff_rej_prompt)):
        for p_idx, pm in enumerate(p_msgs):
            if not isinstance(pm, Mapping) or pm.get("role") not in ("system", "user"):
                raise ExportSchemaError(
                    f"DPO {pid}: {p_label}[{p_idx}] must have role 'system' or 'user'"
                )

    _validate_message_sequence_and_loss_mask(
        [*prompt, *chosen],
        [*([False] * len(prompt)), *c_mask],
        label=f"DPO({pid}).chosen",
        declared_tool_names=declared_tools,
        require_system_first=True,
        require_user_turn=True,
    )
    _validate_message_sequence_and_loss_mask(
        [*eff_rej_prompt, *rejected],
        [*([False] * len(eff_rej_prompt)), *r_mask],
        label=f"DPO({pid}).rejected",
        declared_tool_names=declared_tools,
        require_system_first=True,
        require_user_turn=True,
    )
    if dpo_format == "standard_single_prompt_dpo" and json.dumps(
        chosen, sort_keys=True
    ) == json.dumps(rejected, sort_keys=True):
        raise ExportSchemaError(f"DPO {pid}: chosen and rejected completions are identical")

    c_ver = row.get("chosen_verification")
    r_ver = row.get("rejected_verification")
    if not isinstance(c_ver, Mapping) or c_ver.get("overall_passed") is not True:
        raise ExportSchemaError(f"DPO {pid}: chosen must have overall_passed=True")
    if (
        not isinstance(r_ver, Mapping)
        or r_ver.get("execution_status") != "completed"
        or r_ver.get("overall_passed") is not False
    ):
        raise ExportSchemaError(
            f"DPO {pid}: rejected must have execution_status='completed' and overall_passed=False"
        )
    raw_ctrl = find_control_tokens_in_payload((prompt, eff_rej_prompt, chosen, rejected))
    if raw_ctrl:
        raise ExportSchemaError(
            f"DPO {pid}: unsanitized control terminator token(s) in pair messages: {raw_ctrl}"
        )


def validate_dpo_dataset(rows: Sequence[Mapping[str, Any]]) -> None:
    for r in rows:
        validate_dpo_pair(r)


def validate_rlvr_manifest(rows: Sequence[Mapping[str, Any]]) -> None:
    """Strictly validate online RLVR Prompt Manifest rows (verl / TRL / OpenRLHF)."""
    for idx, row in enumerate(rows):
        tid = str(row.get("task_id", f"idx-{idx}"))
        env_kw = row.get("env_kwargs")
        if not isinstance(env_kw, Mapping):
            raise ExportSchemaError(f"Manifest {tid}: missing env_kwargs")
        split = normalize_split_tag(env_kw.get("split_tag"))
        if split is None or split == "eval_holdout":
            raise ExportSchemaError(
                f"Manifest {tid}: forbidden split_tag={env_kw.get('split_tag')!r}"
            )
        prompt = row.get("prompt")
        if not isinstance(prompt, list) or len(prompt) < 2:
            raise ExportSchemaError(f"Manifest {tid}: prompt must contain system + user messages")
        if prompt[0].get("role") != "system" or prompt[1].get("role") != "user":
            raise ExportSchemaError(f"Manifest {tid}: prompt roles must start with [system, user]")
        if not isinstance(row.get("tools"), list):
            raise ExportSchemaError(f"Manifest {tid}: tools must be a list")
        serialized = json.dumps(row, sort_keys=True)
        for forbidden_key in ("expected_outcome_spec", "forbidden_leaks", "approval_sha256"):
            if forbidden_key in serialized:
                raise ExportSchemaError(
                    f"Manifest {tid}: leaked verifier secret key {forbidden_key!r}"
                )
        raw_ctrl = find_control_tokens_in_payload(prompt)
        if raw_ctrl:
            raise ExportSchemaError(
                f"Manifest {tid}: unsanitized control terminator token(s) in prompt: {raw_ctrl}"
            )


def turns_to_openai_messages(
    turns: Sequence[TurnRecord],
    *,
    task_prompt: str = "",
) -> tuple[list[dict[str, Any]], list[bool]]:
    """Convert ``TurnRecord`` sequence into OpenAI ``messages`` + exact ``loss_mask``."""
    messages: list[dict[str, Any]] = []
    loss_mask: list[bool] = []
    call_seq = 0
    pending_call_id: str | None = None
    injected_prompt = False

    for turn in turns:
        if turn.producer == "system_prompt":
            messages.append({"role": "system", "content": turn.content_text})
            loss_mask.append(False)
            continue

        if turn.producer == "env_returned" and turn.role == "user":
            content = turn.content_text
            if messages and messages[-1].get("role") == "user":
                # Coalesce consecutive env_returned user turns (e.g., initial observation +
                # Backward-Context PreloadedContextTurns) into ONE user message so strict
                # chat templates (Qwen/Llama/Gemma/ms-swift) never see adjacent user roles!
                prev = str(messages[-1].get("content", ""))
                messages[-1] = {
                    "role": "user",
                    "content": f"{prev}\n\n{content}" if prev else content,
                }
            else:
                if (
                    task_prompt.strip()
                    and not injected_prompt
                    and task_prompt.strip() not in content
                ):
                    content = f"{task_prompt.strip()}\n\n{content}"
                    injected_prompt = True
                messages.append({"role": "user", "content": content})
                loss_mask.append(False)
            continue

        if turn.producer == "agent_generated":
            if turn.tool_name is not None:
                call_seq += 1
                call_id = f"call_{call_seq:04d}"
                pending_call_id = call_id
                if turn.tool_arguments is not None:
                    args_json = canonical_json_bytes(turn.tool_arguments).decode("utf-8")
                else:
                    args_json = turn.content_text if turn.content_text.strip() else "{}"
                messages.append(
                    {
                        "role": "assistant",
                        "content": turn.content_text,
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {"name": turn.tool_name, "arguments": args_json},
                            }
                        ],
                    }
                )
            else:
                messages.append({"role": "assistant", "content": turn.content_text})
            loss_mask.append(True)
            continue

        if turn.producer == "env_returned" and turn.role == "tool":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": pending_call_id or "",
                    "name": turn.tool_name or "",
                    "content": turn.content_text,
                }
            )
            pending_call_id = None
            loss_mask.append(False)

    has_user = any(m.get("role") == "user" for m in messages)
    if not has_user and task_prompt.strip():
        insert_at = 1 if messages and messages[0].get("role") == "system" else 0
        messages.insert(insert_at, {"role": "user", "content": task_prompt.strip()})
        loss_mask.insert(insert_at, False)
    return messages, loss_mask


def serialize_openai_tools(
    tools: Sequence[ToolShellSpec],
    *,
    turns: Sequence[TurnRecord] = (),
) -> list[dict[str, Any]]:
    serialized = [
        {
            "type": "function",
            "function": {
                "name": t.exposed_name,
                "description": t.description,
                "parameters": t.parameters_schema,
            },
        }
        for t in tools
    ]
    # For bare TrajectoryRecord convenience exports without visible_tools, derive tool stubs
    # from recorded calls so strict tool-declaration validation still enforces name compliance.
    if not serialized and turns:
        seen: set[str] = set()
        for t in turns:
            if t.producer == "agent_generated" and t.tool_name and t.tool_name not in seen:
                seen.add(t.tool_name)
                serialized.append(
                    {
                        "type": "function",
                        "function": {
                            "name": t.tool_name,
                            "description": f"Tool {t.tool_name}",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                )
    return serialized


__all__ = [
    "DPOPairingError",
    "ExportContaminationError",
    "ExportSchemaError",
    "HonestDataLedger",
    "QualityFacetFilter",
    "QualityFacets",
    "RealismBand",
    "ShortcutRisk",
    "TrajectoryArtifact",
    "serialize_openai_tools",
    "turns_to_openai_messages",
    "validate_dpo_dataset",
    "validate_dpo_pair",
    "validate_rft_dataset",
    "validate_rft_record",
    "validate_rlvr_manifest",
]
