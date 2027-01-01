"""Shared pure domain helpers: nullable schemas, ref-ID normalization & obligation closure (TC-28).

Strictly obeys ``R5-DOMAINS-ISOLATED`` (depends ONLY on ``pgcompany.contracts.*``, zero
cross-pack coupling and zero ``store/`` or LLM dependencies).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from pgcompany.contracts.kernel import ObligationWrite
from pgcompany.contracts.observation import NEUTRAL_UNAVAILABLE_MESSAGE
from pgcompany.contracts.tools import (
    ERR_INVALID_ARGUMENTS,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    CanonicalToolSpec,
    CompiledToolAction,
    ToolCompileContext,
    ToolShellSpec,
    parse_lossless_bool,
    parse_lossless_int,
    parse_lossless_number,
)

# Explicit whitelist of optional reference/identifier argument names across all 3 DomainPacks
# and read-only exploration tools. Empty/whitespace "" on these OPTIONAL keys normalizes to None,
# and literal null-like strings ("none", "null", "n/a", "nil") are rejected with clear guidance.
# Required keys and free-text fields (title, body, note, reason, etc.) are NEVER altered.
OPTIONAL_REF_ID_FIELDS: frozenset[str] = frozenset(
    {
        "close_obligation_id",
        "obligation_id",
        "parent_entity_id",
        "room_id",
        "reply_to_entity_id",
        "forward_of_entity_id",
        "reply_to_comment_id",
        "channel_id",
        "space_id",
        "group_id",
        "po_id",
        "location_resource_id",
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
    }
)

# Optional creation-ID fields where empty/whitespace "" remains rejected by existing compiler
# contracts (e.g. send_message(message_id=" ")), while literal "none"/"null"/"n/a"/"nil" MUST
# still fail closed with ERR_INVALID_ARGUMENTS so no literal entity named 'none' is ever created.
OPTIONAL_LITERAL_SENTINEL_ONLY_FIELDS: frozenset[str] = frozenset({"message_id"})

# Case-insensitive literal null-like strings that MUST NEVER be silently swallowed; instead
# they fail closed with an actionable ERR_INVALID_ARGUMENTS message to preserve clean JSON
# schema gradient toward external benchmarks (AppWorld / tau2-bench).
LITERAL_NULL_SENTINELS: frozenset[str] = frozenset({"none", "null", "n/a", "nil"})


def make_optional_fields_nullable_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Return a defensive copy of ``schema`` where every non-required property accepts ``null``.

    Enforces two OpenAI/Azure strict-schema invariants:
    1. Every property not in ``required`` has ``"null"`` in its JSON Schema ``type`` list
       (and ``None`` in ``enum`` when ``enum`` is declared).
    2. ``["string", "null"]`` properties NEVER carry ``minLength`` (which strict validators
       reject on nullable unions).
    """
    out: dict[str, Any] = copy.deepcopy(dict(schema))
    props = out.get("properties")
    if not isinstance(props, dict):
        return out
    required = set(out.get("required") or ())

    for prop_name, raw_prop in props.items():
        if not isinstance(raw_prop, dict):
            continue
        if prop_name in required:
            continue
        prop_type = raw_prop.get("type")
        if isinstance(prop_type, str):
            raw_prop["type"] = [prop_type, "null"]
        elif isinstance(prop_type, list) and "null" not in prop_type:
            raw_prop["type"] = [*prop_type, "null"]

        eff_type = raw_prop.get("type")
        if isinstance(eff_type, list) and "string" in eff_type and "null" in eff_type:
            raw_prop.pop("minLength", None)

        if (
            "enum" in raw_prop
            and isinstance(raw_prop["enum"], list)
            and None not in raw_prop["enum"]
        ):
            raw_prop["enum"] = [*raw_prop["enum"], None]

        # Also normalize nested object items inside optional arrays when they have properties
        items = raw_prop.get("items")
        if isinstance(items, dict) and isinstance(items.get("anyOf"), list):
            for branch in items["anyOf"]:
                if isinstance(branch, dict) and branch.get("type") == "object":
                    branch.update(make_optional_fields_nullable_schema(branch))

    return out


def make_nullable_canonical_tools(
    specs: Sequence[CanonicalToolSpec],
) -> tuple[CanonicalToolSpec, ...]:
    """Apply ``make_optional_fields_nullable_schema`` uniformly to a pack's canonical specs."""
    out: list[CanonicalToolSpec] = []
    for spec in specs:
        sh = spec.default_shell
        nullable_shell = ToolShellSpec(
            canonical_name=sh.canonical_name,
            exposed_name=sh.exposed_name,
            description=sh.description,
            parameters_schema=make_optional_fields_nullable_schema(sh.parameters_schema),
            arg_map=dict(sh.arg_map),
        )
        out.append(
            CanonicalToolSpec(
                canonical_name=spec.canonical_name,
                kind=spec.kind,
                allowed_actor_kinds=spec.allowed_actor_kinds,
                required_capabilities=spec.required_capabilities,
                default_shell=nullable_shell,
            )
        )
    return tuple(out)


def check_literal_null_sentinel(field_name: str, raw_value: Any) -> str | None:
    """Return an error message if ``raw_value`` is a literal string like ``'none'``/``'null'``."""
    if isinstance(raw_value, str) and raw_value.strip().lower() in LITERAL_NULL_SENTINELS:
        return f"Omit '{field_name}' or pass JSON null instead of literal '{raw_value}'"
    return None


def _extract_schema_scalar_type(prop_schema: Mapping[str, Any]) -> str | None:
    """Return ``'integer'``, ``'number'``, or ``'boolean'`` when a schema declares that scalar."""
    raw_t = prop_schema.get("type")
    if isinstance(raw_t, str) and raw_t in ("integer", "number", "boolean"):
        return raw_t
    if isinstance(raw_t, list):
        non_null = [t for t in raw_t if t != "null"]
        if len(non_null) == 1 and non_null[0] in ("integer", "number", "boolean"):
            return str(non_null[0])
    return None


def normalize_optional_arguments(
    args: Mapping[str, Any],
    *,
    required_fields: Sequence[str] | frozenset[str] = (),
    extra_ref_id_fields: Sequence[str] | frozenset[str] = (),
    parameters_schema: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], CompiledToolAction | None]:
    """Normalize nullable optional arguments & enforce exact optional ref-ID sentinel rules.

    - Required fields are never dropped (missing/null/empty required values remain untouched
      so downstream required-argument checks fail identically).
    - Non-required fields with explicit JSON ``null`` (``None``) are omitted from the returned
      dict so every compiler treats ``{"field": null}`` identically to omitting ``"field"``.
    - Non-required fields in ``OPTIONAL_REF_ID_FIELDS | extra_ref_id_fields``:
      * ``""`` / whitespace-only -> normalized to omitted (``None``);
      * Literal ``"none"`` / ``"null"`` / ``"n/a"`` / ``"nil"`` (case-insensitive) ->
        REJECTED with ``ERR_INVALID_ARGUMENTS`` (never silently swallowed).
    - When ``parameters_schema`` is supplied, exact numeric strings (``"10"``, ``"12.5"``) and
      exact boolean strings (``"true"``, ``"false"``) on integer/number/boolean properties are
      losslessly deserialized to native Python scalars while literal null sentinels
      (``"none"``/``"null"``/``"n/a"``/``"nil"``) and dirty strings remain strictly rejected.
    - Free-text fields (``title``, ``body``, ``note``, ``reason``, etc.) are NEVER touched by
      the ref-ID empty-string or literal-sentinel rule.
    """
    req_set = set(required_fields)
    ref_set = OPTIONAL_REF_ID_FIELDS | set(extra_ref_id_fields)
    raw_props = (
        parameters_schema.get("properties") if isinstance(parameters_schema, Mapping) else None
    )
    schema_scalars: dict[str, str] = {}
    if isinstance(raw_props, Mapping):
        for pname, pspec in raw_props.items():
            if isinstance(pspec, Mapping):
                st = _extract_schema_scalar_type(pspec)
                if st is not None:
                    schema_scalars[str(pname)] = st

    cleaned: dict[str, Any] = {}

    for key, val in args.items():
        scalar_kind = schema_scalars.get(key)
        if key in req_set:
            if scalar_kind is not None and isinstance(val, str):
                ok, coerced = (
                    parse_lossless_int(val)
                    if scalar_kind == "integer"
                    else parse_lossless_number(val)
                    if scalar_kind == "number"
                    else parse_lossless_bool(val)
                )
                cleaned[key] = coerced if ok else val
            else:
                cleaned[key] = val
            continue
        if val is None:
            continue
        if scalar_kind is not None and isinstance(val, str):
            sentinel_err = check_literal_null_sentinel(key, val)
            if sentinel_err is not None:
                return {}, CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, sentinel_err)
            ok, coerced = (
                parse_lossless_int(val)
                if scalar_kind == "integer"
                else parse_lossless_number(val)
                if scalar_kind == "number"
                else parse_lossless_bool(val)
            )
            cleaned[key] = coerced if ok else val
            continue
        if key in ref_set and isinstance(val, str):
            stripped = val.strip()
            if not stripped:
                continue
            sentinel_err = check_literal_null_sentinel(key, val)
            if sentinel_err is not None:
                return {}, CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, sentinel_err)
            cleaned[key] = stripped
            continue
        if key in OPTIONAL_LITERAL_SENTINEL_ONLY_FIELDS and isinstance(val, str):
            sentinel_err = check_literal_null_sentinel(key, val)
            if sentinel_err is not None:
                return {}, CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, sentinel_err)
        cleaned[key] = val

    return cleaned, None


def compile_optional_obligation_closure(
    ctx: ToolCompileContext,
    raw_close_obligation_id: Any,
    *,
    expected_entity_ids: Sequence[str] | None = None,
    allow_org_outcome: bool = False,
    missing_error_code: str = ERR_UNAUTHORIZED_ACTION,
    terminal_error_code: str = ERR_INVALID_ARGUMENTS,
    field_name: str = "close_obligation_id",
) -> tuple[ObligationWrite | None, CompiledToolAction | None]:
    """Deterministically validate & compile optional ``close_obligation_id`` closure (TC-28).

    Enforces:
    1. Optional nullable semantics (``None`` or whitespace ``""`` -> no closure).
    2. Literal ``"none"``/``"null"``/``"n/a"``/``"nil"`` -> ``ERR_INVALID_ARGUMENTS``.
    3. ``ob.owner_id == ctx.actor.actor_id`` (cannot close missing or another actor's obligation).
    4. ``ob.state in ("open", "waiting")`` (cannot re-close terminal obligations).
    5. When ``expected_entity_ids`` is provided, ``ob.source_entity_id`` must match.
    """
    if raw_close_obligation_id is None:
        return None, None
    if not isinstance(raw_close_obligation_id, str):
        return None, CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, f"{field_name} must be a string or null"
        )
    sentinel_err = check_literal_null_sentinel(field_name, raw_close_obligation_id)
    if sentinel_err is not None:
        return None, CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, sentinel_err)
    ob_id = raw_close_obligation_id.strip()
    if not ob_id:
        return None, None

    ob = ctx.fetch_obligation(ob_id)
    if ob is None:
        if missing_error_code == ERR_RESOURCE_UNAVAILABLE:
            return None, CompiledToolAction.reject(
                ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE
            )
        return None, CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION,
            "Cannot close missing obligation or obligation owned by another actor",
        )
    if ob.owner_id != ctx.actor.actor_id:
        return None, CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION,
            f"Cannot close obligation {ob_id!r} owned by {ob.owner_id!r}",
        )
    if ob.state not in ("open", "waiting"):
        return None, CompiledToolAction.reject(
            terminal_error_code,
            f"Obligation {ob_id!r} is already in terminal state {ob.state!r}",
        )
    if expected_entity_ids is not None:
        is_bootstrap_org_outcome = (
            allow_org_outcome
            and ob.obligation_kind == "outcome"
            and ob.source_entity_id == "doc:org_charter"
        )
        if not is_bootstrap_org_outcome:
            allowed = {str(x) for x in expected_entity_ids if x}
            if ob.source_entity_id is not None and ob.source_entity_id not in allowed:
                return None, CompiledToolAction.reject(
                    ERR_INVALID_ARGUMENTS,
                    f"Obligation {ob_id!r} is linked to {ob.source_entity_id!r}, "
                    f"not to {sorted(allowed)!r}",
                )
    return (
        ObligationWrite(
            obligation_id=ob.obligation_id,
            owner_id=ob.owner_id,
            requester_id=ob.requester_id,
            source_entity_id=ob.source_entity_id,
            obligation_kind=ob.obligation_kind,
            state="done",
            due_at=ob.due_at,
            required_artifact=ob.required_artifact,
            cadence=ob.cadence,
            close_with_witness=True,
        ),
        None,
    )


__all__ = [
    "LITERAL_NULL_SENTINELS",
    "OPTIONAL_LITERAL_SENTINEL_ONLY_FIELDS",
    "OPTIONAL_REF_ID_FIELDS",
    "check_literal_null_sentinel",
    "compile_optional_obligation_closure",
    "make_nullable_canonical_tools",
    "make_optional_fields_nullable_schema",
    "normalize_optional_arguments",
]
