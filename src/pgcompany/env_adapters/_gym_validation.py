"""Reset & step request validators for OpenEnv / MCP RLVR Gym (split from ``_gym_serializers``)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from pgcompany.contracts.reactive import (
    MAX_PRELOADED_CONTEXT_TURNS,
    PreloadedContextTurn,
)
from pgcompany.contracts.tools import parse_lossless_bool
from pgcompany.contracts.verification import StepMode, TaskAnchor, TaskContract
from pgcompany.env_adapters.split_firewall import (
    SplitProtectionError,
    SplitTagFirewall,
    TaskCatalog,
    parse_untrusted_anchor_payload,
)

if TYPE_CHECKING:
    from pgcompany.env_adapters._gym_serializers import GymProtocolError


def _proto_err(
    status_code: int, error_code: str, message: str, *, details: dict[str, Any] | None = None
) -> GymProtocolError:
    from pgcompany.env_adapters._gym_serializers import GymProtocolError

    return GymProtocolError(status_code, error_code, message, details=details)


def validate_step_mode(raw_mode: object, *, allow_reactive_sim: bool = False) -> StepMode:
    if raw_mode == "reactive_sim":
        if allow_reactive_sim:
            return "reactive_sim"
        raise _proto_err(
            400,
            "UNSUPPORTED_STEP_MODE",
            "step_mode='reactive_sim' requires configuring reactive_responder_factory on "
            "EpisodeManagerConfig (silent downgrade to 'frozen_company' is forbidden).",
        )
    if raw_mode != "frozen_company":
        raise _proto_err(
            400,
            "INVALID_REQUEST",
            f"Unsupported step_mode={raw_mode!r}; expected 'frozen_company'"
            + (" or 'reactive_sim'" if allow_reactive_sim else ""),
        )
    return "frozen_company"


def parse_reset_runtime_options(
    payload: Mapping[str, Any],
    *,
    default_refresh_on_write: bool,
    allow_client_preloaded_context: bool = False,
    catalog_preloaded_context_turns: Sequence[PreloadedContextTurn] = (),
) -> tuple[bool, tuple[PreloadedContextTurn, ...]]:
    """Parse optional per-episode ``refresh_observation_on_write`` & ``preloaded_context_turns``.

    Security (SEC-4):
    - Hard-caps ``preloaded_context_turns`` at ``MAX_PRELOADED_CONTEXT_TURNS`` (16) and
      ``MAX_PRELOADED_TURN_CHARS`` (4,000 chars per turn field) to prevent serialization DoS.
    - When ``allow_client_preloaded_context=False``, rejects untrusted client-supplied
      ``preloaded_context_turns`` with HTTP 403 while still honoring server-trusted turns
      registered on ``TaskCatalog``.
    """
    raw_ref = payload.get("refresh_observation_on_write")
    if raw_ref is None:
        eff_refresh = default_refresh_on_write
    else:
        ok_b, coerced_b = parse_lossless_bool(raw_ref)
        if not ok_b or coerced_b is None:
            raise _proto_err(
                400,
                "INVALID_REQUEST",
                "refresh_observation_on_write must be a boolean or null",
            )
        eff_refresh = coerced_b

    raw_pre = payload.get("preloaded_context_turns")
    if raw_pre is None:
        return eff_refresh, tuple(catalog_preloaded_context_turns)
    if not isinstance(raw_pre, list):
        raise _proto_err(
            400, "INVALID_REQUEST", "preloaded_context_turns must be a list of objects"
        )
    if not raw_pre:
        return eff_refresh, tuple(catalog_preloaded_context_turns)
    if not allow_client_preloaded_context:
        raise _proto_err(
            403,
            "PRELOADED_CONTEXT_FORBIDDEN",
            "Client-supplied preloaded_context_turns is disabled on this server "
            "(register certified context turns server-side in TaskCatalog or enable "
            "allow_client_preloaded_context=True).",
        )
    if len(raw_pre) > MAX_PRELOADED_CONTEXT_TURNS:
        raise _proto_err(
            400,
            "INVALID_REQUEST",
            f"preloaded_context_turns length ({len(raw_pre)}) exceeds max "
            f"{MAX_PRELOADED_CONTEXT_TURNS}",
        )
    preloaded: list[PreloadedContextTurn] = []
    for idx, item in enumerate(raw_pre):
        if not isinstance(item, Mapping):
            raise _proto_err(
                400,
                "INVALID_REQUEST",
                f"preloaded_context_turns[{idx}] must be an object",
            )
        try:
            preloaded.append(PreloadedContextTurn.from_dict(item))
        except (KeyError, ValueError) as exc:
            raise _proto_err(
                400,
                "INVALID_REQUEST",
                f"Invalid preloaded_context_turns[{idx}]: {exc}",
            ) from exc
    return eff_refresh, tuple(preloaded)


def resolve_reset_spec(
    payload: Mapping[str, Any],
    *,
    catalog: TaskCatalog,
    firewall: SplitTagFirewall,
    allow_inline_contracts: bool,
    allow_reactive_sim: bool = False,
) -> tuple[TaskAnchor, TaskContract | None, str, str | None, bool]:
    """Validate reset payload, step_mode, TaskCatalog lookup, and request-level split_tag."""
    requested_mode: StepMode | None = None
    if "step_mode" in payload and payload["step_mode"] is not None:
        requested_mode = validate_step_mode(
            payload["step_mode"], allow_reactive_sim=allow_reactive_sim
        )

    auto_verify = bool(payload.get("auto_verify_on_done", False))
    task_id_raw = payload.get("task_id")
    if task_id_raw is not None:
        if not isinstance(task_id_raw, str) or not task_id_raw.strip():
            raise _proto_err(400, "INVALID_REQUEST", "task_id must be a non-empty string")
        entry = catalog.get(task_id_raw.strip())
        if entry is None:
            raise _proto_err(
                404,
                "TASK_NOT_FOUND",
                f"Task {task_id_raw!r} is not registered in server TaskCatalog",
            )
        contract = entry.contract
        eff_mode = validate_step_mode(
            requested_mode or contract.anchor.step_mode,
            allow_reactive_sim=allow_reactive_sim,
        )
        eff_anchor = (
            replace(contract.anchor, step_mode=eff_mode)
            if contract.anchor.step_mode != eff_mode
            else contract.anchor
        )
        if "split_tag" in payload and payload["split_tag"] is not None:
            firewall.assert_split_allowed(
                payload["split_tag"],
                task_id=contract.task_id,
                company_id=contract.anchor.company_id,
            )
        firewall.assert_split_allowed(
            contract.anchor.split_tag,
            task_id=contract.task_id,
            company_id=contract.anchor.company_id,
        )
        return eff_anchor, contract, entry.domain_pack, contract.task_id, auto_verify

    if "contract" in payload and payload["contract"] is not None:
        if not allow_inline_contracts:
            raise _proto_err(
                403,
                "INLINE_CONTRACT_FORBIDDEN",
                "Inline TaskContract submission is disabled on this server; "
                "register tasks server-side in TaskCatalog and reference by task_id.",
            )
        raw_c = payload["contract"]
        if not isinstance(raw_c, Mapping):
            raise _proto_err(400, "INVALID_REQUEST", "contract must be a JSON object")
        raw_a = raw_c.get("anchor")
        if not isinstance(raw_a, Mapping):
            raise _proto_err(400, "INVALID_REQUEST", "contract.anchor must be an object")
        eff_mode = validate_step_mode(
            requested_mode or raw_a.get("step_mode", "frozen_company"),
            allow_reactive_sim=allow_reactive_sim,
        )
        anchor = parse_untrusted_anchor_payload(
            {**raw_a, "step_mode": eff_mode},
            firewall=firewall,
            task_id=str(raw_c.get("task_id", "")),
        )
        contract = TaskContract.from_dict(raw_c)
        return anchor, contract, "", contract.task_id, auto_verify

    if "anchor" in payload and payload["anchor"] is not None:
        raw_a = payload["anchor"]
        if not isinstance(raw_a, Mapping):
            raise _proto_err(400, "INVALID_REQUEST", "anchor must be a JSON object")
        eff_mode = validate_step_mode(
            requested_mode or raw_a.get("step_mode", "frozen_company"),
            allow_reactive_sim=allow_reactive_sim,
        )
        anchor = parse_untrusted_anchor_payload({**raw_a, "step_mode": eff_mode}, firewall=firewall)
        return anchor, None, "", None, auto_verify

    raise _proto_err(
        400,
        "INVALID_REQUEST",
        "reset requires 'task_id' (or 'anchor'/'contract' when enabled)",
    )


def validate_batch_reset_items(
    items: Sequence[Mapping[str, Any]],
    *,
    catalog: TaskCatalog,
    firewall: SplitTagFirewall,
    allow_inline_contracts: bool,
    allow_reactive_sim: bool = False,
) -> list[tuple[TaskAnchor, TaskContract | None, str | None]]:
    """Atomically validate step_mode & request-level split_tag for every item in a batch."""
    parsed_specs: list[tuple[TaskAnchor, TaskContract | None, str | None]] = []
    violations: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise _proto_err(400, "INVALID_REQUEST", f"items[{idx}] must be an object")
        try:
            anchor, contract, _pack, tid, _av = resolve_reset_spec(
                item,
                catalog=catalog,
                firewall=firewall,
                allow_inline_contracts=allow_inline_contracts,
                allow_reactive_sim=allow_reactive_sim,
            )
            parsed_specs.append((anchor, contract, tid))
        except SplitProtectionError as exc:
            violations.append(
                {
                    "index": idx,
                    "task_id": exc.task_id or item.get("task_id"),
                    "requested_split": exc.requested_split,
                    "authoritative_split": exc.authoritative_split,
                    "reason": str(exc),
                }
            )
    if violations:
        raise SplitProtectionError(
            f"Batch reset rejected atomically: {len(violations)} of {len(items)} item(s) "
            f"violated split_tag firewall under mode={firewall.access_mode!r}",
            access_mode=firewall.access_mode,
            blocked_items=tuple(violations),
        )
    return parsed_specs


def resolve_manifest_contracts(
    catalog: TaskCatalog,
    firewall: SplitTagFirewall,
    task_ids: Sequence[str] | None,
) -> list[TaskContract]:
    """Select contracts for manifest export (raising 404 on unknown explicit task_id)."""
    if task_ids is not None:
        contracts: list[TaskContract] = []
        for tid in task_ids:
            entry = catalog.get(tid)
            if entry is None:
                raise _proto_err(404, "TASK_NOT_FOUND", f"Unknown task_id {tid!r}")
            contracts.append(entry.contract)
        return contracts
    return [
        e.contract
        for e in catalog.all_entries()
        if e.contract.anchor.split_tag in firewall.allowed_splits
        and e.contract.anchor.split_tag != "eval_holdout"
    ]


def validate_client_command_id(
    command_id: str | None,
    *,
    episode_id: str,
    allow_client_command_id: bool,
) -> None:
    """Enforce SEC-1 command_id isolation on OpenEnv/MCP ``step`` requests."""
    if command_id is None:
        return
    if not allow_client_command_id:
        raise _proto_err(
            400,
            "INVALID_REQUEST",
            "Client-supplied command_id is disabled on this server (server owns "
            "deterministic episode command_id generation).",
        )
    if not command_id.startswith(f"{episode_id}:") or command_id.startswith(f"{episode_id}:step-"):
        raise _proto_err(
            400,
            "INVALID_REQUEST",
            f"Client command_id must use namespace '{episode_id}:<client_key>' "
            f"(excluding server-reserved '{episode_id}:step-').",
        )


__all__ = [
    "parse_reset_runtime_options",
    "resolve_manifest_contracts",
    "resolve_reset_spec",
    "validate_batch_reset_items",
    "validate_client_command_id",
    "validate_step_mode",
]
