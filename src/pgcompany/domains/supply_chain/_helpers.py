"""Self-contained validation & ACL helpers for ``supply_chain`` (zero cross-pack imports)."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

from pgcompany.contracts.observation import NEUTRAL_UNAVAILABLE_MESSAGE
from pgcompany.contracts.tools import (
    ERR_AMBIGUOUS_RECIPIENT,
    ERR_INVALID_ARGUMENTS,
    ERR_RECIPIENT_NOT_FOUND,
    ERR_UNAUTHORIZED_ACTION,
    CompiledToolAction,
    ToolCompileContext,
)


def non_empty_str(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip()
    return s if s else None


def positive_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        return None
    return round(f, 2)


def non_neg_int(val: Any) -> int | None:
    if type(val) is not int or val < 0:
        return None
    return val


def parse_aware_iso(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else None


def extract_str_list(raw: Any) -> list[str] | None:
    if raw is None:
        return []
    if not isinstance(raw, list):
        return None
    out: list[str] = []
    for item in raw:
        s = non_empty_str(item)
        if s is None:
            return None
        out.append(s)
    return out


def resolve_supply_acl(
    ctx: ToolCompileContext,
    *,
    visibility: str,
    group_id: str | None,
    shared_with: list[str],
) -> tuple[tuple[int, ...], str | None, str, CompiledToolAction | None]:
    actor_tok = ctx.get_actor_token(ctx.actor.actor_id)
    if actor_tok is None:
        return (
            (),
            None,
            "",
            CompiledToolAction.reject(ERR_UNAUTHORIZED_ACTION, NEUTRAL_UNAVAILABLE_MESSAGE),
        )

    if visibility == "internal":
        if ctx.actor.actor_kind == "external":
            return (
                (),
                None,
                "",
                CompiledToolAction.reject(
                    ERR_UNAUTHORIZED_ACTION,
                    "External vendors cannot publish @internal supply-chain records",
                ),
            )
        internal_tok = ctx.get_internal_token()
        if internal_tok is None:
            return (
                (),
                None,
                "",
                CompiledToolAction.reject(ERR_UNAUTHORIZED_ACTION, NEUTRAL_UNAVAILABLE_MESSAGE),
            )
        return tuple(sorted({internal_tok, actor_tok})), group_id, "", None

    if visibility == "private":
        return (actor_tok,), group_id, "", None

    if visibility == "group":
        if not group_id:
            return (
                (),
                None,
                "",
                CompiledToolAction.reject(
                    ERR_INVALID_ARGUMENTS, "visibility='group' requires group_id"
                ),
            )
        grp = ctx.get_group_info(group_id)
        if grp is None or grp.acl_token_id is None:
            return (
                (),
                None,
                "",
                CompiledToolAction.reject(ERR_RECIPIENT_NOT_FOUND, f"Group {group_id!r} not found"),
            )
        if ctx.actor.actor_kind == "external" or not ctx.is_actor_in_group(
            ctx.actor.actor_id, group_id
        ):
            return (
                (),
                None,
                "",
                CompiledToolAction.reject(ERR_UNAUTHORIZED_ACTION, NEUTRAL_UNAVAILABLE_MESSAGE),
            )
        return tuple(sorted({actor_tok, grp.acl_token_id})), grp.group_id, grp.display_name, None

    if visibility == "custom":
        if not shared_with:
            return (
                (),
                None,
                "",
                CompiledToolAction.reject(
                    ERR_INVALID_ARGUMENTS, "visibility='custom' requires non-empty shared_with"
                ),
            )
        tokens: set[int] = {actor_tok}
        for ref in shared_with:
            res = ctx.resolve_recipient(ref)
            if res.status == "ambiguous":
                return (
                    (),
                    None,
                    "",
                    CompiledToolAction.reject(
                        ERR_AMBIGUOUS_RECIPIENT, f"Ambiguous recipient {ref!r}"
                    ),
                )
            if res.status != "resolved" or res.candidate is None:
                return (
                    (),
                    None,
                    "",
                    CompiledToolAction.reject(
                        ERR_RECIPIENT_NOT_FOUND, f"Unknown recipient {ref!r}"
                    ),
                )
            cand = res.candidate
            if cand.target_kind == "actor":
                tok = ctx.get_actor_token(cand.target_id)
                if tok is None:
                    return (
                        (),
                        None,
                        "",
                        CompiledToolAction.reject(
                            ERR_RECIPIENT_NOT_FOUND, f"Recipient {ref!r} has no ACL token"
                        ),
                    )
                tokens.add(tok)
            else:
                grp = ctx.get_group_info(cand.target_id)
                if grp is None or grp.acl_token_id is None:
                    return (
                        (),
                        None,
                        "",
                        CompiledToolAction.reject(
                            ERR_RECIPIENT_NOT_FOUND, f"Group recipient {ref!r} has no ACL token"
                        ),
                    )
                tokens.add(grp.acl_token_id)
        return tuple(sorted(tokens)), group_id, "", None

    return (
        (),
        None,
        "",
        CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, f"Unsupported visibility={visibility!r}"),
    )
