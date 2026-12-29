"""Pure deterministic validation & ACL resolution helpers for ``knowledge_collab``."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pgcompany.contracts.kernel import EdgeWrite
from pgcompany.contracts.observation import NEUTRAL_UNAVAILABLE_MESSAGE
from pgcompany.contracts.tools import (
    ERR_AMBIGUOUS_RECIPIENT,
    ERR_ATTACHMENT_UNAVAILABLE,
    ERR_INVALID_ARGUMENTS,
    ERR_RECIPIENT_NOT_FOUND,
    ERR_UNAUTHORIZED_ACTION,
    CompiledToolAction,
    ToolCompileContext,
)


def non_empty_str(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    stripped = val.strip()
    return stripped if stripped else None


def parse_aware_iso(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt


def normalize_path(raw: str) -> str:
    parts = [p for p in raw.strip().replace("\\", "/").split("/") if p]
    return "/" + "/".join(parts)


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


def resolve_acl_for_visibility(
    ctx: ToolCompileContext,
    *,
    visibility: str,
    space_id: str | None,
    shared_with: list[str],
) -> tuple[tuple[int, ...], str | None, str, CompiledToolAction | None]:
    """Resolve ``(acl_tokens, parent_entity_id, parent_title, rejection)``."""
    actor_token = ctx.get_actor_token(ctx.actor.actor_id)
    if actor_token is None:
        return (
            (),
            None,
            "",
            CompiledToolAction.reject(ERR_UNAUTHORIZED_ACTION, NEUTRAL_UNAVAILABLE_MESSAGE),
        )

    if visibility == "internal":
        internal_tok = ctx.get_internal_token()
        if internal_tok is None:
            return (
                (),
                None,
                "",
                CompiledToolAction.reject(ERR_UNAUTHORIZED_ACTION, NEUTRAL_UNAVAILABLE_MESSAGE),
            )
        return tuple(sorted({internal_tok, actor_token})), space_id, "", None

    if visibility == "private":
        return (actor_token,), space_id, "", None

    if visibility == "container":
        if not space_id:
            return (
                (),
                None,
                "",
                CompiledToolAction.reject(
                    ERR_INVALID_ARGUMENTS, "visibility='container' requires space_id"
                ),
            )
        group = ctx.get_group_info(space_id)
        if group is None or group.acl_token_id is None or group.group_kind == "mail_group":
            return (
                (),
                None,
                "",
                CompiledToolAction.reject(
                    ERR_RECIPIENT_NOT_FOUND, f"Container {space_id!r} not found"
                ),
            )
        if not ctx.is_actor_in_group(ctx.actor.actor_id, space_id):
            return (
                (),
                None,
                "",
                CompiledToolAction.reject(
                    ERR_UNAUTHORIZED_ACTION, "Actor is not a member of the target container"
                ),
            )
        return (
            tuple(sorted({group.acl_token_id, actor_token})),
            space_id,
            group.display_name,
            None,
        )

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
        tokens: set[int] = {actor_token}
        for ref in shared_with:
            res = ctx.resolve_recipient(ref)
            if res.status == "ambiguous":
                return (
                    (),
                    None,
                    "",
                    CompiledToolAction.reject(
                        ERR_AMBIGUOUS_RECIPIENT,
                        f"Recipient {ref!r} matches {res.ambiguous_count} principals; "
                        "use explicit ID",
                    ),
                )
            if res.status == "not_found" or res.candidate is None:
                return (
                    (),
                    None,
                    "",
                    CompiledToolAction.reject(
                        ERR_RECIPIENT_NOT_FOUND, f"Recipient {ref!r} not found"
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
            elif cand.target_kind == "mail_group":
                tokens.update(ctx.freeze_mail_group_tokens(cand.target_id))
            else:
                grp = ctx.get_group_info(cand.target_id)
                if grp is None or grp.acl_token_id is None:
                    return (
                        (),
                        None,
                        "",
                        CompiledToolAction.reject(
                            ERR_RECIPIENT_NOT_FOUND, f"Group {cand.target_id!r} has no ACL token"
                        ),
                    )
                tokens.add(grp.acl_token_id)
        return tuple(sorted(tokens)), space_id, "", None

    return (
        (),
        None,
        "",
        CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, f"Unsupported visibility={visibility!r}"),
    )


def validate_attachments(
    ctx: ToolCompileContext,
    src_entity_id: str,
    attachment_ids: list[str],
) -> tuple[list[EdgeWrite], CompiledToolAction | None]:
    """Validate every attachment exists and is readable by ``ctx.actor`` (zero fabrication)."""
    edges: list[EdgeWrite] = []
    for att_id in sorted(set(attachment_ids)):
        rec = ctx.read_authorized_entity(att_id)
        if rec is None:
            return [], CompiledToolAction.reject(
                ERR_ATTACHMENT_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE
            )
        edges.append(
            EdgeWrite(
                src_entity_id=src_entity_id,
                edge_kind="attaches",
                dst_entity_id=att_id,
                available_at=ctx.as_of,
            )
        )
    return edges, None
