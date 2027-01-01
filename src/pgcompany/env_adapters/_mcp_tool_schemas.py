"""MCP lifecycle and read-only exploration tool input schemas (extracted from ``mcp_gateway.py``).

Keeps ``mcp_gateway.py`` cleanly under the ``R8`` 800-line ceiling while guaranteeing all
optional fields across MCP tools declare defensive nullable JSON Schemas (TC-28).
"""

from __future__ import annotations

from typing import Any

LIFECYCLE_TOOL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "env_reset",
        "description": (
            "Start an isolated RLVR episode in a pooled UNLOGGED overlay branch for a registered "
            "task_id (enforces split_tag holdout firewall; supports step_mode='frozen_company')."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": ["string", "null"]},
                "step_mode": {
                    "type": ["string", "null"],
                    "enum": ["frozen_company", "reactive_sim", None],
                },
                "max_steps": {"type": ["integer", "null"], "minimum": 1},
                "auto_verify_on_done": {"type": ["boolean", "null"]},
                "refresh_observation_on_write": {"type": ["boolean", "null"]},
                "preloaded_context_turns": {"type": ["array", "null"]},
                "split_tag": {"type": ["string", "null"]},
                "anchor": {"type": ["object", "null"]},
                "contract": {"type": ["object", "null"]},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "env_state",
        "description": "Inspect current episode state (or server aggregate state if omitted).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "episode_id": {"type": ["string", "null"]},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "env_verify",
        "description": (
            "Run deterministic 3-leg SQLTaskVerifier over the active overlay branch and return "
            "decomposed RLVR reward + safety constraint costs (reward=null on infra env_error)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "episode_id": {"type": ["string", "null"]},
                "task_id": {"type": ["string", "null"]},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "env_close",
        "description": "Close the episode and release its pooled UNLOGGED overlay branch.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "episode_id": {"type": ["string", "null"]},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "env_search",
        "description": "Run read-only ACL-enforced BM25/hybrid search inside the active branch.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query_text": {"type": "string", "minLength": 1},
                "episode_id": {"type": ["string", "null"]},
                "limit": {"type": ["integer", "null"], "minimum": 1, "maximum": 100},
                "enable_vector": {"type": ["boolean", "null"]},
            },
            "required": ["query_text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "env_read_page",
        "description": (
            "Read a short record in full or a positioned character-offset page of a long "
            "record inside the active branch, returning outline & honest read_scope."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "entity_id": {"type": "string", "minLength": 1},
                "episode_id": {"type": ["string", "null"]},
                "char_start": {"type": ["integer", "null"], "minimum": 0},
                "char_end": {"type": ["integer", "null"], "minimum": 0},
                "search_term": {"type": ["string", "null"]},
                "page_chars": {"type": ["integer", "null"], "minimum": 1, "maximum": 20000},
            },
            "required": ["entity_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "env_list_records",
        "description": (
            "List directory summaries of ACL-authorized records inside the active branch "
            "(metadata only; call read_record or env_read_page to read body content)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "episode_id": {"type": ["string", "null"]},
                "entity_type": {"type": ["string", "null"]},
                "status": {"type": ["string", "null"]},
                "parent_entity_id": {"type": ["string", "null"]},
                "limit": {"type": ["integer", "null"], "minimum": 1, "maximum": 100},
                "offset": {"type": ["integer", "null"], "minimum": 0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "env_list_obligations",
        "description": (
            "List authoritative obligations owned or requested by the current actor inside "
            "the active branch (including obligation_kind 'outcome'|'routine'). Omitting state "
            "or passing null returns active ('open'/'waiting') obligations; pass state='all' or "
            "'done' to inspect completed obligations."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "episode_id": {"type": ["string", "null"]},
                "state": {
                    "type": ["string", "null"],
                    "enum": [
                        "open",
                        "waiting",
                        "done",
                        "cancelled",
                        "missed",
                        "active",
                        "all",
                        None,
                    ],
                },
                "limit": {"type": ["integer", "null"], "minimum": 1, "maximum": 100},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "env_lookup_directory",
        "description": (
            "Look up ACL-authorized colleagues, roles, and groups inside the active branch. "
            "Omit role_query and group_id to list the full visible directory; pass role_query "
            "to resolve a specific role/colleague (multiple candidates reject with "
            "AMBIGUOUS_RECIPIENT and the full candidate list)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "episode_id": {"type": ["string", "null"]},
                "group_id": {"type": ["string", "null"]},
                "role_query": {"type": ["string", "null"]},
                "include_inactive": {"type": ["boolean", "null"]},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "env_final_response",
        "description": "Submit the agent's final answer and terminate the active episode.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "content_text": {"type": "string"},
                "episode_id": {"type": ["string", "null"]},
                "token_ids": {"type": ["array", "null"], "items": {"type": "integer"}},
                "logprobs": {"type": ["array", "null"], "items": {"type": "number"}},
            },
            "required": ["content_text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "env_wait",
        "description": "Terminate the active episode with an explicit wait reason.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "wait_reason": {
                    "type": "string",
                    "enum": [
                        "waiting_dependency",
                        "no_actionable_work",
                        "need_clarification",
                    ],
                },
                "content_text": {"type": ["string", "null"]},
                "episode_id": {"type": ["string", "null"]},
                "token_ids": {"type": ["array", "null"], "items": {"type": "integer"}},
                "logprobs": {"type": ["array", "null"], "items": {"type": "number"}},
            },
            "required": ["wait_reason"],
            "additionalProperties": False,
        },
    },
)

__all__ = ["LIFECYCLE_TOOL_SPECS"]
