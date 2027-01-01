"""Training & evaluation control-terminator sanitization gate (TC-29).

Pure stdlib module (strictly ``R1-CONTRACTS-PURE``) used by both ``pgcompany[env]``
(RFT, Step-DPO, online RLVR Manifest exports) and ``pgcompany[core]/evaluation``
(evaluation task package exports) to neutralize model special control tokens such as
``<|im_end|>``, ``<|im_start|>``, ``<|eot_id|>``, ``</s>``, ``[USER_END]``, and
``[BLANK]`` before they can prematurely truncate tokenizer boundaries in ``verl`` /
``TRL`` / ``OpenRLHF`` training or evaluation runs.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# Matches ChatML / Qwen / Llama / OpenAI <|...|> control tokens, SentencePiece <s>/</s>,
# Gemma <start_of_turn>/<end_of_turn>, Mistral [INST]/[/INST], and common synthetic
# dataset terminators [USER_END] / [BLANK].
CONTROL_TERMINATOR_RE: re.Pattern[str] = re.compile(
    r"<\|[A-Za-z0-9_/\-]{1,64}\|>"
    r"|\[(?:USER_END|BLANK|/?INST)\]"
    r"|</?s>"
    r"|<(?:/?(?:start_of_turn|end_of_turn))>",
    flags=re.IGNORECASE,
)

_SAFE_LABEL_RE: re.Pattern[str] = re.compile(r"[^A-Za-z0-9_/\-]+")


@dataclass(frozen=True)
class ControlTokenSanitizationReport:
    """Transparent audit summary of control-terminator neutralization across a dataset."""

    records_sanitized: int = 0
    total_replacements: int = 0
    token_counts: tuple[tuple[str, int], ...] = ()

    @property
    def is_clean(self) -> bool:
        return self.total_replacements == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "records_sanitized": self.records_sanitized,
            "total_replacements": self.total_replacements,
            "token_counts": dict(self.token_counts),
        }


def _replacement_for_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    raw_low = raw.lower()
    if raw_low == "</s>":
        label = "end_s"
    elif raw_low == "<s>":
        label = "start_s"
    elif raw_low == "[/inst]":
        label = "end_INST"
    else:
        stripped = _SAFE_LABEL_RE.sub("_", raw).strip("_")
        label = stripped or "ctrl"
    # Guaranteed zero quotes, backslashes, newlines, or control-token delimiters so
    # both plain text and JSON-encoded string arguments remain valid and idempotent.
    return f"[SANITIZED_CTRL:{label}]"


def find_control_tokens(text: str) -> tuple[str, ...]:
    """Return all raw control-terminator tokens present in ``text``."""
    if not text:
        return ()
    return tuple(m.group(0) for m in CONTROL_TERMINATOR_RE.finditer(text))


def sanitize_control_tokens_text(text: str) -> tuple[str, dict[str, int]]:
    """Replace all control terminators in ``text`` and return ``(cleaned, token_counts)``."""
    if not text or CONTROL_TERMINATOR_RE.search(text) is None:
        return text, {}
    counts: Counter[str] = Counter()

    def _sub(match: re.Match[str]) -> str:
        raw = match.group(0)
        counts[raw] += 1
        return _replacement_for_match(match)

    cleaned = CONTROL_TERMINATOR_RE.sub(_sub, text)
    return cleaned, dict(sorted(counts.items()))


def find_control_tokens_in_payload(obj: Any) -> dict[str, int]:
    """Recursively scan nested JSON-like data (keys & values) for raw control tokens."""
    counts: Counter[str] = Counter()

    def _walk(node: Any) -> None:
        if isinstance(node, str):
            for tok in find_control_tokens(node):
                counts[tok] += 1
        elif isinstance(node, Mapping):
            for key, val in node.items():
                if isinstance(key, str):
                    for tok in find_control_tokens(key):
                        counts[tok] += 1
                _walk(val)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)

    _walk(obj)
    return dict(sorted(counts.items()))


def sanitize_control_tokens_payload(obj: Any) -> tuple[Any, dict[str, int]]:
    """Recursively neutralize control terminators across string keys & values."""
    counts: Counter[str] = Counter()

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            cleaned, sub_counts = sanitize_control_tokens_text(node)
            if sub_counts:
                counts.update(sub_counts)
            return cleaned
        if isinstance(node, Mapping):
            out: dict[Any, Any] = {}
            for k, v in node.items():
                if isinstance(k, str):
                    clean_k, k_counts = sanitize_control_tokens_text(k)
                    if k_counts:
                        counts.update(k_counts)
                else:
                    clean_k = k
                out[clean_k] = _walk(v)
            return out
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if isinstance(node, tuple):
            return tuple(_walk(item) for item in node)
        return node

    sanitized = _walk(obj)
    return sanitized, dict(sorted(counts.items()))


def sanitize_dataset_rows(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], ControlTokenSanitizationReport]:
    """Sanitize all rows in a training/eval dataset and return transparent disclosure counts."""
    sanitized_rows: list[dict[str, Any]] = []
    agg_counts: Counter[str] = Counter()
    records_sanitized = 0

    for row in rows:
        cleaned_row, row_counts = sanitize_control_tokens_payload(dict(row))
        if row_counts:
            records_sanitized += 1
            agg_counts.update(row_counts)
        sanitized_rows.append(cleaned_row)

    total_repl = sum(agg_counts.values())
    report = ControlTokenSanitizationReport(
        records_sanitized=records_sanitized,
        total_replacements=total_repl,
        token_counts=tuple(sorted(agg_counts.items())),
    )
    return sanitized_rows, report


__all__ = [
    "CONTROL_TERMINATOR_RE",
    "ControlTokenSanitizationReport",
    "find_control_tokens",
    "find_control_tokens_in_payload",
    "sanitize_control_tokens_payload",
    "sanitize_control_tokens_text",
    "sanitize_dataset_rows",
]
