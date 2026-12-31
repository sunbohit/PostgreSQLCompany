"""Path 3: Strict Slot-Constrained Rewrite with byte-level non-slot fidelity verification (TC-22).

Hard invariants (Contract #4 & Acceptance #1):
1. Three explicit fidelity levels: ``exact_verbatim``, ``slot_constrained``, ``free_adapt``.
2. In ``slot_constrained`` mode:
   - An LLM ONLY returns approved mapping indices (``{"selected_indices": [...]}``).
   - Deterministic Python code performs exact character-span replacement.
   - Byte-level non-slot assertions verify EVERY UTF-8 byte outside declared slot spans
     (dates, negations such as "不"/"not", quantifiers, relations) is 100% unchanged —
     NEVER uses fuzzy edit distance as a substitute for semantic fidelity.
   - Under an empty ``approved_mappings`` table, ANY character modification is rejected.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pgcompany.contracts.llm import LLMMessage, LLMProvider, LLMRequest
from pgcompany.prompts import render_prompt

FidelityPolicy = Literal["exact_verbatim", "slot_constrained", "free_adapt"]
_VALID_POLICIES: frozenset[str] = frozenset({"exact_verbatim", "slot_constrained", "free_adapt"})


class SlotFidelityViolationError(ValueError):
    """Raised fail-closed whenever a rewrite mutates non-slot bytes or violates policy."""


@dataclass(frozen=True)
class SlotSpan:
    """Exact non-overlapping character span ``[char_start, char_end)`` inside ``source_text``."""

    slot_id: str
    char_start: int
    char_end: int
    original_text: str

    def __post_init__(self) -> None:
        if not self.slot_id.strip():
            raise ValueError("SlotSpan.slot_id must be non-empty")
        if type(self.char_start) is not int or self.char_start < 0:
            raise ValueError(f"SlotSpan.char_start must be int >= 0, got {self.char_start!r}")
        if type(self.char_end) is not int or self.char_end <= self.char_start:
            raise ValueError(
                f"SlotSpan.char_end ({self.char_end!r}) must be > char_start ({self.char_start!r})"
            )
        if len(self.original_text) != (self.char_end - self.char_start):
            raise ValueError(
                f"SlotSpan({self.slot_id!r}) original_text length {len(self.original_text)} != "
                f"span width {self.char_end - self.char_start}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "original_text": self.original_text,
        }


@dataclass(frozen=True)
class ApprovedSlotMapping:
    """Single approved replacement option addressable ONLY by its integer ``mapping_index``."""

    mapping_index: int
    slot_id: str
    source_value: str
    target_value: str
    target_entity_id: str | None = None

    def __post_init__(self) -> None:
        if type(self.mapping_index) is not int or self.mapping_index < 0:
            raise ValueError("ApprovedSlotMapping.mapping_index must be a non-negative int")
        if not self.slot_id.strip():
            raise ValueError("ApprovedSlotMapping.slot_id must be non-empty")
        if not self.source_value or not self.target_value:
            raise ValueError("ApprovedSlotMapping source_value and target_value must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mapping_index": self.mapping_index,
            "slot_id": self.slot_id,
            "source_value": self.source_value,
            "target_value": self.target_value,
            "target_entity_id": self.target_entity_id,
        }


@dataclass(frozen=True)
class SlotRewriteResult:
    """Verified rewrite artifact carrying byte-level non-slot proof digest."""

    source_text: str
    rewritten_text: str
    fidelity_policy: FidelityPolicy
    applied_mappings: tuple[ApprovedSlotMapping, ...]
    non_slot_bytes_sha256: str
    selector_prompt_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_text": self.source_text,
            "rewritten_text": self.rewritten_text,
            "fidelity_policy": self.fidelity_policy,
            "applied_mappings": [m.to_dict() for m in self.applied_mappings],
            "non_slot_bytes_sha256": self.non_slot_bytes_sha256,
            "selector_prompt_sha256": self.selector_prompt_sha256,
        }


def _validate_slots_against_source(
    source_text: str,
    slots: Sequence[SlotSpan],
) -> tuple[SlotSpan, ...]:
    ordered = sorted(slots, key=lambda s: (s.char_start, s.char_end))
    seen_ids: set[str] = set()
    prev_end = 0
    for sp in ordered:
        if sp.slot_id in seen_ids:
            raise ValueError(f"Duplicate SlotSpan.slot_id={sp.slot_id!r}")
        seen_ids.add(sp.slot_id)
        if sp.char_end > len(source_text):
            raise ValueError(
                f"SlotSpan({sp.slot_id!r}) end {sp.char_end} exceeds source length "
                f"{len(source_text)}"
            )
        if sp.char_start < prev_end:
            raise ValueError(f"Overlapping SlotSpan detected at {sp.slot_id!r}")
        actual = source_text[sp.char_start : sp.char_end]
        if actual != sp.original_text:
            raise ValueError(
                f"SlotSpan({sp.slot_id!r}) original_text={sp.original_text!r} does not match "
                f"source slice {actual!r}"
            )
        prev_end = sp.char_end
    return tuple(ordered)


def _extract_non_slot_segments(source_text: str, ordered_slots: Sequence[SlotSpan]) -> list[str]:
    segments: list[str] = []
    cursor = 0
    for sp in ordered_slots:
        segments.append(source_text[cursor : sp.char_start])
        cursor = sp.char_end
    segments.append(source_text[cursor:])
    return segments


def _hash_non_slot_bytes(segments: Sequence[str]) -> str:
    h = hashlib.sha256()
    for seg in segments:
        raw = seg.encode("utf-8")
        h.update(len(raw).to_bytes(4, "big"))
        h.update(raw)
    return h.hexdigest()


def verify_proposed_rewrite_byte_fidelity(
    source_text: str,
    proposed_text: str,
    *,
    slots: Sequence[SlotSpan],
    approved_mappings: Sequence[ApprovedSlotMapping],
) -> tuple[ApprovedSlotMapping, ...]:
    """Byte-level verify that ``proposed_text`` differs from ``source_text`` ONLY inside
    declared ``slots`` using approved mappings (ZERO non-slot byte changes allowed).

    Returns the exact tuple of ``ApprovedSlotMapping`` entries applied. Raises
    ``SlotFidelityViolationError`` if ANY non-slot character (e.g. a deleted "不"/"not",
    modified date, quantifier, punctuation, or whitespace) differs, or if ``approved_mappings``
    is empty and any character changed.
    """
    ordered_slots = _validate_slots_against_source(source_text, slots)

    if not approved_mappings:
        if proposed_text.encode("utf-8") != source_text.encode("utf-8"):
            raise SlotFidelityViolationError(
                "Empty approved_mappings forbids any character edit in slot_constrained mode"
            )
        return ()

    if not ordered_slots:
        if proposed_text.encode("utf-8") != source_text.encode("utf-8"):
            raise SlotFidelityViolationError(
                "No declared slots exist; any character modification is forbidden"
            )
        return ()

    by_slot: dict[str, list[ApprovedSlotMapping]] = {}
    for m in approved_mappings:
        by_slot.setdefault(m.slot_id, []).append(m)

    segments = _extract_non_slot_segments(source_text, ordered_slots)
    # Memoized exact backtracking over (slot_idx, byte_pos): guarantees O(N * L) worst-case
    # latency (no O(2^N) DoS on ambiguous slots) while preserving strict byte-for-byte fidelity!
    prop_bytes = proposed_text.encode("utf-8")
    seg_bytes = [s.encode("utf-8") for s in segments]
    failed: set[tuple[int, int]] = set()

    def _match(
        idx: int, pos: int, chosen: list[ApprovedSlotMapping]
    ) -> list[ApprovedSlotMapping] | None:
        state_key = (idx, pos)
        if state_key in failed:
            return None
        sb = seg_bytes[idx]
        if prop_bytes[pos : pos + len(sb)] != sb:
            failed.add(state_key)
            return None
        pos += len(sb)
        if idx == len(ordered_slots):
            if pos == len(prop_bytes):
                return chosen
            failed.add(state_key)
            return None

        sp = ordered_slots[idx]
        # Candidate values: approved targets first (matching source_value), or unchanged original
        candidates: list[tuple[bytes, ApprovedSlotMapping | None]] = []
        for m in by_slot.get(sp.slot_id, ()):
            if m.source_value == sp.original_text:
                candidates.append((m.target_value.encode("utf-8"), m))
        candidates.append((sp.original_text.encode("utf-8"), None))

        for val_b, mapping in candidates:
            if prop_bytes[pos : pos + len(val_b)] == val_b:
                next_chosen = [*chosen, mapping] if mapping is not None else chosen
                res = _match(idx + 1, pos + len(val_b), next_chosen)
                if res is not None:
                    return res
        failed.add(state_key)
        return None

    matched = _match(0, 0, [])
    if matched is None:
        raise SlotFidelityViolationError(
            "Byte-level non-slot fidelity violation: proposed rewrite altered text outside "
            "approved slot spans (e.g. negation, date, quantifier, or unapproved substitution)"
        )
    return tuple(matched)


def parse_mapping_index_selection(
    raw_json_text: str,
    *,
    valid_indices: set[int],
) -> tuple[int, ...]:
    """Strictly parse LLM JSON ``{"selected_indices": [<int>, ...]}``."""
    try:
        parsed = json.loads(raw_json_text)
    except json.JSONDecodeError as exc:
        raise SlotFidelityViolationError(f"Slot selector returned invalid JSON: {exc.msg}") from exc
    if not isinstance(parsed, Mapping) or "selected_indices" not in parsed:
        raise SlotFidelityViolationError(
            "Slot selector JSON must be an object containing 'selected_indices'"
        )
    raw_indices = parsed["selected_indices"]
    if not isinstance(raw_indices, list):
        raise SlotFidelityViolationError("'selected_indices' must be a JSON array of integers")
    selected: list[int] = []
    seen: set[int] = set()
    for item in raw_indices:
        if type(item) is not int or item not in valid_indices:
            raise SlotFidelityViolationError(
                f"Unapproved or non-integer mapping index {item!r}; allowed={sorted(valid_indices)}"
            )
        if item in seen:
            raise SlotFidelityViolationError(f"Duplicate mapping index {item} in selection")
        seen.add(item)
        selected.append(item)
    return tuple(selected)


def apply_strict_slot_rewrite(
    source_text: str,
    *,
    fidelity_policy: FidelityPolicy = "slot_constrained",
    slots: Sequence[SlotSpan] = (),
    approved_mappings: Sequence[ApprovedSlotMapping] = (),
    selected_mapping_indices: Sequence[int] | None = None,
    proposed_text: str | None = None,
    selector_prompt_sha256: str = "",
) -> SlotRewriteResult:
    """Apply or verify a task prompt rewrite under the declared ``fidelity_policy``."""
    if fidelity_policy not in _VALID_POLICIES:
        raise ValueError(f"Unsupported fidelity_policy={fidelity_policy!r}")
    if not source_text:
        raise ValueError("source_text must be non-empty")

    ordered_slots = _validate_slots_against_source(source_text, slots)
    non_slot_segs = _extract_non_slot_segments(source_text, ordered_slots)
    non_slot_sha = _hash_non_slot_bytes(non_slot_segs)

    # Validate unique mapping_index & slot binding
    by_index: dict[int, ApprovedSlotMapping] = {}
    slot_map = {s.slot_id: s for s in ordered_slots}
    for m in approved_mappings:
        if m.mapping_index in by_index:
            raise ValueError(f"Duplicate mapping_index={m.mapping_index} in approved_mappings")
        sp = slot_map.get(m.slot_id)
        if sp is None:
            raise ValueError(f"ApprovedSlotMapping references unknown slot_id={m.slot_id!r}")
        if m.source_value != sp.original_text:
            raise ValueError(
                f"ApprovedSlotMapping({m.mapping_index}) source_value={m.source_value!r} != "
                f"SlotSpan({sp.slot_id!r}).original_text={sp.original_text!r}"
            )
        by_index[m.mapping_index] = m

    if fidelity_policy == "exact_verbatim":
        if selected_mapping_indices:
            raise SlotFidelityViolationError(
                "exact_verbatim policy forbids applying any slot mappings"
            )
        if proposed_text is not None and proposed_text.encode("utf-8") != source_text.encode(
            "utf-8"
        ):
            raise SlotFidelityViolationError(
                "exact_verbatim policy forbids any byte difference from source_text"
            )
        return SlotRewriteResult(
            source_text=source_text,
            rewritten_text=source_text,
            fidelity_policy="exact_verbatim",
            applied_mappings=(),
            non_slot_bytes_sha256=_hash_non_slot_bytes([source_text]),
            selector_prompt_sha256=selector_prompt_sha256,
        )

    if fidelity_policy == "free_adapt":
        target_text = proposed_text if proposed_text is not None else source_text
        if not target_text.strip():
            raise SlotFidelityViolationError("free_adapt rewritten text must be non-empty")
        return SlotRewriteResult(
            source_text=source_text,
            rewritten_text=target_text,
            fidelity_policy="free_adapt",
            applied_mappings=(),
            non_slot_bytes_sha256=_hash_non_slot_bytes([target_text]),
            selector_prompt_sha256=selector_prompt_sha256,
        )

    # --- slot_constrained (strict program-executed replacement + byte-level assertion) ---
    if proposed_text is not None and selected_mapping_indices is not None:
        raise ValueError(
            "Cannot specify both proposed_text and selected_mapping_indices in "
            "slot_constrained mode (choose one explicit input contract)"
        )
    if proposed_text is not None:
        applied = verify_proposed_rewrite_byte_fidelity(
            source_text,
            proposed_text,
            slots=ordered_slots,
            approved_mappings=approved_mappings,
        )
        return SlotRewriteResult(
            source_text=source_text,
            rewritten_text=proposed_text,
            fidelity_policy="slot_constrained",
            applied_mappings=applied,
            non_slot_bytes_sha256=non_slot_sha,
            selector_prompt_sha256=selector_prompt_sha256,
        )

    indices = tuple(selected_mapping_indices or ())
    if not approved_mappings:
        if indices:
            raise SlotFidelityViolationError(
                "Empty approved_mappings forbids selecting any mapping indices"
            )
        return SlotRewriteResult(
            source_text=source_text,
            rewritten_text=source_text,
            fidelity_policy="slot_constrained",
            applied_mappings=(),
            non_slot_bytes_sha256=non_slot_sha,
            selector_prompt_sha256=selector_prompt_sha256,
        )

    chosen_by_slot: dict[str, ApprovedSlotMapping] = {}
    chosen_list: list[ApprovedSlotMapping] = []
    for idx in indices:
        if type(idx) is not int:
            raise SlotFidelityViolationError(
                f"Mapping index must be int, got {type(idx).__name__} ({idx!r})"
            )
        selected_m = by_index.get(idx)
        if selected_m is None:
            raise SlotFidelityViolationError(
                f"Mapping index {idx} is not in approved_mappings {sorted(by_index)}"
            )
        if selected_m.slot_id in chosen_by_slot:
            raise SlotFidelityViolationError(
                f"Multiple mappings selected for the same slot_id={selected_m.slot_id!r}"
            )
        chosen_by_slot[selected_m.slot_id] = selected_m
        chosen_list.append(selected_m)

    # Deterministic exact span assembly
    parts: list[str] = []
    for seg_idx, sp in enumerate(ordered_slots):
        parts.append(non_slot_segs[seg_idx])
        slot_m = chosen_by_slot.get(sp.slot_id)
        parts.append(slot_m.target_value if slot_m is not None else sp.original_text)
    parts.append(non_slot_segs[-1])
    rewritten = "".join(parts)

    # Independent byte-level round-trip verification of non-slot segments!
    verify_proposed_rewrite_byte_fidelity(
        source_text,
        rewritten,
        slots=ordered_slots,
        approved_mappings=approved_mappings,
    )
    return SlotRewriteResult(
        source_text=source_text,
        rewritten_text=rewritten,
        fidelity_policy="slot_constrained",
        applied_mappings=tuple(chosen_list),
        non_slot_bytes_sha256=non_slot_sha,
        selector_prompt_sha256=selector_prompt_sha256,
    )


async def select_and_apply_slot_rewrite_async(
    source_text: str,
    *,
    slots: Sequence[SlotSpan],
    approved_mappings: Sequence[ApprovedSlotMapping],
    llm_provider: LLMProvider | None = None,
    profile_id: str | None = None,
    prompt_override_dir: Path | None = None,
) -> SlotRewriteResult:
    """Ask ``llm_provider`` ONLY for approved mapping indices, then apply deterministically."""
    ordered_slots = _validate_slots_against_source(source_text, slots)
    rendered = render_prompt(
        "evaluation/slot_rewrite_selector",
        {
            "source_text": source_text,
            "slots_json": json.dumps([s.to_dict() for s in ordered_slots], ensure_ascii=False),
            "mappings_json": json.dumps(
                [m.to_dict() for m in approved_mappings], ensure_ascii=False
            ),
        },
        override_dir=prompt_override_dir,
    )
    if not approved_mappings:
        return apply_strict_slot_rewrite(
            source_text,
            fidelity_policy="slot_constrained",
            slots=ordered_slots,
            approved_mappings=(),
            selected_mapping_indices=(),
            selector_prompt_sha256=rendered.prompt_sha256,
        )

    if llm_provider is not None:
        req = LLMRequest(
            system_prefix="Return strict JSON with 'selected_indices' only.",
            messages=(LLMMessage(role="user", content=rendered.text),),
            tools=(),
            profile_id=profile_id,
            caller_family="eval_slot_rewrite",
            max_output_tokens=128,
            temperature=0.0,
        )
        resp = await llm_provider.complete(req)
        selected = parse_mapping_index_selection(
            resp.text,
            valid_indices={m.mapping_index for m in approved_mappings},
        )
    else:
        # Deterministic offline default: pick the first approved mapping per declared slot
        seen_slots: set[str] = set()
        picked: list[int] = []
        for m in approved_mappings:
            if m.slot_id not in seen_slots:
                seen_slots.add(m.slot_id)
                picked.append(m.mapping_index)
        selected = tuple(picked)

    return apply_strict_slot_rewrite(
        source_text,
        fidelity_policy="slot_constrained",
        slots=ordered_slots,
        approved_mappings=approved_mappings,
        selected_mapping_indices=selected,
        selector_prompt_sha256=rendered.prompt_sha256,
    )


__all__ = [
    "ApprovedSlotMapping",
    "FidelityPolicy",
    "SlotFidelityViolationError",
    "SlotRewriteResult",
    "SlotSpan",
    "apply_strict_slot_rewrite",
    "parse_mapping_index_selection",
    "select_and_apply_slot_rewrite_async",
    "verify_proposed_rewrite_byte_fidelity",
]
