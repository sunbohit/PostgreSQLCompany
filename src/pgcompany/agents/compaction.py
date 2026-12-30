"""Loss-aware conversation compaction, tool-pair guard & 5-point fidelity checker (TC-12).

Strictly obeys ``R2-AGENTS-NO-STORE`` (pure logic over ``pgcompany.contracts.*``; zero DB
access, zero ``httpx`` imports).

Core guarantees (Chapter 09 / TC-12):
1. Atomic tool-pair preservation: ``truncate_messages_preserving_tool_pairs()`` and
   ``DeterministicCompactor`` NEVER orphan a ``tool_result`` or sever an ``assistant.tool_calls``
   group at ANY character budget (``max_chars >= 1``).
2. Five falsifiable fidelity regression checks (``check_compaction_fidelity()``):
   (1) ``open_obligations_preserved`` — active obligations stay listed and non-done;
   (2) ``conditionals_preserved`` — conditionals/pending qualifiers never flattened into facts;
   (3) ``negations_preserved`` — negations/refusals/cancellations never dropped;
   (4) ``responsibility_attribution_preserved`` — dual-party promise vs delegation never swapped;
   (5) ``versions_dates_and_refs_preserved`` — entity IDs, versions & dates preserved with zero
       fabrication.
3. Offline reproducibility (STOP CONDITION): ``DeterministicCompactor`` runs 100% deterministically
   offline; ``LLMBackedCompactor`` validates every LLM draft against all 5 checks and
   automatically falls back to ``DeterministicCompactor`` if any check fails.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from pgcompany.agents._compaction_fidelity import (
    SENTENCE_SPLIT_RE,
    CompactionFidelityReport,
    FidelityCheckItem,
    check_compaction_fidelity,
    score_sentence_salience,
)
from pgcompany.contracts.llm import (
    LLMBudgetExceededError,
    LLMError,
    LLMMessage,
    LLMProvider,
    LLMRequest,
)
from pgcompany.contracts.observation import ObservedObligation
from pgcompany.prompts import render_prompt


@dataclass(frozen=True)
class AtomicMessageBlock:
    """Indivisible dialog unit (either 1 standalone message or assistant tool_calls + results)."""

    messages: tuple[LLMMessage, ...]

    @property
    def char_length(self) -> int:
        return sum(_message_char_len(m) for m in self.messages)

    @property
    def is_tool_pair(self) -> bool:
        return bool(self.messages and self.messages[0].tool_calls)


@dataclass(frozen=True)
class PairingViolation:
    message_index: int
    kind: str
    detail: str


@dataclass(frozen=True)
class CompactionResult:
    """Output of deterministic or fidelity-gated LLM conversation compaction."""

    compacted_messages: tuple[LLMMessage, ...]
    summary_text: str
    fidelity_report: CompactionFidelityReport
    original_chars: int
    compacted_chars: int
    compacted_block_count: int
    kept_recent_block_count: int
    used_fallback: bool = False
    rejected_llm_report: CompactionFidelityReport | None = None
    prompt_sha256: str | None = None


def _message_char_len(msg: LLMMessage) -> int:
    total = len(msg.content)
    for tc in msg.tool_calls:
        total += len(tc.name) + len(tc.call_id) + len(tc.raw_arguments_json)
    if msg.tool_call_id:
        total += len(msg.tool_call_id)
    return total


def validate_tool_call_pairing(messages: Sequence[LLMMessage]) -> tuple[PairingViolation, ...]:
    """Verify strict ``assistant.tool_calls`` <-> ``tool(tool_call_id)`` pairing invariant."""
    violations: list[PairingViolation] = []
    pending_ids: dict[str, int] = {}
    seen_in_group: set[str] = set()

    for idx, msg in enumerate(messages):
        if msg.role == "tool":
            cid = msg.tool_call_id or ""
            if cid not in pending_ids:
                violations.append(
                    PairingViolation(
                        idx,
                        "orphan_tool_result",
                        f"Orphan tool_result for unmatched tool_call_id={cid!r}",
                    )
                )
            elif cid in seen_in_group:
                violations.append(
                    PairingViolation(
                        idx,
                        "duplicate_tool_result",
                        f"Duplicate tool_result for tool_call_id={cid!r}",
                    )
                )
            else:
                seen_in_group.add(cid)
            continue

        # Any non-tool message closes the preceding assistant tool_calls group.
        if pending_ids:
            missing = sorted(set(pending_ids) - seen_in_group)
            for mid in missing:
                violations.append(
                    PairingViolation(
                        pending_ids[mid],
                        "missing_tool_result",
                        f"Assistant tool_call {mid!r} has no matching tool_result",
                    )
                )
            pending_ids = {}
            seen_in_group = set()

        if msg.role == "assistant" and msg.tool_calls:
            for tc in msg.tool_calls:
                if tc.call_id in pending_ids:
                    violations.append(
                        PairingViolation(
                            idx,
                            "duplicate_tool_call_id",
                            f"Duplicate call_id {tc.call_id!r} in assistant tool_calls",
                        )
                    )
                pending_ids[tc.call_id] = idx

    if pending_ids:
        missing = sorted(set(pending_ids) - seen_in_group)
        for mid in missing:
            violations.append(
                PairingViolation(
                    pending_ids[mid],
                    "missing_tool_result",
                    f"Trailing assistant tool_call {mid!r} has no matching tool_result",
                )
            )
    return tuple(violations)


def group_atomic_message_blocks(messages: Sequence[LLMMessage]) -> tuple[AtomicMessageBlock, ...]:
    """Partition messages into indivisible blocks that never split ``tool_use``/``tool_result``."""
    blocks: list[AtomicMessageBlock] = []
    idx = 0
    n = len(messages)
    while idx < n:
        msg = messages[idx]
        if msg.role == "assistant" and msg.tool_calls:
            expected = {tc.call_id for tc in msg.tool_calls}
            group = [msg]
            idx += 1
            while idx < n and messages[idx].role == "tool":
                if messages[idx].tool_call_id in expected:
                    group.append(messages[idx])
                    idx += 1
                else:
                    break
            blocks.append(AtomicMessageBlock(tuple(group)))
        else:
            blocks.append(AtomicMessageBlock((msg,)))
            idx += 1
    return tuple(blocks)


def _shrink_single_block(block: AtomicMessageBlock, max_chars: int) -> AtomicMessageBlock:
    """Trim only message body text inside a single atomic block without touching ``tool_calls``."""
    if block.char_length <= max_chars:
        return block
    per_msg = max(16, max_chars // max(1, len(block.messages)))
    shrunk: list[LLMMessage] = []
    for m in block.messages:
        if len(m.content) > per_msg:
            trimmed = m.content[: max(1, per_msg - 1)] + "…"
            shrunk.append(
                LLMMessage(
                    role=m.role,
                    content=trimmed,
                    tool_calls=m.tool_calls,
                    tool_call_id=m.tool_call_id,
                    tool_name=m.tool_name,
                )
            )
        else:
            shrunk.append(m)
    return AtomicMessageBlock(tuple(shrunk))


def truncate_messages_preserving_tool_pairs(
    messages: Sequence[LLMMessage],
    *,
    max_chars: int,
    keep_recent_blocks: int = 1,
) -> tuple[LLMMessage, ...]:
    """Truncate a message sequence to fit ``max_chars`` while NEVER breaking tool pairs.

    Drops oldest complete ``AtomicMessageBlock``s first; if a single remaining atomic block still
    exceeds ``max_chars``, trims message text bodies while keeping all ``assistant.tool_calls``
    and matching ``tool(tool_call_id=...)`` messages strictly paired.
    """
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1, got {max_chars!r}")
    if not messages:
        return ()

    blocks = list(group_atomic_message_blocks(messages))
    min_keep = max(1, min(keep_recent_blocks, len(blocks)))

    # Drop oldest whole blocks while above budget (down to min_keep, then down to 1 if still over)
    while len(blocks) > min_keep and sum(b.char_length for b in blocks) > max_chars:
        blocks.pop(0)
    while len(blocks) > 1 and sum(b.char_length for b in blocks) > max_chars:
        blocks.pop(0)

    if len(blocks) == 1 and blocks[0].char_length > max_chars:
        blocks[0] = _shrink_single_block(blocks[0], max_chars)

    return tuple(m for b in blocks for m in b.messages)


class DeterministicCompactor:
    """100% offline deterministic compactor preserving tool pairs & all 5 fidelity invariants."""

    def compact(
        self,
        messages: Sequence[LLMMessage],
        *,
        active_obligations: Sequence[ObservedObligation] = (),
        pinned_task_prompt: str | None = None,
        max_summary_chars: int = 2_000,
        keep_recent_blocks: int = 2,
    ) -> CompactionResult:
        if max_summary_chars < 120:
            raise ValueError(f"max_summary_chars must be >= 120, got {max_summary_chars!r}")
        if keep_recent_blocks < 0:
            raise ValueError(f"keep_recent_blocks must be >= 0, got {keep_recent_blocks!r}")

        original_chars = sum(_message_char_len(m) for m in messages)
        blocks = group_atomic_message_blocks(messages)
        if not blocks or len(blocks) <= keep_recent_blocks:
            kept = tuple(messages)
            return CompactionResult(
                compacted_messages=kept,
                summary_text="",
                fidelity_report=check_compaction_fidelity((), "", active_obligations=()),
                original_chars=original_chars,
                compacted_chars=original_chars,
                compacted_block_count=0,
                kept_recent_block_count=len(blocks),
            )

        split_idx = len(blocks) - keep_recent_blocks if keep_recent_blocks > 0 else len(blocks)
        older_blocks = blocks[:split_idx]
        recent_blocks = blocks[split_idx:]
        older_msgs = tuple(m for b in older_blocks for m in b.messages)

        lines: list[str] = [
            "[COMPACTED HISTORY SUMMARY — NON-AUTHORITATIVE; VERIFY AGAINST LEDGER & RECORDS]"
        ]
        if pinned_task_prompt is not None and pinned_task_prompt.strip():
            lines.append(f"Pinned task objective: {pinned_task_prompt.strip()}")
        open_obs = [ob for ob in active_obligations if ob.state in ("open", "waiting")]
        if open_obs:
            lines.append("Active obligations (read-only authoritative ledger):")
            for ob in open_obs:
                due_s = f", due={ob.due_at.isoformat()}" if ob.due_at else ""
                lines.append(
                    f"  - {ob.obligation_id} [{ob.state}] owner={ob.owner_id} "
                    f"requester={ob.requester_id} source={ob.source_entity_id}{due_s}"
                )

        # Extract salient verbatim clauses from older blocks in chronological order
        candidates: list[tuple[int, int, str]] = []
        seen_norm: set[str] = set()
        order = 0
        for msg in older_msgs:
            if not msg.content.strip():
                continue
            for raw_sent in SENTENCE_SPLIT_RE.split(msg.content):
                sent = " ".join(raw_sent.split()).strip()
                if not sent:
                    continue
                norm = sent.lower()
                if norm in seen_norm:
                    continue
                sal = score_sentence_salience(sent)
                if sal > 0:
                    seen_norm.add(norm)
                    candidates.append((sal, order, sent[:280]))
                    order += 1

        # Prioritize highest-salience facts within max_summary_chars, rendered chronologically;
        # under very tight budgets, truncate the top salient clause rather than dropping everything.
        candidates.sort(key=lambda item: (-item[0], item[1]))
        header_len = sum(len(ln) + 1 for ln in lines)
        budget = max(80, max_summary_chars - header_len)
        selected: list[tuple[int, str]] = []
        used = 0
        for _sal, idx_ord, sent in candidates:
            entry = f"- {sent}"
            if used + len(entry) + 1 > budget:
                if not selected and budget >= 24:
                    selected.append((idx_ord, entry[: budget - 2] + "…"))
                    used = budget
                continue
            selected.append((idx_ord, entry))
            used += len(entry) + 1
        selected.sort(key=lambda x: x[0])

        if selected:
            lines.append("Preserved facts (conditions, negations, attribution, versions & dates):")
            lines.extend(entry for _, entry in selected)
        elif not open_obs:
            lines.append("- Earlier turns compacted with no salient pending facts.")

        summary_text = "\n".join(lines)
        report = check_compaction_fidelity(
            older_msgs, summary_text, active_obligations=active_obligations
        )
        recent_msgs = tuple(m for b in recent_blocks for m in b.messages)
        compacted_msgs = (LLMMessage(role="user", content=summary_text), *recent_msgs)
        return CompactionResult(
            compacted_messages=compacted_msgs,
            summary_text=summary_text,
            fidelity_report=report,
            original_chars=original_chars,
            compacted_chars=sum(_message_char_len(m) for m in compacted_msgs),
            compacted_block_count=len(older_blocks),
            kept_recent_block_count=len(recent_blocks),
            used_fallback=False,
        )


class LLMBackedCompactor:
    """Optional LLM compactor gated by the 5 fidelity checks with deterministic fallback."""

    def __init__(
        self,
        provider: LLMProvider,
        *,
        role: str = "compactor",
        profile_id: str | None = None,
        deterministic_fallback: DeterministicCompactor | None = None,
        prompt_override_dir: str | Path | None = None,
    ) -> None:
        self._provider = provider
        self._role = role
        self._profile_id = profile_id
        self._fallback = deterministic_fallback or DeterministicCompactor()
        self._prompt_override_dir = prompt_override_dir

    async def compact(
        self,
        messages: Sequence[LLMMessage],
        *,
        active_obligations: Sequence[ObservedObligation] = (),
        pinned_task_prompt: str | None = None,
        company_id: UUID | None = None,
        max_summary_chars: int = 2_000,
        keep_recent_blocks: int = 2,
    ) -> CompactionResult:
        original_chars = sum(_message_char_len(m) for m in messages)
        blocks = group_atomic_message_blocks(messages)
        if not blocks or len(blocks) <= keep_recent_blocks:
            return self._fallback.compact(
                messages,
                active_obligations=active_obligations,
                pinned_task_prompt=pinned_task_prompt,
                max_summary_chars=max_summary_chars,
                keep_recent_blocks=keep_recent_blocks,
            )

        split_idx = len(blocks) - keep_recent_blocks if keep_recent_blocks > 0 else len(blocks)
        older_blocks = blocks[:split_idx]
        recent_blocks = blocks[split_idx:]
        older_msgs = tuple(m for b in older_blocks for m in b.messages)

        ob_lines = "\n".join(
            f"- {ob.obligation_id} [{ob.state}] owner={ob.owner_id} "
            f"requester={ob.requester_id} source={ob.source_entity_id}"
            for ob in active_obligations
            if ob.state in ("open", "waiting")
        )
        transcript = "\n".join(f"[{m.role}] {m.content}" for m in older_msgs if m.content.strip())
        rendered_sys = render_prompt(
            "agents/dialog_compaction", override_dir=self._prompt_override_dir
        )
        req = LLMRequest(
            role=self._role if self._profile_id is None else None,
            profile_id=self._profile_id,
            company_id=company_id,
            caller_family="compaction",
            system_prefix=rendered_sys.text,
            messages=(
                LLMMessage(
                    role="user",
                    content=(
                        f"Active obligations:\n{ob_lines or '(none)'}\n\n"
                        f"Conversation to compact:\n{transcript}"
                    ),
                ),
            ),
            max_output_tokens=min(1_024, max(128, max_summary_chars // 2)),
        )
        try:
            resp = await self._provider.complete(req)
        except LLMBudgetExceededError:
            # Never swallow OQ-03 hard per-company budget circuit breaker!
            raise
        except LLMError:
            fb = self._fallback.compact(
                messages,
                active_obligations=active_obligations,
                pinned_task_prompt=pinned_task_prompt,
                max_summary_chars=max_summary_chars,
                keep_recent_blocks=keep_recent_blocks,
            )
            return CompactionResult(
                compacted_messages=fb.compacted_messages,
                summary_text=fb.summary_text,
                fidelity_report=fb.fidelity_report,
                original_chars=fb.original_chars,
                compacted_chars=fb.compacted_chars,
                compacted_block_count=fb.compacted_block_count,
                kept_recent_block_count=fb.kept_recent_block_count,
                used_fallback=True,
                rejected_llm_report=None,
                prompt_sha256=rendered_sys.prompt_sha256,
            )

        candidate = resp.text.strip()[:max_summary_chars]
        llm_report = check_compaction_fidelity(
            older_msgs, candidate, active_obligations=active_obligations
        )
        if not llm_report.passed:
            fb = self._fallback.compact(
                messages,
                active_obligations=active_obligations,
                pinned_task_prompt=pinned_task_prompt,
                max_summary_chars=max_summary_chars,
                keep_recent_blocks=keep_recent_blocks,
            )
            return CompactionResult(
                compacted_messages=fb.compacted_messages,
                summary_text=fb.summary_text,
                fidelity_report=fb.fidelity_report,
                original_chars=fb.original_chars,
                compacted_chars=fb.compacted_chars,
                compacted_block_count=fb.compacted_block_count,
                kept_recent_block_count=fb.kept_recent_block_count,
                used_fallback=True,
                rejected_llm_report=llm_report,
                prompt_sha256=rendered_sys.prompt_sha256,
            )

        header = "[COMPACTED HISTORY SUMMARY — NON-AUTHORITATIVE; VERIFY AGAINST LEDGER & RECORDS]"
        if pinned_task_prompt is not None and pinned_task_prompt.strip():
            header += f"\nPinned task objective: {pinned_task_prompt.strip()}"
        summary_text = f"{header}\n{candidate}"
        recent_msgs = tuple(m for b in recent_blocks for m in b.messages)
        compacted_msgs = (LLMMessage(role="user", content=summary_text), *recent_msgs)
        return CompactionResult(
            compacted_messages=compacted_msgs,
            summary_text=summary_text,
            fidelity_report=llm_report,
            original_chars=original_chars,
            compacted_chars=sum(_message_char_len(m) for m in compacted_msgs),
            compacted_block_count=len(older_blocks),
            kept_recent_block_count=len(recent_blocks),
            used_fallback=False,
            prompt_sha256=rendered_sys.prompt_sha256,
        )


__all__ = [
    "AtomicMessageBlock",
    "CompactionFidelityReport",
    "CompactionResult",
    "DeterministicCompactor",
    "FidelityCheckItem",
    "LLMBackedCompactor",
    "PairingViolation",
    "check_compaction_fidelity",
    "group_atomic_message_blocks",
    "truncate_messages_preserving_tool_pairs",
    "validate_tool_call_pairing",
]
