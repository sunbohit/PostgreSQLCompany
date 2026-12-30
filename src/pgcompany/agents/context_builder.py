"""Prefix-Cache-friendly three-section hierarchical context assembler (TC-12 / Chapter 09).

Strictly obeys ``R2-AGENTS-NO-STORE`` (zero ``store/`` imports; zero ``httpx`` imports) and
implements the ``ContextBuilder`` Protocol consumed by ``LLMDecisionAdapter``.

Three-section assembly order (most stable -> most volatile):
  [1. Static Prefix — BYTE-IDENTICAL across turns and activations for KV Prefix Cache]
      Actor stable identity + role responsibilities + org rules + fixed-order static tool array.
      Zero timestamps, zero unread counts, zero dynamic state!
  [2. Quasi-Stable Midsection — Append-only dialog history & atomic tool_use/tool_result pairs]
      Compacted cleanly along atomic tool-pair boundaries via ``DeterministicCompactor`` when
      dialog characters exceed ``max_dialog_chars``.
  [3. Dynamic Tail — Strictly at the end so prefix cache stays warm AND state is never stale]
      Current simulation clock + working hours window + authoritative ``obligations`` ledger
      snapshot + ACL-pruned ``observe()`` records + 4-factor retrieved actor memories + explicit
      belief conflict warnings + current turn request.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from pgcompany.agents.compaction import (
    CompactionResult,
    DeterministicCompactor,
    LLMBackedCompactor,
    group_atomic_message_blocks,
    truncate_messages_preserving_tool_pairs,
    validate_tool_call_pairing,
)
from pgcompany.agents.memory import (
    BeliefConflict,
    RankedMemory,
    detect_belief_conflicts,
    retrieve_relevant_memories,
)
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.llm import LLMMessage
from pgcompany.contracts.observation import (
    ObservationEnvelope,
    ObservedObligation,
)
from pgcompany.contracts.tools import ActorIdentity, ToolShellSpec
from pgcompany.prompts import load_prompt_template

DEFAULT_ORG_RULES: str = load_prompt_template("agents/actor_org_rules").raw_markdown

ObligationsFetcher = Callable[[ObservationEnvelope], Sequence[ObservedObligation]]


@dataclass(frozen=True)
class WorkingHoursWindow:
    """Actor local working-hours & remaining capacity snapshot rendered in Dynamic Tail."""

    timezone_name: str
    shift_start_local: str
    shift_end_local: str
    remaining_work_minutes: float
    is_working_hours: bool = True

    def __post_init__(self) -> None:
        if not self.timezone_name.strip():
            raise ValueError("WorkingHoursWindow.timezone_name must be non-empty")
        if self.remaining_work_minutes < 0.0:
            raise ValueError("WorkingHoursWindow.remaining_work_minutes must be >= 0.0")


@dataclass(frozen=True)
class StaticPrefixBundle:
    """Immutable Section-1 Prefix-Cache payload and its byte-exact SHA-256 fingerprint."""

    system_text: str
    tools: tuple[ToolShellSpec, ...]
    sha256: str
    prompt_sha256: str = ""


@dataclass(frozen=True)
class AssembledContext:
    """Complete 3-section assembled context ready for ``LLMRequest``."""

    static_prefix: StaticPrefixBundle
    messages: tuple[LLMMessage, ...]
    dynamic_tail_text: str
    obligations: tuple[ObservedObligation, ...]
    retrieved_memories: tuple[RankedMemory, ...]
    belief_conflicts: tuple[BeliefConflict, ...]
    compaction_result: CompactionResult | None = None


def build_static_prefix(
    actor: ActorIdentity,
    visible_tools: Sequence[ToolShellSpec],
    *,
    org_rules: str | None = None,
    role_responsibilities: str = "",
    prompt_override_dir: str | Path | None = None,
) -> StaticPrefixBundle:
    """Build byte-deterministic Section-1 Static Prefix with fixed canonical tool order.

    Tools are frozen in deterministic sorted order by ``exposed_name`` so single-turn changes
    never shift the tool array or bust cloud KV Prefix Cache. When ``org_rules`` is omitted,
    loads the externalized ``agents/actor_org_rules.md`` asset (with optional override dir).
    """
    if org_rules is None:
        tpl = load_prompt_template("agents/actor_org_rules", override_dir=prompt_override_dir)
        eff_rules = tpl.raw_markdown
        rules_sha = tpl.template_sha256
    else:
        eff_rules = org_rules.strip()
        rules_sha = canonical_sha256({"custom_org_rules": eff_rules})

    ordered_tools = tuple(sorted(visible_tools, key=lambda t: t.exposed_name))
    lines = [
        eff_rules,
        "",
        "=== STABLE ACTOR IDENTITY ===",
        f"Actor ID: {actor.actor_id}",
        f"Display Name: {actor.display_name}",
        f"Actor Kind: {actor.actor_kind}",
        f"Role Title: {actor.role_title or actor.actor_kind}",
        f"Timezone: {actor.timezone}",
    ]
    dept = actor.profile.get("department")
    if isinstance(dept, str) and dept.strip():
        lines.append(f"Department: {dept.strip()}")
    if role_responsibilities.strip():
        lines.extend(["", "=== ROLE RESPONSIBILITIES ===", role_responsibilities.strip()])
    lines.extend(
        [
            "",
            "=== STATIC BUSINESS TOOLS (FIXED ORDER) ===",
            ", ".join(t.exposed_name for t in ordered_tools) or "(none)",
        ]
    )
    system_text = "\n".join(lines)
    prefix_payload = {
        "system_text": system_text,
        "tools": [
            {
                "exposed_name": t.exposed_name,
                "description": t.description,
                "parameters_schema": t.parameters_schema,
            }
            for t in ordered_tools
        ],
    }
    digest = canonical_sha256(prefix_payload)
    return StaticPrefixBundle(
        system_text=system_text,
        tools=ordered_tools,
        sha256=digest,
        prompt_sha256=rules_sha,
    )


def render_dynamic_tail(
    *,
    obs: ObservationEnvelope,
    task_prompt: str,
    obligations: Sequence[ObservedObligation] = (),
    retrieved_memories: Sequence[RankedMemory] = (),
    belief_conflicts: Sequence[BeliefConflict] = (),
    work_window: WorkingHoursWindow | None = None,
    max_records: int = 40,
    include_task_prompt: bool = True,
) -> str:
    """Render Section-3 Dynamic Tail (clock, work window, authoritative obligations, obs, mems)."""
    lines: list[str] = [
        "=== DYNAMIC STATE (CURRENT TURN) ===",
        f"Simulation Clock: {obs.as_of.isoformat()} (snapshot_seq={obs.snapshot_seq})",
        f"Principal: {obs.principal_id}",
    ]
    if work_window is not None:
        status = "in_shift" if work_window.is_working_hours else "off_hours"
        lines.append(
            f"Working Hours ({work_window.timezone_name}): "
            f"{work_window.shift_start_local}-{work_window.shift_end_local} "
            f"[{status}, remaining={work_window.remaining_work_minutes:.0f} min]"
        )

    lines.extend(["", "=== AUTHORITATIVE OBLIGATIONS LEDGER (READ-ONLY KERNEL STATE) ==="])
    if not obligations:
        lines.append("  (no active obligations)")
    else:
        for ob in obligations:
            role_tag = "OWNER" if ob.owner_id == obs.principal_id else "REQUESTER"
            due_s = f", due={ob.due_at.isoformat()}" if ob.due_at else ""
            art_s = f", artifact={ob.required_artifact}" if ob.required_artifact else ""
            lines.append(
                f"  - {ob.obligation_id} [{ob.state}] ({role_tag}; owner={ob.owner_id}, "
                f"requester={ob.requester_id}, kind={ob.obligation_kind}, "
                f"source={ob.source_entity_id}{art_s}{due_s})"
            )

    lines.extend(["", f"=== AUTHORIZED VISIBLE RECORDS ({len(obs.records)} total) ==="])
    if not obs.records:
        lines.append("  (none)")
    else:
        for rec in obs.records[:max_records]:
            parent_note = f" [in {rec.parent_title}]" if rec.parent_title else ""
            snippet = rec.summary_snippet.replace("\n", " ").strip()
            lines.append(
                f"  - {rec.entity_id} (v{rec.version}, {rec.entity_type}, "
                f"available={rec.available_at.isoformat()}){parent_note}: "
                f"{rec.title} — {snippet}"
            )
        if len(obs.records) > max_records:
            lines.append(f"  ... ({len(obs.records) - max_records} more records omitted)")

    if retrieved_memories:
        lines.extend(
            [
                "",
                "=== SUBJECTIVE ACTOR MEMORIES (NON-AUTHORITATIVE; VERIFY AGAINST RECORDS) ===",
            ]
        )
        for item in retrieved_memories:
            m = item.memory
            refs_s = f" refs={list(m.source_entity_refs)}" if m.source_entity_refs else ""
            sup_s = " [SUPERSEDED]" if item.score.is_superseded else ""
            conf_s = f" conf={m.confidence:.2f}" if m.confidence is not None else ""
            lines.append(
                f"  - [{m.memory_kind}@seq={m.observed_seq}{conf_s}{sup_s}]{refs_s} "
                f"{m.content_text}"
            )

    if belief_conflicts:
        lines.extend(["", "=== UNRESOLVED BELIEF CONFLICTS (DO NOT GUESS; VERIFY) ==="])
        for cf in belief_conflicts:
            lines.append(f"  - ({cf.conflict_kind}) {cf.summary}")

    if include_task_prompt and task_prompt.strip():
        lines.extend(["", "=== TASK ===", task_prompt.strip()])
    return "\n".join(lines)


def render_dynamic_tail_delta(
    *,
    obs: ObservationEnvelope,
    obligations: Sequence[ObservedObligation],
    previous_record_versions: Mapping[str, int],
    previous_memory_ids: frozenset[UUID],
    retrieved_memories: Sequence[RankedMemory] = (),
    belief_conflicts: Sequence[BeliefConflict] = (),
    work_window: WorkingHoursWindow | None = None,
    task_prompt_reminder: str | None = None,
) -> str:
    """Render a compact Section-3 incremental state delta for Turn 2+ (O(N + T*delta)).

    Preserves the byte-identical KV Prefix Cache of earlier turns while avoiding O(T^2) history
    bloat when ``snapshot_seq`` or simulation clock advances every turn.
    """
    lines: list[str] = [
        "=== DYNAMIC STATE DELTA ===",
        f"Simulation Clock: {obs.as_of.isoformat()} (snapshot_seq={obs.snapshot_seq})",
    ]
    if work_window is not None:
        status = "in_shift" if work_window.is_working_hours else "off_hours"
        lines.append(
            f"Working Hours ({work_window.timezone_name}): "
            f"[{status}, remaining={work_window.remaining_work_minutes:.0f} min]"
        )

    lines.append("Active obligations ledger:")
    if not obligations:
        lines.append("  (none)")
    else:
        for ob in obligations:
            lines.append(f"  - {ob.obligation_id} [{ob.state}] owner={ob.owner_id}")

    changed_recs = [
        rec for rec in obs.records if previous_record_versions.get(rec.entity_id) != rec.version
    ]
    if changed_recs:
        lines.append(f"New/updated authorized records ({len(changed_recs)}):")
        for rec in changed_recs[:20]:
            snippet = rec.summary_snippet.replace("\n", " ").strip()
            lines.append(f"  - {rec.entity_id} (v{rec.version}): {rec.title} — {snippet}")

    new_mems = [
        item for item in retrieved_memories if item.memory.memory_id not in previous_memory_ids
    ]
    if new_mems:
        lines.append("New subjective memories (non-authoritative):")
        for item in new_mems:
            m = item.memory
            lines.append(f"  - [{m.memory_kind}@seq={m.observed_seq}] {m.content_text}")

    if belief_conflicts:
        lines.append("Active belief conflicts:")
        for cf in belief_conflicts:
            lines.append(f"  - ({cf.conflict_kind}) {cf.summary}")

    if task_prompt_reminder and task_prompt_reminder.strip():
        lines.extend(["", "=== TASK ===", task_prompt_reminder.strip()])
    return "\n".join(lines)


class HierarchicalContextBuilder:
    """Three-section Prefix-Cache context builder implementing ``LLMDecisionAdapter`` seam."""

    def __init__(
        self,
        *,
        actor: ActorIdentity,
        visible_tools: Sequence[ToolShellSpec],
        org_rules: str | None = None,
        role_responsibilities: str = "",
        prompt_override_dir: str | Path | None = None,
        obligations_fetcher: ObligationsFetcher | None = None,
        work_window_provider: Callable[[ObservationEnvelope], WorkingHoursWindow | None]
        | None = None,
        compactor: DeterministicCompactor | None = None,
        async_compactor: LLMBackedCompactor | None = None,
        max_dialog_chars: int = 16_000,
        max_summary_chars: int = 2_000,
        keep_recent_blocks: int = 2,
        max_memories: int = 8,
    ) -> None:
        if max_dialog_chars < 256:
            raise ValueError(f"max_dialog_chars must be >= 256, got {max_dialog_chars!r}")
        self._static_prefix = build_static_prefix(
            actor,
            visible_tools,
            org_rules=org_rules,
            role_responsibilities=role_responsibilities,
            prompt_override_dir=prompt_override_dir,
        )
        self._obligations_fetcher = obligations_fetcher
        self._work_window_provider = work_window_provider
        self._compactor = compactor or DeterministicCompactor()
        self._async_compactor = async_compactor
        self._max_dialog_chars = max_dialog_chars
        self._max_summary_chars = max_summary_chars
        self._keep_recent_blocks = keep_recent_blocks
        self._max_memories = max_memories
        self._last_tail_fingerprint: str | None = None
        self._rendered_record_versions: dict[str, int] = {}
        self._rendered_memory_ids: set[UUID] = set()

    @property
    def static_prefix(self) -> StaticPrefixBundle:
        return self._static_prefix

    def _finalize_assembled(
        self,
        *,
        obs: ObservationEnvelope,
        task_prompt: str,
        mid_msgs: tuple[LLMMessage, ...],
        eff_obs: tuple[ObservedObligation, ...],
        eff_window: WorkingHoursWindow | None,
        semantic_scores: Mapping[UUID, float] | None,
        append_dynamic_tail: bool,
        delta_mode: bool,
        compaction_res: CompactionResult | None,
    ) -> AssembledContext:
        truncated_after_compact = False
        if mid_msgs and sum(b.char_length for b in group_atomic_message_blocks(mid_msgs)) > (
            self._max_dialog_chars
        ):
            mid_msgs = truncate_messages_preserving_tool_pairs(
                mid_msgs,
                max_chars=self._max_dialog_chars,
                keep_recent_blocks=max(1, self._keep_recent_blocks),
            )
            truncated_after_compact = True

        retrieved = retrieve_relevant_memories(
            obs.memories,
            query_text=task_prompt,
            obs=obs,
            obligations=eff_obs,
            semantic_scores=semantic_scores,
            top_k=self._max_memories,
            expected_actor_id=obs.principal_id,
        )
        conflicts = detect_belief_conflicts(
            obs.memories, obs=obs, expected_actor_id=obs.principal_id
        )
        need_task_in_tail: bool = (
            not mid_msgs
            or truncated_after_compact
            or (
                compaction_res is not None
                and compaction_res.compacted_block_count > 0
                and bool(task_prompt.strip())
                and task_prompt.strip() not in compaction_res.summary_text
            )
        )
        if delta_mode and mid_msgs:
            tail_text = render_dynamic_tail_delta(
                obs=obs,
                obligations=eff_obs,
                previous_record_versions=self._rendered_record_versions,
                previous_memory_ids=frozenset(self._rendered_memory_ids),
                retrieved_memories=retrieved,
                belief_conflicts=conflicts,
                work_window=eff_window,
                task_prompt_reminder=task_prompt if need_task_in_tail else None,
            )
        else:
            tail_text = render_dynamic_tail(
                obs=obs,
                task_prompt=task_prompt,
                obligations=eff_obs,
                retrieved_memories=retrieved,
                belief_conflicts=conflicts,
                work_window=eff_window,
                include_task_prompt=need_task_in_tail,
            )

        should_append = append_dynamic_tail or (
            truncated_after_compact and bool(task_prompt.strip())
        )
        final_msgs = (
            (*mid_msgs, LLMMessage(role="user", content=tail_text)) if should_append else mid_msgs
        )
        violations = validate_tool_call_pairing(final_msgs)
        if violations:
            raise ValueError(f"Assembled context violated tool-call pairing: {violations!r}")

        if should_append:
            self._rendered_record_versions = {r.entity_id: r.version for r in obs.records}
            self._rendered_memory_ids.update(item.memory.memory_id for item in retrieved)

        return AssembledContext(
            static_prefix=self._static_prefix,
            messages=final_msgs,
            dynamic_tail_text=tail_text,
            obligations=eff_obs,
            retrieved_memories=retrieved,
            belief_conflicts=conflicts,
            compaction_result=compaction_res,
        )

    def assemble(
        self,
        *,
        obs: ObservationEnvelope,
        task_prompt: str,
        dialog_history: Sequence[LLMMessage] = (),
        obligations: Sequence[ObservedObligation] | None = None,
        work_window: WorkingHoursWindow | None = None,
        semantic_scores: Mapping[UUID, float] | None = None,
        append_dynamic_tail: bool = True,
        delta_mode: bool = False,
    ) -> AssembledContext:
        """Assemble Sections [1. Static Prefix] -> [2. Quasi-Stable Dialog] -> [3. Dynamic Tail]."""
        eff_obs = (
            tuple(obligations)
            if obligations is not None
            else (
                tuple(self._obligations_fetcher(obs))
                if self._obligations_fetcher is not None
                else ()
            )
        )
        eff_window = (
            work_window
            if work_window is not None
            else (
                self._work_window_provider(obs) if self._work_window_provider is not None else None
            )
        )

        compaction_res: CompactionResult | None = None
        mid_msgs = tuple(dialog_history)
        mid_chars = sum(b.char_length for b in group_atomic_message_blocks(mid_msgs))
        if mid_msgs and mid_chars > self._max_dialog_chars:
            compaction_res = self._compactor.compact(
                mid_msgs,
                active_obligations=eff_obs,
                pinned_task_prompt=task_prompt,
                max_summary_chars=self._max_summary_chars,
                keep_recent_blocks=self._keep_recent_blocks,
            )
            mid_msgs = compaction_res.compacted_messages

        return self._finalize_assembled(
            obs=obs,
            task_prompt=task_prompt,
            mid_msgs=mid_msgs,
            eff_obs=eff_obs,
            eff_window=eff_window,
            semantic_scores=semantic_scores,
            append_dynamic_tail=append_dynamic_tail,
            delta_mode=delta_mode,
            compaction_res=compaction_res,
        )

    async def aassemble(
        self,
        *,
        obs: ObservationEnvelope,
        task_prompt: str,
        dialog_history: Sequence[LLMMessage] = (),
        obligations: Sequence[ObservedObligation] | None = None,
        work_window: WorkingHoursWindow | None = None,
        semantic_scores: Mapping[UUID, float] | None = None,
        append_dynamic_tail: bool = True,
        delta_mode: bool = False,
    ) -> AssembledContext:
        """Async assembly seam supporting optional ``LLMBackedCompactor`` (with ``company_id``)."""
        eff_obs = (
            tuple(obligations)
            if obligations is not None
            else (
                tuple(self._obligations_fetcher(obs))
                if self._obligations_fetcher is not None
                else ()
            )
        )
        eff_window = (
            work_window
            if work_window is not None
            else (
                self._work_window_provider(obs) if self._work_window_provider is not None else None
            )
        )

        compaction_res: CompactionResult | None = None
        mid_msgs = tuple(dialog_history)
        mid_chars = sum(b.char_length for b in group_atomic_message_blocks(mid_msgs))
        if mid_msgs and mid_chars > self._max_dialog_chars:
            if self._async_compactor is not None:
                compaction_res = await self._async_compactor.compact(
                    mid_msgs,
                    active_obligations=eff_obs,
                    pinned_task_prompt=task_prompt,
                    company_id=obs.company_id,
                    max_summary_chars=self._max_summary_chars,
                    keep_recent_blocks=self._keep_recent_blocks,
                )
            else:
                compaction_res = self._compactor.compact(
                    mid_msgs,
                    active_obligations=eff_obs,
                    pinned_task_prompt=task_prompt,
                    max_summary_chars=self._max_summary_chars,
                    keep_recent_blocks=self._keep_recent_blocks,
                )
            mid_msgs = compaction_res.compacted_messages

        return self._finalize_assembled(
            obs=obs,
            task_prompt=task_prompt,
            mid_msgs=mid_msgs,
            eff_obs=eff_obs,
            eff_window=eff_window,
            semantic_scores=semantic_scores,
            append_dynamic_tail=append_dynamic_tail,
            delta_mode=delta_mode,
            compaction_res=compaction_res,
        )

    def _compute_turn_context_plan(
        self,
        *,
        obs: ObservationEnvelope,
        turn_number: int,
    ) -> tuple[tuple[ObservedObligation, ...], str, bool, bool]:
        eff_obs = (
            tuple(self._obligations_fetcher(obs)) if self._obligations_fetcher is not None else ()
        )
        tail_fp = canonical_sha256(
            {
                "snapshot_seq": obs.snapshot_seq,
                "as_of": obs.as_of.isoformat(),
                "record_versions": [(r.entity_id, r.version) for r in obs.records],
                "memory_ids": [str(m.memory_id) for m in obs.memories],
                "obligations": [(o.obligation_id, o.state, o.witness_commit_seq) for o in eff_obs],
            }
        )
        if turn_number == 1:
            self._rendered_record_versions = {}
            self._rendered_memory_ids = set()
            return eff_obs, tail_fp, True, False
        state_changed = tail_fp != self._last_tail_fingerprint
        return eff_obs, tail_fp, state_changed, True

    def build_turn_context(
        self,
        *,
        obs: ObservationEnvelope,
        task_prompt: str,
        history: Sequence[LLMMessage],
        turn_number: int,
    ) -> tuple[str | None, tuple[LLMMessage, ...]]:
        """Sync ``ContextBuilder`` Protocol hook for ``LLMDecisionAdapter``."""
        eff_obs, tail_fp, append_tail, delta_mode = self._compute_turn_context_plan(
            obs=obs, turn_number=turn_number
        )
        assembled = self.assemble(
            obs=obs,
            task_prompt=task_prompt,
            dialog_history=() if turn_number == 1 else history,
            obligations=eff_obs,
            append_dynamic_tail=append_tail,
            delta_mode=delta_mode,
        )
        self._last_tail_fingerprint = tail_fp
        return self._static_prefix.system_text, assembled.messages

    async def abuild_turn_context(
        self,
        *,
        obs: ObservationEnvelope,
        task_prompt: str,
        history: Sequence[LLMMessage],
        turn_number: int,
    ) -> tuple[str | None, tuple[LLMMessage, ...]]:
        """Async ``ContextBuilder`` hook routing compaction through ``aassemble()``."""
        eff_obs, tail_fp, append_tail, delta_mode = self._compute_turn_context_plan(
            obs=obs, turn_number=turn_number
        )
        assembled = await self.aassemble(
            obs=obs,
            task_prompt=task_prompt,
            dialog_history=() if turn_number == 1 else history,
            obligations=eff_obs,
            append_dynamic_tail=append_tail,
            delta_mode=delta_mode,
        )
        self._last_tail_fingerprint = tail_fp
        return self._static_prefix.system_text, assembled.messages


__all__ = [
    "DEFAULT_ORG_RULES",
    "AssembledContext",
    "HierarchicalContextBuilder",
    "ObligationsFetcher",
    "StaticPrefixBundle",
    "WorkingHoursWindow",
    "build_static_prefix",
    "render_dynamic_tail",
    "render_dynamic_tail_delta",
]
