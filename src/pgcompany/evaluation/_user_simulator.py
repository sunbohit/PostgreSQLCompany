"""Knowledge-bounded multi-turn user simulator extracted from ``authoring_session`` (TC-22)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pgcompany.contracts.llm import LLMMessage, LLMProvider, LLMRequest
from pgcompany.contracts.observation import ObservedRecord
from pgcompany.prompts import RenderedPrompt, render_prompt

if TYPE_CHECKING:
    from pgcompany.evaluation.authoring_session import AskerInfoGapCard, AskerLens


@dataclass(frozen=True)
class UserSimulatorReply:
    """Single knowledge-bounded reply from ``BoundedUserSimulator``."""

    text: str
    prompt_sha256: str
    template_sha256: str
    used_llm: bool
    visible_entity_ids_in_scope: tuple[str, ...]


class BoundedUserSimulator:
    """Multi-turn user simulator strictly constrained to the asker's lawful knowledge boundary.

    Structurally accepts ONLY ``AskerInfoGapCard`` and ``ObservedRecord`` rows produced by
    ``AskerLens.observe()`` — NEVER accepts ``TaskContract``, ``EvidenceBundle``, hidden
    propositions, or reference answers.
    """

    def __init__(
        self,
        *,
        info_gap_card: AskerInfoGapCard,
        asker_visible_records: Sequence[ObservedRecord] = (),
        prompt_override_dir: Path | None = None,
    ) -> None:
        self._card = info_gap_card
        self._visible_records = tuple(asker_visible_records)
        self._override_dir = prompt_override_dir

    @classmethod
    def from_asker_lens(
        cls,
        lens: AskerLens,
        *,
        info_gap_card: AskerInfoGapCard,
        observe_limit: int = 25,
        prompt_override_dir: Path | None = None,
    ) -> BoundedUserSimulator:
        env = lens.observe(limit=observe_limit)
        return cls(
            info_gap_card=info_gap_card,
            asker_visible_records=env.records,
            prompt_override_dir=prompt_override_dir,
        )

    @property
    def info_gap_card(self) -> AskerInfoGapCard:
        return self._card

    def _format_visible_context(self) -> str:
        lines: list[str] = []
        seen_titles: set[str] = set()
        for rec in self._visible_records:
            seen_titles.add(rec.title)
            snippet = " ".join(rec.summary_snippet.split())[:220]
            lines.append(f"- [{rec.entity_type}] {rec.title}: {snippet}")
        for idx, title in enumerate(self._card.visible_titles):
            if title not in seen_titles:
                snip = (
                    self._card.visible_snippets[idx]
                    if idx < len(self._card.visible_snippets)
                    else ""
                )
                lines.append(f"- {title}: {' '.join(snip.split())[:220]}")
        return "\n".join(lines) if lines else "- (No visible records available.)"

    def build_turn_request(
        self,
        conversation_history: Sequence[Mapping[str, str]],
        *,
        profile_id: str | None = None,
    ) -> tuple[LLMRequest, RenderedPrompt]:
        """Build a KV-prefix-stable ``LLMRequest`` for one user-simulator turn (zero hidden truth).

        Static role/visible context stays in ``system_prefix`` (maximizing KV Prefix Cache hits
        across multi-turn dialogs), while dynamic ``conversation_history`` is passed in
        ``messages``. Blank or whitespace-only history entries are rejected fail-closed.
        """
        if not conversation_history:
            raise ValueError(
                "BoundedUserSimulator requires genuine conversation_history "
                "(never fabricate trivial greeting turns)"
            )
        msg_turns: list[LLMMessage] = []
        for idx, turn in enumerate(conversation_history):
            raw_content = str(turn.get("content", "")).strip()
            if not raw_content:
                raise ValueError(
                    f"conversation_history[{idx}] has blank content; "
                    "multi-turn simulation requires non-empty substantive turns"
                )
            raw_role = str(turn.get("role", "user")).strip().lower()
            # Map perspective for the user simulator (assistant questions -> user input to reply to)
            msg_role: Literal["user", "assistant"] = "assistant" if raw_role == "user" else "user"
            msg_turns.append(LLMMessage(role=msg_role, content=raw_content))
        msg_turns.append(
            LLMMessage(
                role="user",
                content="Provide your next concise reply strictly within your visible context.",
            )
        )
        rendered = render_prompt(
            "evaluation/user_simulator_turn",
            {
                "asker_name": self._card.asker_name,
                "asker_title": self._card.asker_title,
                "info_gap_summary": f"{self._card.topic} — {self._card.intent_summary}",
                "asker_visible_context": self._format_visible_context(),
            },
            override_dir=self._override_dir,
        )
        req = LLMRequest(
            system_prefix=rendered.text,
            messages=tuple(msg_turns),
            profile_id=profile_id,
            company_id=self._card.company_id,
            caller_family="eval_user_simulator",
            max_output_tokens=256,
            temperature=0.2,
        )
        return req, rendered

    async def respond_async(
        self,
        conversation_history: Sequence[Mapping[str, str]],
        *,
        llm_provider: LLMProvider | None = None,
        profile_id: str | None = None,
    ) -> UserSimulatorReply:
        """Generate a knowledge-bounded follow-up reply (LLM or deterministic offline stub)."""
        req, rendered = self.build_turn_request(conversation_history, profile_id=profile_id)
        vis_ids = tuple(
            dict.fromkeys(
                [*(r.entity_id for r in self._visible_records), *self._card.visible_entity_ids]
            )
        )
        if llm_provider is not None:
            resp = await llm_provider.complete(req)
            return UserSimulatorReply(
                text=resp.text.strip(),
                prompt_sha256=rendered.prompt_sha256,
                template_sha256=rendered.template_sha256,
                used_llm=True,
                visible_entity_ids_in_scope=vis_ids,
            )

        # Deterministic offline reply grounded strictly in AskerInfoGapCard & visible records
        last_msg = str(conversation_history[-1].get("content", "")).lower()
        matched_titles = [
            rec.title
            for rec in self._visible_records
            if any(tok in last_msg for tok in rec.title.lower().split() if len(tok) >= 4)
        ]
        if matched_titles:
            text = (
                f"From what I can see on my end, I only have '{matched_titles[0]}'. "
                f"Could you verify the latest details regarding {self._card.topic}?"
            )
        else:
            text = (
                f"I don't have access to that detail on my side — I just need clarity on "
                f"{self._card.topic} ({self._card.intent_summary})."
            )
        return UserSimulatorReply(
            text=text,
            prompt_sha256=rendered.prompt_sha256,
            template_sha256=rendered.template_sha256,
            used_llm=False,
            visible_entity_ids_in_scope=vis_ids,
        )


__all__ = ["BoundedUserSimulator", "UserSimulatorReply"]
