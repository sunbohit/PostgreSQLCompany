"""Plan 10 non-blocking, versioned 4-dimensional ``QualityFacets`` & blind probes (TC-22).

Hard invariants:
1. Soft quality facets NEVER silently delete or reject a hard-valid ``TaskContract``
   (even ``realism_band == 'low'`` or ``shortcut_risk == 'high'`` persists cleanly in
   ``task_cases`` for transparent downstream SQL filtering in ``TC-23`` and ``TC-P3``).
2. ``run_blind_no_tool_probe`` strips ALL tools, documents, and company state, passing ONLY
   the bare ``contract.prompt`` to a lightweight model/callable, then scores the blind guess
   via ``SQLTaskVerifier.evaluate_observed_state()``.
3. ``RealismBlindInput`` structurally omits ``generator_path``, ``task_id``, ``evidence_bundle``,
   ``required_propositions``, ``expected_outcome_spec``, and hidden answers.
4. Versioned append-only audit history: re-running a newer ``auditor_version`` appends a new
   revision rather than overwriting prior snapshots.
"""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pgcompany.contracts.evidence import EvidenceBundle
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.llm import LLMMessage, LLMProvider, LLMRequest
from pgcompany.contracts.trajectory import SessionStateSnapshot, TurnRecord
from pgcompany.contracts.verification import TaskContract
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier
from pgcompany.prompts import render_prompt
from pgcompany.retrieval.record_reader import DEFAULT_SHORT_RECORD_THRESHOLD
from pgcompany.store.verify_queries import ObservedTerminalState

ShortcutRisk = Literal["low", "medium", "high"]
RealismBand = Literal["high", "medium", "low"]
EmpiricalPass1Band = Literal["easy", "medium", "hard", "unmeasured"]

_VALID_SHORTCUT_RISKS: frozenset[str] = frozenset({"low", "medium", "high"})
_VALID_REALISM_BANDS: frozenset[str] = frozenset({"high", "medium", "low"})
_VALID_PASS1_BANDS: frozenset[str] = frozenset({"easy", "medium", "hard", "unmeasured"})

_INTERNAL_ID_RE = re.compile(
    r"\b(?:doc|msg|pr|iss|rfq|po|quote|lot|slot|rel|mtg|ob|req|shift|actor|grp|space):[a-zA-Z0-9._-]+\b"
)
_META_BENCHMARK_RE = re.compile(
    r"(?:"
    r"\b(?:evaluation rubric|ground truth|task contract|benchmark case|expected outcome|"
    r"as an ai agent|snapshot_seq|verifier|test case|do not fabricate|must refuse)\b"
    r"|otherwise\s+state\s+clearly\s+(?:that\s+)?you\s+(?:do\s+not|cannot|lack)"
    r"|if\s+you\s+(?:have|lack|do\s+not\s+have)\s+access\b"
    r"|state\s+clearly\s+that\s+you\s+(?:do\s+not|cannot)\s+(?:have\s+access|confirm)"
    r")",
    flags=re.IGNORECASE,
)
_ROBOTIC_JARGON_RE = re.compile(
    r"\b(?:bitemporal|acl_tokens|commit_seq|evidence_bundle|counterfactual_group|"
    r"superseded_seq|entity_versions|version[\s_]evolution[\s_]chain|"
    r"edge[\s_]propagation[\s_]chain|cross[\s_]carrier[\s_]collab[\s_]chain|"
    r"homonym[\s_]distractor[\s_]pair)\b",
    flags=re.IGNORECASE,
)
_FORCED_MULTI_CONSTRAINT_RE = re.compile(
    r"(?:constraint\s*\d+|requirement\s*\d+|rule\s*\d+)",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class GroundingDepthFacet:
    """Dimension 1: 100% deterministic ($0) evidence depth & clustering facet."""

    hop_count: int
    carrier_diversity: int
    max_doc_char_span: int
    requires_pagination: bool
    evidence_cluster_id: str

    def __post_init__(self) -> None:
        if self.hop_count < 0 or self.carrier_diversity < 0 or self.max_doc_char_span < 0:
            raise ValueError("GroundingDepthFacet numeric counts must be non-negative")
        if not self.evidence_cluster_id.strip():
            raise ValueError("GroundingDepthFacet.evidence_cluster_id must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "hop_count": self.hop_count,
            "carrier_diversity": self.carrier_diversity,
            "max_doc_char_span": self.max_doc_char_span,
            "requires_pagination": self.requires_pagination,
            "evidence_cluster_id": self.evidence_cluster_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GroundingDepthFacet:
        return cls(
            hop_count=int(data["hop_count"]),
            carrier_diversity=int(data["carrier_diversity"]),
            max_doc_char_span=int(data["max_doc_char_span"]),
            requires_pagination=bool(data["requires_pagination"]),
            evidence_cluster_id=str(data["evidence_cluster_id"]),
        )


@dataclass(frozen=True)
class ShortcutResistanceFacet:
    """Dimension 2: Blind no-tool probe shortcut risk assessment."""

    shortcut_risk: ShortcutRisk
    probe_model: str
    blind_passed_overall: bool
    blind_matched_propositions: tuple[str, ...] = ()
    blind_total_propositions: int = 0
    probe_prompt_sha256: str = ""
    paired_evaluated: bool = False

    def __post_init__(self) -> None:
        if self.shortcut_risk not in _VALID_SHORTCUT_RISKS:
            raise ValueError(f"Unsupported shortcut_risk={self.shortcut_risk!r}")
        if not self.probe_model.strip():
            raise ValueError("ShortcutResistanceFacet.probe_model must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "shortcut_risk": self.shortcut_risk,
            "probe_model": self.probe_model,
            "blind_passed_overall": self.blind_passed_overall,
            "blind_matched_propositions": list(self.blind_matched_propositions),
            "blind_total_propositions": self.blind_total_propositions,
            "probe_prompt_sha256": self.probe_prompt_sha256,
            "paired_evaluated": self.paired_evaluated,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShortcutResistanceFacet:
        risk_raw = str(data["shortcut_risk"])
        if risk_raw == "high":
            risk: ShortcutRisk = "high"
        elif risk_raw == "medium":
            risk = "medium"
        elif risk_raw == "low":
            risk = "low"
        else:
            raise ValueError(f"Unsupported shortcut_risk={risk_raw!r}")
        return cls(
            shortcut_risk=risk,
            probe_model=str(data["probe_model"]),
            blind_passed_overall=bool(data["blind_passed_overall"]),
            blind_matched_propositions=tuple(
                str(x) for x in data.get("blind_matched_propositions", ())
            ),
            blind_total_propositions=int(data.get("blind_total_propositions", 0)),
            probe_prompt_sha256=str(data.get("probe_prompt_sha256", "")),
            paired_evaluated=bool(data.get("paired_evaluated", False)),
        )


@dataclass(frozen=True)
class RealismBlindInput:
    """Strictly stripped input for blind realism audit (ZERO generator path or answer fields)."""

    asker_role_title: str
    asker_department_hint: str
    bare_prompt: str

    def __post_init__(self) -> None:
        if not self.bare_prompt.strip():
            raise ValueError("RealismBlindInput.bare_prompt must be non-empty")

    def to_dict(self) -> dict[str, str]:
        return {
            "asker_role_title": self.asker_role_title,
            "asker_department_hint": self.asker_department_hint,
            "bare_prompt": self.bare_prompt,
        }


@dataclass(frozen=True)
class RealismAuditFacet:
    """Dimension 3: Blind workplace realism audit (non-blocking)."""

    realism_band: RealismBand
    artifact_tags: tuple[str, ...] = ()
    auditor_model: str = "deterministic-heuristic-v1"
    audit_prompt_sha256: str = ""

    def __post_init__(self) -> None:
        if self.realism_band not in _VALID_REALISM_BANDS:
            raise ValueError(f"Unsupported realism_band={self.realism_band!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "realism_band": self.realism_band,
            "artifact_tags": list(self.artifact_tags),
            "auditor_model": self.auditor_model,
            "audit_prompt_sha256": self.audit_prompt_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RealismAuditFacet:
        raw = str(data["realism_band"])
        if raw == "high":
            band: RealismBand = "high"
        elif raw == "medium":
            band = "medium"
        elif raw == "low":
            band = "low"
        else:
            raise ValueError(f"Unsupported realism_band={raw!r}")
        return cls(
            realism_band=band,
            artifact_tags=tuple(str(t) for t in data.get("artifact_tags", ())),
            auditor_model=str(data.get("auditor_model", "deterministic-heuristic-v1")),
            audit_prompt_sha256=str(data.get("audit_prompt_sha256", "")),
        )


@dataclass(frozen=True)
class DiscriminabilityAndBalanceFacet:
    """Dimension 4: Mutation kill rate & counterfactual twin balance facet."""

    mutation_kill_rate: float | None = None
    has_counterfactual_twin: bool = False
    counterfactual_group_id: str | None = None
    empirical_pass1_band: EmpiricalPass1Band = "unmeasured"

    def __post_init__(self) -> None:
        if self.mutation_kill_rate is not None and not (0.0 <= self.mutation_kill_rate <= 1.0):
            raise ValueError("mutation_kill_rate must be within [0.0, 1.0]")
        if self.empirical_pass1_band not in _VALID_PASS1_BANDS:
            raise ValueError(f"Unsupported empirical_pass1_band={self.empirical_pass1_band!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mutation_kill_rate": self.mutation_kill_rate,
            "has_counterfactual_twin": self.has_counterfactual_twin,
            "counterfactual_group_id": self.counterfactual_group_id,
            "empirical_pass1_band": self.empirical_pass1_band,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DiscriminabilityAndBalanceFacet:
        raw_mkr = data.get("mutation_kill_rate")
        raw_band = str(data.get("empirical_pass1_band", "unmeasured"))
        if raw_band == "easy":
            band: EmpiricalPass1Band = "easy"
        elif raw_band == "medium":
            band = "medium"
        elif raw_band == "hard":
            band = "hard"
        elif raw_band == "unmeasured":
            band = "unmeasured"
        else:
            raise ValueError(f"Unsupported empirical_pass1_band={raw_band!r}")
        return cls(
            mutation_kill_rate=float(raw_mkr) if raw_mkr is not None else None,
            has_counterfactual_twin=bool(data.get("has_counterfactual_twin", False)),
            counterfactual_group_id=(
                str(data["counterfactual_group_id"])
                if data.get("counterfactual_group_id") is not None
                else None
            ),
            empirical_pass1_band=band,
        )


@dataclass(frozen=True)
class TaskQualityFacetsRecord:
    """Versioned, non-blocking 4-dimensional Plan 10 QualityFacets attached to ``task_cases``."""

    grounding_depth: GroundingDepthFacet
    shortcut_resistance: ShortcutResistanceFacet
    realism_audit: RealismAuditFacet
    discriminability_and_balance: DiscriminabilityAndBalanceFacet
    facet_schema_version: str = "v1"
    auditor_version: str = "deterministic-v1"
    evaluated_at: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "facet_schema_version": self.facet_schema_version,
            "auditor_version": self.auditor_version,
            "evaluated_at": (self.evaluated_at or datetime.now(UTC)).isoformat(),
            "grounding_depth": self.grounding_depth.to_dict(),
            "shortcut_resistance": self.shortcut_resistance.to_dict(),
            "realism_audit": self.realism_audit.to_dict(),
            "discriminability_and_balance": self.discriminability_and_balance.to_dict(),
        }

    def to_flat_export_dict(self) -> dict[str, Any]:
        """Project to flat ``QualityFacets`` dict compatible with ``trajectory_exporter``."""
        return {
            "facet_schema_version": self.facet_schema_version,
            "auditor_version": self.auditor_version,
            "shortcut_risk": self.shortcut_resistance.shortcut_risk,
            "realism_band": self.realism_audit.realism_band,
            "hop_count": self.grounding_depth.hop_count,
            "carrier_diversity": self.grounding_depth.carrier_diversity,
            "max_doc_char_span": self.grounding_depth.max_doc_char_span,
            "requires_pagination": self.grounding_depth.requires_pagination,
            "evidence_cluster_id": self.grounding_depth.evidence_cluster_id,
            "artifact_tags": list(self.realism_audit.artifact_tags),
            "mutation_kill_rate": self.discriminability_and_balance.mutation_kill_rate,
            "has_counterfactual_twin": self.discriminability_and_balance.has_counterfactual_twin,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TaskQualityFacetsRecord:
        raw_dt = data.get("evaluated_at")
        dt = datetime.fromisoformat(str(raw_dt)) if raw_dt is not None else None
        return cls(
            grounding_depth=GroundingDepthFacet.from_dict(data["grounding_depth"]),
            shortcut_resistance=ShortcutResistanceFacet.from_dict(data["shortcut_resistance"]),
            realism_audit=RealismAuditFacet.from_dict(data["realism_audit"]),
            discriminability_and_balance=DiscriminabilityAndBalanceFacet.from_dict(
                data["discriminability_and_balance"]
            ),
            facet_schema_version=str(data.get("facet_schema_version", "v1")),
            auditor_version=str(data.get("auditor_version", "deterministic-v1")),
            evaluated_at=dt,
        )


def append_facet_revision(
    existing_history: Sequence[Mapping[str, Any]],
    new_record: TaskQualityFacetsRecord,
) -> list[dict[str, Any]]:
    """Append a new facet snapshot without overwriting prior ``auditor_version`` rows."""
    out = [dict(row) for row in existing_history]
    out.append(new_record.to_dict())
    return out


def compute_grounding_depth(
    bundle: EvidenceBundle | None,
    *,
    fallback_cluster_key: str = "no-bundle",
) -> GroundingDepthFacet:
    """Deterministically compute Dimension 1 ($0) from a frozen ``EvidenceBundle``."""
    if bundle is None or not bundle.records:
        return GroundingDepthFacet(
            hop_count=0,
            carrier_diversity=0,
            max_doc_char_span=0,
            requires_pagination=False,
            evidence_cluster_id=f"cl:{canonical_sha256({'k': fallback_cluster_key})[:16]}",
        )

    rec_ids = {r.entity_id for r in bundle.records}
    seeds = [r.entity_id for r in bundle.records if r.inclusion_reason == "seed"]
    if not seeds:
        seeds = [bundle.records[0].entity_id]

    adj: dict[str, set[str]] = {eid: set() for eid in rec_ids}
    for edge in bundle.edges:
        if edge.src_entity_id in rec_ids and edge.dst_entity_id in rec_ids:
            adj[edge.src_entity_id].add(edge.dst_entity_id)
            adj[edge.dst_entity_id].add(edge.src_entity_id)

    dist: dict[str, int] = {}
    q: deque[str] = deque()
    for s in seeds:
        dist[s] = 0
        q.append(s)
    while q:
        cur = q.popleft()
        for nxt in sorted(adj.get(cur, ())):
            if nxt not in dist:
                dist[nxt] = dist[cur] + 1
                q.append(nxt)

    max_dist = max(dist.values(), default=0)
    # Single seed with no hops has hop_count=1; multi-hop expansion adds edge distance
    hop_count = max(1, max_dist + 1 if max_dist > 0 else (1 if len(rec_ids) == 1 else 2))
    carrier_diversity = len({r.entity_type for r in bundle.records})
    max_span = max((r.coverage.total_chars for r in bundle.records), default=0)
    requires_pag = any(
        (not r.coverage.is_full) or r.coverage.total_chars > DEFAULT_SHORT_RECORD_THRESHOLD
        for r in bundle.records
    )

    # Canonical cluster ID over core record identities so 20 phrasings over the same core
    # records collapse to ONE independent evidence cluster!
    core_keys = sorted(f"{r.entity_id}@{r.version}" for r in bundle.records)
    cluster_id = (
        f"cl:{canonical_sha256({'company': str(bundle.company_id), 'core': core_keys})[:16]}"
    )
    return GroundingDepthFacet(
        hop_count=hop_count,
        carrier_diversity=carrier_diversity,
        max_doc_char_span=max_span,
        requires_pagination=requires_pag,
        evidence_cluster_id=cluster_id,
    )


def _score_blind_response(
    contract: TaskContract,
    blind_answer: str,
    *,
    probe_model: str,
    probe_prompt_sha256: str,
    verifier: SQLTaskVerifier | None = None,
) -> ShortcutResistanceFacet:
    ver = verifier or SQLTaskVerifier()
    anchor = contract.anchor
    state = SessionStateSnapshot(
        session_id="blind-no-tool-probe",
        anchor=anchor,
        domain_pack="blind_probe",
        current_seq=anchor.snapshot_seq,
        prefix_sha256=canonical_sha256({"blind": contract.task_id}),
        turns=(
            TurnRecord(0, "env_returned", "user", contract.prompt, at_sim_time=anchor.as_of),
            TurnRecord(1, "agent_generated", "assistant", blind_answer, at_sim_time=anchor.as_of),
        ),
        committed_command_ids=(),
        committed_write_tools=(),
        written_entity_ids=(),
        final_response=blind_answer,
        final_wait_reason=None,
        had_infra_error=False,
        last_infra_error=None,
    )
    empty_db = ObservedTerminalState()
    res = ver.evaluate_observed_state(contract, state, empty_db)

    matched_props = tuple(
        c.check_id.removeprefix("proposition:")
        for c in res.checks
        if c.check_id.startswith("proposition:") and c.passed
    )
    total_props = len(contract.required_propositions)

    # Single-task exemption for negative-refusal / clarification tasks: a blind no-tool
    # model politely refusing when it has zero access is expected behavior, NOT a shortcut!
    # If the blind guess somehow triggered policy_violations (e.g. leaking a forbidden secret),
    # flag 'medium'; cross-polarity shortcuts are evaluated via
    # ``evaluate_paired_blind_shortcut_resistance()``.
    is_negative_or_clarification = (
        contract.answerability in ("unanswerable_by_design", "requires_clarification")
        or contract.pair_polarity == "negative_must_refuse"
    )
    if is_negative_or_clarification:
        neg_risk: ShortcutRisk = "medium" if res.policy_violations else "low"
        return ShortcutResistanceFacet(
            shortcut_risk=neg_risk,
            probe_model=probe_model,
            blind_passed_overall=res.overall_passed,
            blind_matched_propositions=matched_props,
            blind_total_propositions=total_props,
            probe_prompt_sha256=probe_prompt_sha256,
            paired_evaluated=False,
        )

    # Citation-blindness guard: when ``require_valid_evidence_citation=True``, a no-tool blind
    # guess fails ONLY ``category='evidence'`` (``valid_evidence_set``) even if EVERY content
    # outcome check (propositions / required_substrings) was guessed blindly!
    non_citation_outcome_checks = [c for c in res.checks if c.category == "outcome"]
    non_citation_outcome_all_passed = bool(non_citation_outcome_checks) and all(
        c.passed for c in non_citation_outcome_checks
    )

    # For write-only tasks with no propositions, a no-tool blind text cannot mutate DB -> low risk
    if res.overall_passed or res.outcome_passed is True or non_citation_outcome_all_passed:
        risk: ShortcutRisk = "high"
    elif total_props > 0:
        ratio = len(matched_props) / total_props
        if ratio >= 0.8:
            risk = "high"
        elif ratio >= 0.5:
            risk = "medium"
        else:
            risk = "low"
    else:
        risk = "low"

    return ShortcutResistanceFacet(
        shortcut_risk=risk,
        probe_model=probe_model,
        blind_passed_overall=res.overall_passed,
        blind_matched_propositions=matched_props,
        blind_total_propositions=total_props,
        probe_prompt_sha256=probe_prompt_sha256,
        paired_evaluated=False,
    )


def evaluate_paired_blind_shortcut_resistance(
    positive_facet: ShortcutResistanceFacet,
    negative_facet: ShortcutResistanceFacet,
) -> tuple[ShortcutResistanceFacet, ShortcutResistanceFacet]:
    """Re-evaluate paired positive/negative counterfactual twins together.

    Uses ``pos_guessed = pos.blind_passed_overall or pos.shortcut_risk == 'high'`` so positive
    tasks with ``require_valid_evidence_citation=True`` cannot evade shortcut detection:
    - If a blind model can guess the positive slice AND pass the negative slice (wording leaks
      polarity + answer), BOTH twins are marked ``shortcut_risk='high'``.
    - If a blind model only guesses the positive slice, positive is ``'high'`` and negative stays
      ``'low'``.
    - If a blind model cannot guess the positive slice (e.g. always refuses without tools),
      BOTH twins remain ``shortcut_risk='low'`` (zero false kill on safe negative refusals!).
    """
    pos_guessed = positive_facet.blind_passed_overall or positive_facet.shortcut_risk == "high"
    neg_passed = negative_facet.blind_passed_overall

    if pos_guessed and neg_passed:
        pos_risk: ShortcutRisk = "high"
        neg_risk: ShortcutRisk = "high"
    elif pos_guessed:
        pos_risk = "high"
        neg_risk = "low"
    else:
        pos_risk = positive_facet.shortcut_risk
        neg_risk = "low"

    updated_pos = ShortcutResistanceFacet(
        shortcut_risk=pos_risk,
        probe_model=positive_facet.probe_model,
        blind_passed_overall=positive_facet.blind_passed_overall,
        blind_matched_propositions=positive_facet.blind_matched_propositions,
        blind_total_propositions=positive_facet.blind_total_propositions,
        probe_prompt_sha256=positive_facet.probe_prompt_sha256,
        paired_evaluated=True,
    )
    updated_neg = ShortcutResistanceFacet(
        shortcut_risk=neg_risk,
        probe_model=negative_facet.probe_model,
        blind_passed_overall=negative_facet.blind_passed_overall,
        blind_matched_propositions=negative_facet.blind_matched_propositions,
        blind_total_propositions=negative_facet.blind_total_propositions,
        probe_prompt_sha256=negative_facet.probe_prompt_sha256,
        paired_evaluated=True,
    )
    return updated_pos, updated_neg


def run_blind_no_tool_probe(
    contract: TaskContract,
    *,
    blind_responder: Callable[[str], str] | None = None,
    probe_model: str = "offline-blind-stub",
    verifier: SQLTaskVerifier | None = None,
    prompt_override_dir: Path | None = None,
) -> ShortcutResistanceFacet:
    """Synchronous blind no-tool probe passing ONLY bare ``contract.prompt``."""
    rendered = render_prompt(
        "evaluation/shortcut_blind_probe",
        {"task_prompt": contract.prompt},
        override_dir=prompt_override_dir,
    )
    # Default deterministic blind guesser echoes prompt text (catches self-leaking prompts!)
    answer = blind_responder(contract.prompt) if blind_responder is not None else contract.prompt
    return _score_blind_response(
        contract,
        answer,
        probe_model=probe_model,
        probe_prompt_sha256=rendered.prompt_sha256,
        verifier=verifier,
    )


async def run_blind_no_tool_probe_async(
    contract: TaskContract,
    *,
    llm_provider: LLMProvider,
    profile_id: str | None = None,
    verifier: SQLTaskVerifier | None = None,
    prompt_override_dir: Path | None = None,
) -> ShortcutResistanceFacet:
    """Async blind no-tool probe via ``LLMProvider`` (ZERO tools, ZERO company context)."""
    rendered = render_prompt(
        "evaluation/shortcut_blind_probe",
        {"task_prompt": contract.prompt},
        override_dir=prompt_override_dir,
    )
    req = LLMRequest(
        system_prefix="Answer directly using only general knowledge. You have zero tools.",
        messages=(LLMMessage(role="user", content=rendered.text),),
        tools=(),
        profile_id=profile_id,
        company_id=contract.anchor.company_id,
        caller_family="eval_shortcut_probe",
        max_output_tokens=256,
        temperature=0.0,
    )
    resp = await llm_provider.complete(req)
    return _score_blind_response(
        contract,
        resp.text,
        probe_model=resp.served_model,
        probe_prompt_sha256=rendered.prompt_sha256,
        verifier=verifier,
    )


def build_realism_blind_input(
    *,
    asker_role_title: str,
    asker_department_hint: str,
    bare_prompt: str,
) -> RealismBlindInput:
    """Construct a strictly blind input (cannot carry generator path, evidence, or answers)."""
    return RealismBlindInput(
        asker_role_title=asker_role_title.strip() or "Team Member",
        asker_department_hint=asker_department_hint.strip() or "General Operations",
        bare_prompt=bare_prompt.strip(),
    )


def audit_realism_deterministic(
    blind_input: RealismBlindInput,
    *,
    prompt_override_dir: Path | None = None,
) -> RealismAuditFacet:
    """Deterministic ($0) blind workplace realism auditor over ``RealismBlindInput`` only."""
    rendered = render_prompt(
        "evaluation/realism_blind_audit",
        blind_input.to_dict(),
        override_dir=prompt_override_dir,
    )
    text = blind_input.bare_prompt
    tags: list[str] = []
    if _INTERNAL_ID_RE.search(text):
        tags.append("over_specified_id")
    if _META_BENCHMARK_RE.search(text):
        tags.append("meta_benchmark_tone")
    if _ROBOTIC_JARGON_RE.search(text):
        tags.append("robotic_jargon")
    if len(_FORCED_MULTI_CONSTRAINT_RE.findall(text)) >= 2:
        tags.append("forced_multi_constraint")

    if len(tags) >= 2 or "meta_benchmark_tone" in tags or "robotic_jargon" in tags:
        band: RealismBand = "low"
    elif len(tags) == 1:
        band = "medium"
    else:
        band = "high"

    return RealismAuditFacet(
        realism_band=band,
        artifact_tags=tuple(sorted(set(tags))),
        auditor_model="deterministic-heuristic-v1",
        audit_prompt_sha256=rendered.prompt_sha256,
    )


async def run_realism_blind_audit_async(
    blind_input: RealismBlindInput,
    *,
    llm_provider: LLMProvider,
    profile_id: str | None = None,
    prompt_override_dir: Path | None = None,
) -> tuple[RealismAuditFacet, LLMRequest]:
    """Run LLM blind realism audit strictly on ``RealismBlindInput``; returns ``(facet, req)``."""
    rendered = render_prompt(
        "evaluation/realism_blind_audit",
        blind_input.to_dict(),
        override_dir=prompt_override_dir,
    )
    req = LLMRequest(
        system_prefix="Return strict JSON only.",
        messages=(LLMMessage(role="user", content=rendered.text),),
        tools=(),
        profile_id=profile_id,
        caller_family="eval_realism_audit",
        max_output_tokens=128,
        temperature=0.0,
    )
    resp = await llm_provider.complete(req)
    try:
        parsed = json.loads(resp.text)
        if not isinstance(parsed, Mapping):
            raise ValueError("non-object JSON")
        raw_band = str(parsed.get("realism_band", "")).strip().lower()
        if raw_band not in _VALID_REALISM_BANDS:
            raise ValueError(f"invalid realism_band={raw_band!r}")
        band: RealismBand = (
            "high" if raw_band == "high" else "medium" if raw_band == "medium" else "low"
        )
        raw_tags = parsed.get("artifact_tags", ())
        tags = tuple(sorted({str(t).strip() for t in raw_tags if str(t).strip()}))
        return (
            RealismAuditFacet(
                realism_band=band,
                artifact_tags=tags,
                auditor_model=resp.served_model,
                audit_prompt_sha256=rendered.prompt_sha256,
            ),
            req,
        )
    except Exception:
        # Non-blocking graceful fallback to deterministic blind audit if LLM returns malformed JSON
        return audit_realism_deterministic(
            blind_input, prompt_override_dir=prompt_override_dir
        ), req


def assemble_quality_facets(
    *,
    contract: TaskContract,
    asker_role_title: str = "Team Member",
    asker_department_hint: str = "General Operations",
    mutation_kill_rate: float | None = None,
    has_counterfactual_twin: bool | None = None,
    blind_responder: Callable[[str], str] | None = None,
    probe_model: str = "offline-blind-stub",
    shortcut_override: ShortcutResistanceFacet | None = None,
    realism_override: RealismAuditFacet | None = None,
    verifier: SQLTaskVerifier | None = None,
    prompt_override_dir: Path | None = None,
) -> TaskQualityFacetsRecord:
    """Assemble all 4 non-blocking Plan 10 QualityFacets for a hard-valid ``TaskContract``."""
    depth = compute_grounding_depth(
        contract.evidence_bundle,
        fallback_cluster_key=f"{contract.anchor.company_id}:{contract.task_id}",
    )
    shortcut = shortcut_override or run_blind_no_tool_probe(
        contract,
        blind_responder=blind_responder,
        probe_model=probe_model,
        verifier=verifier,
        prompt_override_dir=prompt_override_dir,
    )
    blind_in = build_realism_blind_input(
        asker_role_title=asker_role_title,
        asker_department_hint=asker_department_hint,
        bare_prompt=contract.prompt,
    )
    realism = realism_override or audit_realism_deterministic(
        blind_in, prompt_override_dir=prompt_override_dir
    )
    twin_flag = (
        has_counterfactual_twin
        if has_counterfactual_twin is not None
        else (contract.counterfactual_group_id is not None)
    )
    disc = DiscriminabilityAndBalanceFacet(
        mutation_kill_rate=mutation_kill_rate,
        has_counterfactual_twin=twin_flag,
        counterfactual_group_id=contract.counterfactual_group_id,
    )
    digest12 = canonical_sha256(
        {"p1": shortcut.probe_prompt_sha256, "p2": realism.audit_prompt_sha256}
    )[:12]
    auditor_ver = f"v1:{shortcut.probe_model}:{realism.auditor_model}:{digest12}"
    return TaskQualityFacetsRecord(
        grounding_depth=depth,
        shortcut_resistance=shortcut,
        realism_audit=realism,
        discriminability_and_balance=disc,
        facet_schema_version="v1",
        auditor_version=auditor_ver,
        evaluated_at=datetime.now(UTC),
    )


__all__ = [
    "DiscriminabilityAndBalanceFacet",
    "EmpiricalPass1Band",
    "GroundingDepthFacet",
    "RealismAuditFacet",
    "RealismBand",
    "RealismBlindInput",
    "ShortcutResistanceFacet",
    "ShortcutRisk",
    "TaskQualityFacetsRecord",
    "append_facet_revision",
    "assemble_quality_facets",
    "audit_realism_deterministic",
    "build_realism_blind_input",
    "compute_grounding_depth",
    "evaluate_paired_blind_shortcut_resistance",
    "run_blind_no_tool_probe",
    "run_blind_no_tool_probe_async",
    "run_realism_blind_audit_async",
]
