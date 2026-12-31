"""Four entry-contract task generation paths over shared Dual-Lens ``EvidenceAuthoringSession``.

Paths (TC-22):
1. **Goal-Driven** (``generate_goal_driven_case`` / ``..._async``): produces ``AskerInfoGapCard``
   strictly via ``AskerLens`` BEFORE drafting the question, then binds frozen ``EvidenceBundle``
   & declarative assertions via ``SolverEvidenceLens`` (zero free-text reference answers!).
2. **Distribution-Driven** (``generate_distribution_driven_suite``): generates & hard-validates
   candidates, runs exact marginal + pairwise joint TV selection on the final usable surviving
   set with independent reclassification, and delivers honestly short on corpus supply gaps.
3. **Strict Slot-Constrained Rewrite** (``generate_slot_rewrite_case`` / ``..._async``): applies
   program-executed span replacement with byte-level non-slot verification + asker-spoiler audit.
4. **Evidence-Graph Bottom-Up** (``generate_evidence_graph_cases``): mines multi-hop bitemporal
   ``entity_versions`` / ``entity_edges`` structures and outputs a ``CapabilitySupplyMatrix``
   distinguishing ``algorithm_unsupported`` from ``corpus_supply_gap``.

Every hard-valid task attaches non-blocking 4-dimensional Plan 10 ``TaskQualityFacetsRecord``
(never silently dropping ``realism_band == 'low'`` or ``shortcut_risk == 'high'``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg

from pgcompany.contracts.evidence import ScopeCompletenessReceipt
from pgcompany.contracts.llm import LLMMessage, LLMProvider, LLMRequest
from pgcompany.contracts.trajectory import SessionStateSnapshot
from pgcompany.contracts.verification import (
    Answerability,
    PairPolarity,
    SplitTag,
    TaskAnchor,
    TaskContract,
    TaskKind,
    TaskProposition,
)
from pgcompany.evaluation._graph_miner import (
    SUPPORTED_GRAPH_PATTERNS,
    CapabilitySupplyMatrix,
    MinedEvidenceSubgraph,
    mine_evidence_graph_supply,
)
from pgcompany.evaluation._path_builders import (
    AuthoredTaskOutcome,
    EvidenceGraphGenerationResult,
    GeneratorPath,
    SlotRewriteTaskSpec,
    draft_goal_prompt_deterministic,
    generate_evidence_graph_cases,
    generate_slot_rewrite_case,
    generate_slot_rewrite_case_async,
    hard_validate_and_attach_facets,
    resolve_solver_evidence,
)
from pgcompany.evaluation.authoring_session import EvidenceAuthoringSession
from pgcompany.evaluation.distribution import (
    DeliveredDistributionReport,
    DistributionTargetSpec,
    select_for_target_distribution,
)
from pgcompany.evaluation.quality_facets import (
    RealismAuditFacet,
    ShortcutResistanceFacet,
)
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier
from pgcompany.prompts import render_prompt


@dataclass(frozen=True)
class GoalDrivenTaskSpec:
    """Entry contract for Path 1 (Goal-Driven) & Path 2 candidate cells."""

    task_id: str
    task_kind: TaskKind
    topic: str
    intent_summary: str
    solver_seed_entity_ids: tuple[str, ...]
    required_propositions: tuple[TaskProposition, ...] = ()
    expected_outcome_spec: dict[str, Any] | None = None
    answerability: Answerability = "answerable"
    unanswerable_reason: str | None = None
    forbidden_leaks: tuple[str, ...] = ()
    allowed_write_entity_ids: tuple[str, ...] = ()
    allowed_write_tool_names: tuple[str, ...] = ()
    allowed_write_obligation_ids: tuple[str, ...] = ()
    counterfactual_group_id: str | None = None
    pair_polarity: PairPolarity | None = None
    completeness_receipts: tuple[ScopeCompletenessReceipt, ...] = ()
    split_tag: SplitTag = "eval_holdout"
    max_hops: int = 2
    explicit_prompt_override: str | None = None
    extra_secret_values: tuple[str, ...] = ()


@dataclass(frozen=True)
class DistributionDrivenSuiteResult:
    """Honest deliverable + elimination funnel + independent joint-TV report for Path 2."""

    delivered: tuple[AuthoredTaskOutcome, ...]
    dropped: tuple[AuthoredTaskOutcome, ...]
    distribution_report: DeliveredDistributionReport


def generate_goal_driven_case(
    conn: psycopg.Connection[Any],
    session: EvidenceAuthoringSession,
    spec: GoalDrivenTaskSpec,
    *,
    golden_state: SessionStateSnapshot | None = None,
    blind_responder: Callable[[str], str] | None = None,
    shortcut_override: ShortcutResistanceFacet | None = None,
    realism_override: RealismAuditFacet | None = None,
    verifier: SQLTaskVerifier | None = None,
    prompt_override_dir: Path | None = None,
    generator_path: GeneratorPath = "goal_driven",
) -> AuthoredTaskOutcome:
    """Path 1 (sync): AskerInfoGapCard FIRST -> prompt draft -> Solver EvidenceBundle -> gates."""
    card = session.asker_lens().build_info_gap_card(
        topic=spec.topic,
        intent_summary=spec.intent_summary,
        requested_action_kind=spec.task_kind,
    )
    rendered = render_prompt(
        "evaluation/goal_driven_prompt_author",
        {
            "asker_name": card.asker_name,
            "asker_title": card.asker_title,
            "topic": card.topic,
            "intent_summary": card.intent_summary,
            "visible_context": card.render_visible_context_text(),
        },
        override_dir=prompt_override_dir,
    )
    prompt_text = (
        spec.explicit_prompt_override.strip()
        if spec.explicit_prompt_override is not None
        else draft_goal_prompt_deterministic(card)
    )

    bundle, valid_ev_sets, err = resolve_solver_evidence(
        session,
        seed_entity_ids=spec.solver_seed_entity_ids,
        answerability=spec.answerability,
        pair_polarity=spec.pair_polarity,
        max_hops=spec.max_hops,
        completeness_receipts=spec.completeness_receipts,
    )
    if err is not None:
        return AuthoredTaskOutcome(
            accepted=False,
            generator_path=generator_path,
            task_id=spec.task_id,
            info_gap_card=card,
            drop_reason=err,
            prompt_sha256s=(("goal_driven_prompt_author", rendered.prompt_sha256),),
        )

    anchor = TaskAnchor(
        company_id=session.company_id,
        principal_id=session.solver_id,
        snapshot_seq=session.snapshot_seq,
        as_of=session.as_of,
        policy_version=session.policy_version,
        split_tag=spec.split_tag,
    )
    contract = TaskContract(
        task_id=spec.task_id,
        task_kind=spec.task_kind,
        anchor=anchor,
        prompt=prompt_text,
        core_intent=spec.intent_summary,
        asker_id=session.asker_id,
        answerability=spec.answerability,
        unanswerable_reason=spec.unanswerable_reason,
        evidence_bundle=bundle,
        valid_evidence_sets=valid_ev_sets,
        required_propositions=spec.required_propositions,
        expected_outcome_spec=dict(spec.expected_outcome_spec or {}),
        forbidden_leaks=spec.forbidden_leaks,
        allowed_write_entity_ids=spec.allowed_write_entity_ids,
        allowed_write_tool_names=spec.allowed_write_tool_names,
        allowed_write_obligation_ids=spec.allowed_write_obligation_ids,
        counterfactual_group_id=spec.counterfactual_group_id,
        pair_polarity=spec.pair_polarity,
    )
    return hard_validate_and_attach_facets(
        conn,
        session,
        generator_path=generator_path,
        contract=contract,
        bundle=bundle,
        extra_secret_values=spec.extra_secret_values,
        info_gap_card=card,
        prompt_sha256s=(("goal_driven_prompt_author", rendered.prompt_sha256),),
        golden_state=golden_state,
        blind_responder=blind_responder,
        shortcut_override=shortcut_override,
        realism_override=realism_override,
        verifier=verifier,
        prompt_override_dir=prompt_override_dir,
    )


async def generate_goal_driven_case_async(
    conn: psycopg.Connection[Any],
    session: EvidenceAuthoringSession,
    spec: GoalDrivenTaskSpec,
    *,
    llm_provider: LLMProvider | None = None,
    profile_id: str | None = None,
    prompt_override_dir: Path | None = None,
    blind_responder: Callable[[str], str] | None = None,
) -> AuthoredTaskOutcome:
    """Path 1 (async): drafts question via ``llm_provider`` strictly from ``AskerInfoGapCard``."""
    if llm_provider is None or spec.explicit_prompt_override is not None:
        return generate_goal_driven_case(
            conn,
            session,
            spec,
            blind_responder=blind_responder,
            prompt_override_dir=prompt_override_dir,
        )
    card = session.asker_lens().build_info_gap_card(
        topic=spec.topic,
        intent_summary=spec.intent_summary,
        requested_action_kind=spec.task_kind,
    )
    rendered = render_prompt(
        "evaluation/goal_driven_prompt_author",
        {
            "asker_name": card.asker_name,
            "asker_title": card.asker_title,
            "topic": card.topic,
            "intent_summary": card.intent_summary,
            "visible_context": card.render_visible_context_text(),
        },
        override_dir=prompt_override_dir,
    )
    req = LLMRequest(
        system_prefix="Draft one realistic employee request strictly from the card.",
        messages=(LLMMessage(role="user", content=rendered.text),),
        tools=(),
        profile_id=profile_id,
        company_id=session.company_id,
        caller_family="eval_goal_author",
        max_output_tokens=200,
        temperature=0.3,
    )
    resp = await llm_provider.complete(req)
    drafted = resp.text.strip() or draft_goal_prompt_deterministic(card)
    updated_spec = GoalDrivenTaskSpec(**{**spec.__dict__, "explicit_prompt_override": drafted})
    return generate_goal_driven_case(
        conn,
        session,
        updated_spec,
        blind_responder=blind_responder,
        prompt_override_dir=prompt_override_dir,
    )


def default_independent_contract_classifier(outcome: AuthoredTaskOutcome) -> dict[str, str]:
    """Independent post-elimination classifier reading ONLY verified ``TaskContract`` fields."""
    if outcome.contract is None:
        raise ValueError("Cannot classify an unaccepted AuthoredTaskOutcome without contract")
    c = outcome.contract
    hops = outcome.facets.grounding_depth.hop_count if outcome.facets is not None else 1
    hop_bucket = "multi_hop" if hops >= 2 else "single_hop"
    return {
        "task_kind": c.task_kind,
        "answerability": c.answerability,
        "hop_bucket": hop_bucket,
        "split_tag": c.anchor.split_tag,
    }


def generate_distribution_driven_suite(
    conn: psycopg.Connection[Any],
    session: EvidenceAuthoringSession,
    candidate_specs: Sequence[GoalDrivenTaskSpec],
    *,
    target: DistributionTargetSpec,
    independent_classifier: Callable[[AuthoredTaskOutcome], Mapping[str, str]] | None = None,
    max_per_evidence_cluster: int | None = None,
    blind_responder: Callable[[str], str] | None = None,
    prompt_override_dir: Path | None = None,
) -> DistributionDrivenSuiteResult:
    """Path 2: Hard-validate candidates, select via joint+marginal TV, honestly short-deliver."""
    hard_valid: list[AuthoredTaskOutcome] = []
    dropped: list[AuthoredTaskOutcome] = []

    for spec in candidate_specs:
        out = generate_goal_driven_case(
            conn,
            session,
            spec,
            blind_responder=blind_responder,
            prompt_override_dir=prompt_override_dir,
            generator_path="distribution_driven",
        )
        if out.accepted:
            hard_valid.append(out)
        else:
            dropped.append(out)

    clf = independent_classifier or default_independent_contract_classifier

    def _cluster_key(o: AuthoredTaskOutcome) -> str:
        if o.facets is not None:
            return o.facets.grounding_depth.evidence_cluster_id
        return o.task_id

    delivered, report = select_for_target_distribution(
        hard_valid,
        target=target,
        independent_classifier=clf,
        cluster_key_fn=_cluster_key,
        max_per_evidence_cluster=max_per_evidence_cluster,
    )
    return DistributionDrivenSuiteResult(
        delivered=delivered,
        dropped=tuple(dropped),
        distribution_report=report,
    )


__all__ = [
    "SUPPORTED_GRAPH_PATTERNS",
    "AuthoredTaskOutcome",
    "CapabilitySupplyMatrix",
    "DistributionDrivenSuiteResult",
    "EvidenceGraphGenerationResult",
    "GeneratorPath",
    "GoalDrivenTaskSpec",
    "MinedEvidenceSubgraph",
    "SlotRewriteTaskSpec",
    "default_independent_contract_classifier",
    "generate_distribution_driven_suite",
    "generate_evidence_graph_cases",
    "generate_goal_driven_case",
    "generate_goal_driven_case_async",
    "generate_slot_rewrite_case",
    "generate_slot_rewrite_case_async",
    "mine_evidence_graph_supply",
]
