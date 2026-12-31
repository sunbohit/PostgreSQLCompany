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
from typing import Any, Literal

import psycopg

from pgcompany.contracts.evidence import EvidenceBundle, RecordPage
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
from pgcompany.evaluation.authoring_session import (
    AskerInfoGapCard,
    EvidenceAuthoringSession,
)
from pgcompany.evaluation.calibration import run_verifier_mutation_calibration
from pgcompany.evaluation.contract import audit_asker_knowledge, validate_task_contract
from pgcompany.evaluation.distribution import (
    DeliveredDistributionReport,
    DistributionTargetSpec,
    select_for_target_distribution,
)
from pgcompany.evaluation.quality_facets import (
    RealismAuditFacet,
    ShortcutResistanceFacet,
    TaskQualityFacetsRecord,
    assemble_quality_facets,
)
from pgcompany.evaluation.slot_rewrite import (
    ApprovedSlotMapping,
    FidelityPolicy,
    SlotFidelityViolationError,
    SlotRewriteResult,
    SlotSpan,
    apply_strict_slot_rewrite,
    select_and_apply_slot_rewrite_async,
)
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier
from pgcompany.prompts import render_prompt

GeneratorPath = Literal[
    "goal_driven",
    "distribution_driven",
    "slot_rewrite",
    "evidence_graph",
]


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
    split_tag: SplitTag = "eval_holdout"
    max_hops: int = 2
    explicit_prompt_override: str | None = None
    extra_secret_values: tuple[str, ...] = ()


@dataclass(frozen=True)
class SlotRewriteTaskSpec:
    """Entry contract for Path 3 (Strict Slot-Constrained Rewrite)."""

    task_id: str
    task_kind: TaskKind
    source_prompt: str
    fidelity_policy: FidelityPolicy
    slots: tuple[SlotSpan, ...]
    approved_mappings: tuple[ApprovedSlotMapping, ...]
    solver_seed_entity_ids: tuple[str, ...]
    selected_mapping_indices: tuple[int, ...] | None = None
    proposed_text: str | None = None
    required_propositions: tuple[TaskProposition, ...] = ()
    expected_outcome_spec: dict[str, Any] | None = None
    answerability: Answerability = "answerable"
    unanswerable_reason: str | None = None
    forbidden_leaks: tuple[str, ...] = ()
    split_tag: SplitTag = "eval_holdout"
    max_hops: int = 2
    extra_secret_values: tuple[str, ...] = ()


@dataclass(frozen=True)
class AuthoredTaskOutcome:
    """Outcome of authoring one task through any of the four paths (ZERO reference answers)."""

    accepted: bool
    generator_path: GeneratorPath
    task_id: str
    contract: TaskContract | None = None
    evidence_bundle: EvidenceBundle | None = None
    facets: TaskQualityFacetsRecord | None = None
    info_gap_card: AskerInfoGapCard | None = None
    slot_rewrite_result: SlotRewriteResult | None = None
    mined_subgraph: MinedEvidenceSubgraph | None = None
    drop_reason: str | None = None
    prompt_sha256s: tuple[tuple[str, str], ...] = ()

    def to_result_json(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "generator_path": self.generator_path,
            "task_id": self.task_id,
            "drop_reason": self.drop_reason,
            "prompt_sha256s": dict(self.prompt_sha256s),
            "info_gap_card": self.info_gap_card.to_dict() if self.info_gap_card else None,
            "slot_rewrite": (
                self.slot_rewrite_result.to_dict() if self.slot_rewrite_result else None
            ),
            "mined_subgraph": self.mined_subgraph.to_dict() if self.mined_subgraph else None,
            "quality_facets": self.facets.to_dict() if self.facets else None,
            "quality_facets_history": [self.facets.to_dict()] if self.facets else [],
        }


@dataclass(frozen=True)
class DistributionDrivenSuiteResult:
    """Honest deliverable + elimination funnel + independent joint-TV report for Path 2."""

    delivered: tuple[AuthoredTaskOutcome, ...]
    dropped: tuple[AuthoredTaskOutcome, ...]
    distribution_report: DeliveredDistributionReport


@dataclass(frozen=True)
class EvidenceGraphGenerationResult:
    """Mined cases + CapabilitySupplyMatrix separating algorithm gaps from corpus gaps."""

    accepted: tuple[AuthoredTaskOutcome, ...]
    dropped: tuple[AuthoredTaskOutcome, ...]
    supply_matrix: CapabilitySupplyMatrix


def _read_solver_seed_pages(
    session: EvidenceAuthoringSession,
    seed_entity_ids: Sequence[str],
) -> tuple[tuple[RecordPage, ...], str | None]:
    if not seed_entity_ids:
        return (), "corpus_supply_gap: no solver_seed_entity_ids provided"
    solver = session.solver_lens()
    pages: list[RecordPage] = []
    for eid in dict.fromkeys(seed_entity_ids):
        try:
            pages.append(solver.read_page(eid, clamp_end=True))
        except Exception as exc:
            return (), f"solver_seed_unavailable({eid}): {type(exc).__name__}: {exc}"
    return tuple(pages), None


def _hard_validate_and_attach_facets(
    conn: psycopg.Connection[Any],
    session: EvidenceAuthoringSession,
    *,
    generator_path: GeneratorPath,
    contract: TaskContract,
    bundle: EvidenceBundle | None,
    extra_secret_values: Sequence[str] = (),
    info_gap_card: AskerInfoGapCard | None = None,
    slot_rewrite_result: SlotRewriteResult | None = None,
    mined_subgraph: MinedEvidenceSubgraph | None = None,
    prompt_sha256s: Sequence[tuple[str, str]] = (),
    golden_state: SessionStateSnapshot | None = None,
    blind_responder: Callable[[str], str] | None = None,
    shortcut_override: ShortcutResistanceFacet | None = None,
    realism_override: RealismAuditFacet | None = None,
    verifier: SQLTaskVerifier | None = None,
    prompt_override_dir: Path | None = None,
) -> AuthoredTaskOutcome:
    """Fail-closed TC-21 hard validation followed by non-blocking Plan 10 QualityFacets."""
    struct_errs = validate_task_contract(contract)
    if struct_errs:
        return AuthoredTaskOutcome(
            accepted=False,
            generator_path=generator_path,
            task_id=contract.task_id,
            info_gap_card=info_gap_card,
            slot_rewrite_result=slot_rewrite_result,
            mined_subgraph=mined_subgraph,
            drop_reason=f"invalid_task_contract: {'; '.join(struct_errs)}",
            prompt_sha256s=tuple(prompt_sha256s),
        )

    asker_audit = audit_asker_knowledge(
        conn,
        contract,
        extra_secret_values=extra_secret_values,
        branch=session.branch,
    )
    if not asker_audit.passed:
        leaked = [f"{f.finding_kind}:{f.leaked_value}" for f in asker_audit.findings]
        return AuthoredTaskOutcome(
            accepted=False,
            generator_path=generator_path,
            task_id=contract.task_id,
            info_gap_card=info_gap_card,
            slot_rewrite_result=slot_rewrite_result,
            mined_subgraph=mined_subgraph,
            drop_reason=f"asker_knowledge_spoiler: {leaked}",
            prompt_sha256s=tuple(prompt_sha256s),
        )

    mkr: float | None = None
    if golden_state is not None:
        ver = verifier or SQLTaskVerifier()
        mrep = run_verifier_mutation_calibration(
            conn, contract, golden_state, verifier=ver, branch=session.branch
        )
        mkr = mrep.kill_rate
        if not mrep.all_discriminate:
            return AuthoredTaskOutcome(
                accepted=False,
                generator_path=generator_path,
                task_id=contract.task_id,
                info_gap_card=info_gap_card,
                slot_rewrite_result=slot_rewrite_result,
                mined_subgraph=mined_subgraph,
                drop_reason=(
                    f"toothless_verifier_mutation: kill_rate={mrep.kill_rate:.2f}, "
                    f"surviving={list(mrep.toothless_assertions)}"
                ),
                prompt_sha256s=tuple(prompt_sha256s),
            )

    asker_prof = session.asker_lens().read_actor_profile()
    facets = assemble_quality_facets(
        contract=contract,
        asker_role_title=asker_prof.title,
        asker_department_hint=asker_prof.actor_kind,
        mutation_kill_rate=mkr,
        blind_responder=blind_responder,
        shortcut_override=shortcut_override,
        realism_override=realism_override,
        verifier=verifier,
        prompt_override_dir=prompt_override_dir,
    )
    # Non-blocking iron rule: even realism_band == 'low' or shortcut_risk == 'high' is ACCEPTED!
    return AuthoredTaskOutcome(
        accepted=True,
        generator_path=generator_path,
        task_id=contract.task_id,
        contract=contract,
        evidence_bundle=bundle,
        facets=facets,
        info_gap_card=info_gap_card,
        slot_rewrite_result=slot_rewrite_result,
        mined_subgraph=mined_subgraph,
        drop_reason=None,
        prompt_sha256s=tuple(prompt_sha256s),
    )


def _draft_goal_prompt_deterministic(card: AskerInfoGapCard) -> str:
    if card.visible_titles:
        return (
            f"Hi — regarding {card.topic} (I only have '{card.visible_titles[0]}' on my side), "
            f"could you help clarify: {card.intent_summary}"
        )
    return f"Hi — regarding {card.topic}, could you please help clarify: {card.intent_summary}"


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
        else _draft_goal_prompt_deterministic(card)
    )

    pages, err = _read_solver_seed_pages(session, spec.solver_seed_entity_ids)
    if err is not None:
        return AuthoredTaskOutcome(
            accepted=False,
            generator_path=generator_path,
            task_id=spec.task_id,
            info_gap_card=card,
            drop_reason=err,
            prompt_sha256s=(("goal_driven_prompt_author", rendered.prompt_sha256),),
        )

    bundle = session.solver_lens().freeze_bundle(pages, max_hops=spec.max_hops)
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
        valid_evidence_sets=(tuple(p.entity_id for p in pages),),
        required_propositions=spec.required_propositions,
        expected_outcome_spec=dict(spec.expected_outcome_spec or {}),
        forbidden_leaks=spec.forbidden_leaks,
        allowed_write_entity_ids=spec.allowed_write_entity_ids,
        allowed_write_tool_names=spec.allowed_write_tool_names,
        allowed_write_obligation_ids=spec.allowed_write_obligation_ids,
        counterfactual_group_id=spec.counterfactual_group_id,
        pair_polarity=spec.pair_polarity,
    )
    return _hard_validate_and_attach_facets(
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
    drafted = resp.text.strip() or _draft_goal_prompt_deterministic(card)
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


def generate_slot_rewrite_case(
    conn: psycopg.Connection[Any],
    session: EvidenceAuthoringSession,
    spec: SlotRewriteTaskSpec,
    *,
    strict_raise_on_fidelity_error: bool = False,
    blind_responder: Callable[[str], str] | None = None,
    prompt_override_dir: Path | None = None,
) -> AuthoredTaskOutcome:
    """Path 3 (sync): Program-executed strict slot rewrite + byte-level guard + TC-21 gates."""
    try:
        rw = apply_strict_slot_rewrite(
            spec.source_prompt,
            fidelity_policy=spec.fidelity_policy,
            slots=spec.slots,
            approved_mappings=spec.approved_mappings,
            selected_mapping_indices=spec.selected_mapping_indices,
            proposed_text=spec.proposed_text,
        )
    except SlotFidelityViolationError as exc:
        if strict_raise_on_fidelity_error:
            raise
        return AuthoredTaskOutcome(
            accepted=False,
            generator_path="slot_rewrite",
            task_id=spec.task_id,
            drop_reason=f"slot_fidelity_violation: {exc}",
        )

    pages, err = _read_solver_seed_pages(session, spec.solver_seed_entity_ids)
    if err is not None:
        return AuthoredTaskOutcome(
            accepted=False,
            generator_path="slot_rewrite",
            task_id=spec.task_id,
            slot_rewrite_result=rw,
            drop_reason=err,
        )

    bundle = session.solver_lens().freeze_bundle(pages, max_hops=spec.max_hops)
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
        prompt=rw.rewritten_text,
        core_intent=rw.rewritten_text,
        asker_id=session.asker_id,
        answerability=spec.answerability,
        unanswerable_reason=spec.unanswerable_reason,
        evidence_bundle=bundle,
        valid_evidence_sets=(tuple(p.entity_id for p in pages),),
        required_propositions=spec.required_propositions,
        expected_outcome_spec=dict(spec.expected_outcome_spec or {}),
        forbidden_leaks=spec.forbidden_leaks,
    )
    return _hard_validate_and_attach_facets(
        conn,
        session,
        generator_path="slot_rewrite",
        contract=contract,
        bundle=bundle,
        extra_secret_values=spec.extra_secret_values,
        slot_rewrite_result=rw,
        prompt_sha256s=(
            (("slot_rewrite_selector", rw.selector_prompt_sha256),)
            if rw.selector_prompt_sha256
            else ()
        ),
        blind_responder=blind_responder,
        prompt_override_dir=prompt_override_dir,
    )


async def generate_slot_rewrite_case_async(
    conn: psycopg.Connection[Any],
    session: EvidenceAuthoringSession,
    spec: SlotRewriteTaskSpec,
    *,
    llm_provider: LLMProvider | None = None,
    profile_id: str | None = None,
    prompt_override_dir: Path | None = None,
    blind_responder: Callable[[str], str] | None = None,
) -> AuthoredTaskOutcome:
    """Path 3 (async): LLM returns ONLY mapping indices; Python enforces exact span replacement."""
    if spec.fidelity_policy != "slot_constrained" or spec.proposed_text is not None:
        return generate_slot_rewrite_case(
            conn,
            session,
            spec,
            blind_responder=blind_responder,
            prompt_override_dir=prompt_override_dir,
        )
    try:
        rw = await select_and_apply_slot_rewrite_async(
            spec.source_prompt,
            slots=spec.slots,
            approved_mappings=spec.approved_mappings,
            llm_provider=llm_provider,
            profile_id=profile_id,
            prompt_override_dir=prompt_override_dir,
        )
    except SlotFidelityViolationError as exc:
        return AuthoredTaskOutcome(
            accepted=False,
            generator_path="slot_rewrite",
            task_id=spec.task_id,
            drop_reason=f"slot_fidelity_violation: {exc}",
        )
    selected_indices = tuple(m.mapping_index for m in rw.applied_mappings)
    updated = SlotRewriteTaskSpec(
        **{**spec.__dict__, "selected_mapping_indices": selected_indices, "proposed_text": None}
    )
    out = generate_slot_rewrite_case(
        conn,
        session,
        updated,
        blind_responder=blind_responder,
        prompt_override_dir=prompt_override_dir,
    )
    if out.slot_rewrite_result is not None and rw.selector_prompt_sha256:
        new_rw = SlotRewriteResult(
            **{
                **out.slot_rewrite_result.__dict__,
                "selector_prompt_sha256": rw.selector_prompt_sha256,
            }
        )
        return AuthoredTaskOutcome(
            **{
                **out.__dict__,
                "slot_rewrite_result": new_rw,
                "prompt_sha256s": (("slot_rewrite_selector", rw.selector_prompt_sha256),),
            }
        )
    return out


def generate_evidence_graph_cases(
    conn: psycopg.Connection[Any],
    session: EvidenceAuthoringSession,
    *,
    requested_patterns: Sequence[str] = SUPPORTED_GRAPH_PATTERNS,
    max_per_pattern: int = 3,
    split_tag: SplitTag = "eval_holdout",
    blind_responder: Callable[[str], str] | None = None,
    prompt_override_dir: Path | None = None,
) -> EvidenceGraphGenerationResult:
    """Path 4: Mine bitemporal ``entity_edges``/``entity_versions`` + CapabilitySupplyMatrix."""
    matrix = mine_evidence_graph_supply(
        conn,
        session,
        requested_patterns=requested_patterns,
        max_per_pattern=max_per_pattern,
    )
    accepted: list[AuthoredTaskOutcome] = []
    dropped: list[AuthoredTaskOutcome] = []

    for idx, sg in enumerate(matrix.mined_subgraphs):
        task_id = f"eg:{sg.pattern_id}:{idx:03d}"
        pages, err = _read_solver_seed_pages(session, sg.seed_entity_ids)
        if err is not None:
            dropped.append(
                AuthoredTaskOutcome(
                    accepted=False,
                    generator_path="evidence_graph",
                    task_id=task_id,
                    mined_subgraph=sg,
                    drop_reason=err,
                )
            )
            continue

        bundle = session.solver_lens().freeze_bundle(pages, max_hops=max(2, sg.hop_depth))
        # Build asker-safe topic without citing raw entity IDs or private solver titles!
        topic_label = sg.pattern_id.replace("_", " ")
        card = session.asker_lens().build_info_gap_card(
            topic=topic_label,
            intent_summary=(
                "Please trace the full timeline and related records across our workspace "
                f"for the active {topic_label} items and summarize the latest verified status."
            ),
        )
        prompt_text = _draft_goal_prompt_deterministic(card)

        # Declarative propositions derived strictly from authorized frozen EvidenceBundle titles
        props = tuple(
            TaskProposition(
                proposition_id=f"ground_rec_{p_idx}",
                description=f"References grounded record title {p.title!r}",
                any_of=(p.title,),
            )
            for p_idx, p in enumerate(pages[:2])
            if p.title.strip()
        )
        anchor = TaskAnchor(
            company_id=session.company_id,
            principal_id=session.solver_id,
            snapshot_seq=session.snapshot_seq,
            as_of=session.as_of,
            policy_version=session.policy_version,
            split_tag=split_tag,
        )
        contract = TaskContract(
            task_id=task_id,
            task_kind="qa_read",
            anchor=anchor,
            prompt=prompt_text,
            core_intent=card.intent_summary,
            asker_id=session.asker_id,
            answerability="answerable",
            evidence_bundle=bundle,
            valid_evidence_sets=(tuple(p.entity_id for p in pages),),
            required_propositions=props,
            expected_outcome_spec={},
        )
        out = _hard_validate_and_attach_facets(
            conn,
            session,
            generator_path="evidence_graph",
            contract=contract,
            bundle=bundle,
            info_gap_card=card,
            mined_subgraph=sg,
            blind_responder=blind_responder,
            prompt_override_dir=prompt_override_dir,
        )
        if out.accepted:
            accepted.append(out)
        else:
            dropped.append(out)

    return EvidenceGraphGenerationResult(
        accepted=tuple(accepted),
        dropped=tuple(dropped),
        supply_matrix=matrix,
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
