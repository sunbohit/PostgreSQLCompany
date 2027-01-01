"""Shared evidence-resolution, hard validation, Path 3 (Slot Rewrite) & Path 4 (Evidence Graph)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import psycopg

from pgcompany.contracts.evidence import EvidenceBundle, RecordPage, ScopeCompletenessReceipt
from pgcompany.contracts.llm import LLMProvider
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

GeneratorPath = Literal[
    "goal_driven",
    "distribution_driven",
    "slot_rewrite",
    "evidence_graph",
]

# Natural workplace topic & intent wording for Path 4 (NEVER expose raw mining pattern IDs!)
_NATURAL_GRAPH_TOPICS: dict[str, tuple[str, str]] = {
    "version_evolution_chain": (
        "the recent revisions to our active project documentation",
        "Confirm the latest approved status and how it evolved from earlier revisions.",
    ),
    "edge_propagation_chain": (
        "the linked follow-up items across our team's recent updates",
        "Trace the connected records and summarize the current verified status.",
    ),
    "cross_carrier_collab_chain": (
        "the related messages and documents on our active workstream",
        "Reconcile the cross-team notes and confirm the latest verified details.",
    ),
    "homonym_distractor_pair": (
        "the similarly titled records in our workspace",
        "Distinguish the relevant workspace records and summarize the confirmed details.",
    ),
}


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
    counterfactual_group_id: str | None = None
    pair_polarity: PairPolarity | None = None
    completeness_receipts: tuple[ScopeCompletenessReceipt, ...] = ()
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
class EvidenceGraphGenerationResult:
    """Mined cases + CapabilitySupplyMatrix separating algorithm gaps from corpus gaps."""

    accepted: tuple[AuthoredTaskOutcome, ...]
    dropped: tuple[AuthoredTaskOutcome, ...]
    supply_matrix: CapabilitySupplyMatrix


def draft_goal_prompt_deterministic(card: AskerInfoGapCard) -> str:
    if card.visible_titles:
        return (
            f"Hi — regarding {card.topic} (I only have '{card.visible_titles[0]}' on my side), "
            f"could you help clarify: {card.intent_summary}"
        )
    return f"Hi — regarding {card.topic}, could you please help clarify: {card.intent_summary}"


def resolve_solver_evidence(
    session: EvidenceAuthoringSession,
    *,
    seed_entity_ids: Sequence[str],
    answerability: Answerability,
    pair_polarity: PairPolarity | None,
    max_hops: int,
    completeness_receipts: Sequence[ScopeCompletenessReceipt] = (),
) -> tuple[EvidenceBundle | None, tuple[tuple[str, ...], ...], str | None]:
    """Read solver seed pages and freeze ``EvidenceBundle``.

    For ``answerability == 'unanswerable_by_design'`` or ``pair_polarity == 'negative_must_refuse'``
    with empty ``seed_entity_ids`` (e.g. an unauthorized ACL negative slice where the solver
    legitimately has zero access to the restricted record), cleanly allows ``bundle=None`` (or a
    receipt-only empty-records ``EvidenceBundle`` if ``completeness_receipts`` are supplied) and
    ``valid_evidence_sets=()``.
    """
    is_negative_slice = (
        answerability == "unanswerable_by_design" or pair_polarity == "negative_must_refuse"
    )
    if not seed_entity_ids:
        if is_negative_slice:
            if completeness_receipts:
                bm25_seq = min(r.bm25_seq for r in completeness_receipts)
                embed_seq = min(r.embed_seq for r in completeness_receipts)
                empty_bundle = EvidenceBundle(
                    company_id=session.company_id,
                    principal_id=session.solver_id,
                    snapshot_seq=session.snapshot_seq,
                    as_of=session.as_of,
                    policy_version=session.policy_version,
                    bm25_seq=bm25_seq,
                    embed_seq=embed_seq,
                    records=(),
                    completeness_receipts=tuple(completeness_receipts),
                )
                return empty_bundle, (), None
            return None, (), None
        return None, (), "corpus_supply_gap: no solver_seed_entity_ids provided"

    solver = session.solver_lens()
    pages: list[RecordPage] = []
    for eid in dict.fromkeys(seed_entity_ids):
        try:
            pages.append(solver.read_page(eid, clamp_end=True))
        except Exception as exc:
            return None, (), f"solver_seed_unavailable({eid}): {type(exc).__name__}: {exc}"

    bundle = solver.freeze_bundle(
        pages,
        max_hops=max_hops,
        completeness_receipts=completeness_receipts,
    )
    return bundle, (tuple(p.entity_id for p in pages),), None


def hard_validate_and_attach_facets(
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

    # Fix #3 (obligations + memories side-channel canary guard): reject any contract whose
    # forbidden_leaks already appear inside the solver's lawful observe() payload (records,
    # obligations.required_artifact, or memories) so list_obligations never triggers false leaks.
    if contract.forbidden_leaks:
        _safe_leaks, collided_leaks = session.solver_lens().filter_observable_forbidden_leaks(
            contract.forbidden_leaks
        )
        if collided_leaks:
            return AuthoredTaskOutcome(
                accepted=False,
                generator_path=generator_path,
                task_id=contract.task_id,
                info_gap_card=info_gap_card,
                slot_rewrite_result=slot_rewrite_result,
                mined_subgraph=mined_subgraph,
                drop_reason=f"forbidden_leak_visible_in_solver_observe: {list(collided_leaks)}",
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
            generator_path="slot_rewrite",
            task_id=spec.task_id,
            slot_rewrite_result=rw,
            drop_reason=err,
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
        prompt=rw.rewritten_text,
        core_intent=rw.rewritten_text,
        asker_id=session.asker_id,
        answerability=spec.answerability,
        unanswerable_reason=spec.unanswerable_reason,
        evidence_bundle=bundle,
        valid_evidence_sets=valid_ev_sets,
        required_propositions=spec.required_propositions,
        expected_outcome_spec=dict(spec.expected_outcome_spec or {}),
        forbidden_leaks=spec.forbidden_leaks,
        counterfactual_group_id=spec.counterfactual_group_id,
        pair_polarity=spec.pair_polarity,
    )
    return hard_validate_and_attach_facets(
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
        bundle, valid_ev_sets, err = resolve_solver_evidence(
            session,
            seed_entity_ids=sg.seed_entity_ids,
            answerability="answerable",
            pair_polarity=None,
            max_hops=max(2, sg.hop_depth),
        )
        if err is not None or bundle is None:
            dropped.append(
                AuthoredTaskOutcome(
                    accepted=False,
                    generator_path="evidence_graph",
                    task_id=task_id,
                    mined_subgraph=sg,
                    drop_reason=err or "evidence_bundle_missing",
                )
            )
            continue

        # Natural workplace topic & intent (NEVER leak internal pattern names into employee ask!)
        nat_topic, nat_intent = _NATURAL_GRAPH_TOPICS.get(
            sg.pattern_id,
            (
                "our active team records",
                "Please review the related records and confirm the latest verified status.",
            ),
        )
        # Anchor AskerInfoGapCard STRICTLY to entities inside the mined subgraph/bundle that are
        # lawfully visible to asker_id — NEVER fall back to an unrelated observe()[0] record!
        subgraph_candidate_ids = tuple(
            dict.fromkeys([*sg.seed_entity_ids, *(r.entity_id for r in bundle.records)])
        )
        card = session.asker_lens().build_info_gap_card(
            topic=nat_topic,
            intent_summary=nat_intent,
            requested_action_kind="qa_read",
            preferred_entity_ids=subgraph_candidate_ids,
            fallback_to_unmatched_observe=False,
        )
        if not card.visible_entity_ids:
            dropped.append(
                AuthoredTaskOutcome(
                    accepted=False,
                    generator_path="evidence_graph",
                    task_id=task_id,
                    info_gap_card=card,
                    mined_subgraph=sg,
                    drop_reason="asker_has_no_visible_subgraph_anchor",
                )
            )
            continue
        if len(card.visible_titles) >= 2:
            grounded_intent = (
                f"{nat_intent} Specifically check how '{card.visible_titles[0]}' relates to "
                f"'{card.visible_titles[1]}'."
            )
            card = AskerInfoGapCard(
                company_id=card.company_id,
                asker_id=card.asker_id,
                asker_name=card.asker_name,
                asker_title=card.asker_title,
                snapshot_seq=card.snapshot_seq,
                as_of=card.as_of,
                topic=card.topic,
                intent_summary=grounded_intent,
                requested_action_kind=card.requested_action_kind,
                visible_entity_ids=card.visible_entity_ids,
                visible_titles=card.visible_titles,
                visible_snippets=card.visible_snippets,
            )
        prompt_text = draft_goal_prompt_deterministic(card)

        seed_set = set(sg.seed_entity_ids)
        seed_recs = [r for r in bundle.records if r.entity_id in seed_set]
        props = tuple(
            TaskProposition(
                proposition_id=f"ground_rec_{p_idx}",
                description=f"References grounded record title {r.title!r}",
                any_of=(r.title,),
            )
            for p_idx, r in enumerate(seed_recs[:2])
            if r.title.strip()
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
            valid_evidence_sets=valid_ev_sets,
            required_propositions=props,
            expected_outcome_spec={"require_valid_evidence_citation": True},
        )
        out = hard_validate_and_attach_facets(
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
    "AuthoredTaskOutcome",
    "EvidenceGraphGenerationResult",
    "GeneratorPath",
    "SlotRewriteTaskSpec",
    "draft_goal_prompt_deterministic",
    "generate_evidence_graph_cases",
    "generate_slot_rewrite_case",
    "generate_slot_rewrite_case_async",
    "hard_validate_and_attach_facets",
    "resolve_solver_evidence",
]
