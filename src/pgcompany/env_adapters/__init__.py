"""Path A (``pgcompany[env]``) lightweight synthesis, counterfactuals & RLVR adapters (TC-P0+).

Strictly adheres to ``R6-PACKAGE-DECOUPLING``: imports ONLY ``pgcompany[core]`` modules and
``pgcompany.env_adapters`` (zero Path B simulation/Director/LLM/web dependencies).
"""

from pgcompany.env_adapters.counterfactual_factory import (
    CalibratedTaskCase,
    FailureFocus,
    TaskSourceKind,
    TaskSynthesisBatch,
    build_counterfactual_tasks_for_batch,
    build_counterfactual_tasks_for_company,
    extract_rl_tasks_from_company,
    screen_task_with_mutation_calibration,
)
from pgcompany.env_adapters.model_diagnostics import (
    FIVE_FAILURE_CATEGORIES,
    CrossDomainDiagnosticReport,
    DiagnosticAgentRunner,
    DiagnosticCategory,
    DomainDiagnosticSummary,
    FaultInjectingStubRunner,
    GoldenStubRunner,
    TaskDiagnosticOutcome,
    classify_task_failure,
    evaluate_tasks_async,
    evaluate_tasks_sync,
    summarize_diagnostic_outcomes,
)
from pgcompany.env_adapters.procedural_synth import (
    DEFAULT_TCP0_BOUNDS,
    ProceduralSynthesisConfig,
    StructuralClosureReport,
    SynthesizedCompany,
    SynthesizedScenarioAnchors,
    synthesize_light_companies,
    synthesize_one_light_company,
    verify_company_structural_closure,
)
from pgcompany.store.overlay_adapter import (
    OVERLAY_SLOT_COUNT,
    OVERLAY_TABLES,
    OverlaySlotStats,
    OverlayStoreAdapter,
)

__all__ = [
    "DEFAULT_TCP0_BOUNDS",
    "FIVE_FAILURE_CATEGORIES",
    "OVERLAY_SLOT_COUNT",
    "OVERLAY_TABLES",
    "CalibratedTaskCase",
    "CrossDomainDiagnosticReport",
    "DiagnosticAgentRunner",
    "DiagnosticCategory",
    "DomainDiagnosticSummary",
    "FailureFocus",
    "FaultInjectingStubRunner",
    "GoldenStubRunner",
    "OverlaySlotStats",
    "OverlayStoreAdapter",
    "ProceduralSynthesisConfig",
    "StructuralClosureReport",
    "SynthesizedCompany",
    "SynthesizedScenarioAnchors",
    "TaskDiagnosticOutcome",
    "TaskSourceKind",
    "TaskSynthesisBatch",
    "build_counterfactual_tasks_for_batch",
    "build_counterfactual_tasks_for_company",
    "classify_task_failure",
    "evaluate_tasks_async",
    "evaluate_tasks_sync",
    "extract_rl_tasks_from_company",
    "screen_task_with_mutation_calibration",
    "summarize_diagnostic_outcomes",
    "synthesize_light_companies",
    "synthesize_one_light_company",
    "verify_company_structural_closure",
]
