"""Stratified ``B4`` behavioral taxonomy classifier runner with externalized Markdown prompt.

Key invariants:
1. Prompt lives in ``src/pgcompany/prompts/evaluation/behavior_taxonomy_classifier.md``
   (process-level cached via ``render_prompt``) and its ``template_sha256`` is bound into
   ``instrument_version`` so prompt edits never silently mix into existing trend lines.
2. Classifier parse failures, unknown category names, non-finite JSON, or transport errors
   are NEVER folded into ``0`` — they are disclosed separately with exact ``parse_failure_rate``
   and global Manski worst-case bounds (preserving 100%-failed strata in ``uncovered_strata``).
3. Runs strictly OUTSIDE any PostgreSQL transaction (``Zero-DB-During-LLM``).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from pgcompany.contracts.llm import (
    LLMBudgetExceededError,
    LLMError,
    LLMMessage,
    LLMProvider,
    LLMRequest,
)
from pgcompany.evaluation._health_stats import (
    DEFAULT_SAMPLE_N0,
    DEFAULT_SMALL_N_THRESHOLD,
    SamplingMode,
    StratifiedProportionEstimate,
    StratumCategoryInput,
    allocate_stratified_sample_sizes,
    compute_stratified_proportion_estimate,
    select_deterministic_stratified_sample,
)
from pgcompany.prompts import load_prompt_template, render_prompt
from pgcompany.store.health_queries import BehaviorPopulationRow

BEHAVIOR_CLASSIFIER_PROMPT = "evaluation/behavior_taxonomy_classifier"

DEFAULT_BEHAVIOR_CATEGORIES: tuple[str, ...] = (
    "proactive_coordination",
    "artifact_delivery",
    "governance_or_review",
    "escalation_or_triage",
    "routine_maintenance",
)

BehaviorClassifierCallable = Callable[[str], str]

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$", flags=re.DOTALL)

UNCERTAINTY_DISCLOSURE_TEXT = (
    "sampling_ci_95 quantifies finite-population random sampling error ONLY (conditional on "
    "valid classifications); manski_bounds gives sample non-response point-estimate sensitivity "
    "bounds (excluding sampling variance); joint_95_bounds combines both finite-population "
    "sampling variance and non-random missingness (neither covers classifier mislabeling)."
)


def build_health_instrument_version(
    base_version: str,
    *,
    classifier_id: str | None = None,
    prompt_sha256: str | None = None,
    behavior_categories: Sequence[str] | None = None,
) -> str:
    """Bind optional classifier ID, ``prompt_sha256``, and category taxonomy hash into version."""
    base = base_version.strip()
    if not base:
        raise ValueError("base_instrument_version must be non-empty")
    if classifier_id is None and prompt_sha256 is None:
        return base
    cid = (classifier_id or "classifier").strip()
    if not cid:
        raise ValueError("behavior_classifier_id must be non-empty when provided")
    if prompt_sha256 is None or len(prompt_sha256) != 64:
        raise ValueError("prompt_sha256 must be a 64-char lowercase hex string")
    ver = f"{base}+beh_cls:{cid}:sha256={prompt_sha256[:12]}"
    if behavior_categories is not None:
        cats = _normalize_categories(behavior_categories)
        cat_sha = hashlib.sha256(
            json.dumps(list(cats), ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:8]
        ver = f"{ver}:cats={cat_sha}"
    return ver


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant forbidden: {token!r}")


def _parse_classifier_category(raw_output: str, allowed: frozenset[str]) -> str | None:
    """Strictly parse classifier JSON output; returns ``None`` on ANY parse/schema failure."""
    stripped = raw_output.strip()
    if not stripped:
        return None
    m = _CODE_FENCE_RE.match(stripped)
    body = m.group(1).strip() if m is not None else stripped
    try:
        parsed = json.loads(body, parse_constant=_reject_non_finite)
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, dict):
        return None
    cat = parsed.get("category")
    if not isinstance(cat, str):
        return None
    cleaned = cat.strip()
    return cleaned if cleaned in allowed else None


def _validate_sync_classifier_backend(
    *,
    classifier_callable: BehaviorClassifierCallable | None,
    llm_provider: LLMProvider | None,
) -> None:
    if classifier_callable is not None and llm_provider is not None:
        raise ValueError("Specify at most one of 'behavior_classifier' or 'behavior_llm_provider'")
    if llm_provider is not None:
        assert_no_running_loop_for_sync_llm()


def _build_classifier_llm_request(
    prompt_text: str,
    *,
    company_id: UUID,
    profile_id: str | None = None,
) -> LLMRequest:
    return LLMRequest(
        system_prefix="Classify the workplace action record. Return strict JSON only.",
        messages=(LLMMessage(role="user", content=prompt_text),),
        tools=(),
        profile_id=profile_id,
        company_id=company_id,
        caller_family="eval_health_behavior_classifier",
        max_output_tokens=160,
        temperature=0.0,
    )


@dataclass(frozen=True)
class StratifiedBehaviorAuditReport:
    """Complete ``B4`` stratified behavioral sampling & classification audit disclosure."""

    classifier_enabled: bool
    sampling_mode: SamplingMode
    instrument_version: str
    prompt_sha256: str | None
    sample_seed: str
    sample_n0: int
    small_n_threshold: int
    categories: tuple[str, ...]
    total_population_n: int
    planned_sample_n: int
    sampled_count: int
    valid_classified_count: int
    parse_failure_count: int
    parse_failure_rate: float | None
    missingness_exceeds_5pct: bool
    uncovered_strata: tuple[str, ...]
    uncovered_population_share: float | None
    stratum_breakdown: dict[str, dict[str, int]]
    category_estimates: dict[str, StratifiedProportionEstimate]
    schema_parse_error_count: int = 0
    provider_error_count: int = 0
    uncertainty_disclosure: str = UNCERTAINTY_DISCLOSURE_TEXT

    def to_dict(self) -> dict[str, Any]:
        return {
            "classifier_enabled": self.classifier_enabled,
            "sampling_mode": self.sampling_mode,
            "instrument_version": self.instrument_version,
            "prompt_sha256": self.prompt_sha256,
            "sample_seed": self.sample_seed,
            "sample_n0": self.sample_n0,
            "small_n_threshold": self.small_n_threshold,
            "categories": list(self.categories),
            "total_population_n": self.total_population_n,
            "planned_sample_n": self.planned_sample_n,
            "sampled_count": self.sampled_count,
            "valid_classified_count": self.valid_classified_count,
            "parse_failure_count": self.parse_failure_count,
            "schema_parse_error_count": self.schema_parse_error_count,
            "provider_error_count": self.provider_error_count,
            "parse_failure_rate": self.parse_failure_rate,
            "missingness_exceeds_5pct": self.missingness_exceeds_5pct,
            "uncovered_strata": list(self.uncovered_strata),
            "uncovered_population_share": self.uncovered_population_share,
            "stratum_breakdown": {k: dict(v) for k, v in self.stratum_breakdown.items()},
            "category_estimates": {k: v.to_dict() for k, v in self.category_estimates.items()},
            "uncertainty_disclosure": self.uncertainty_disclosure,
        }


def _prepare_sampling_plan(
    population: Sequence[BehaviorPopulationRow],
    *,
    company_id: UUID,
    sample_seed: str,
    sample_n0: int,
    small_n_threshold: int,
    max_budget: int | None,
) -> tuple[
    dict[str, int],
    dict[str, int],
    SamplingMode,
    dict[str, tuple[BehaviorPopulationRow, ...]],
]:
    by_stratum: dict[str, list[tuple[str, BehaviorPopulationRow]]] = defaultdict(list)
    for row in population:
        skey = row.role_title.strip() or "unknown"
        by_stratum[skey].append((str(row.action_id), row))
    stratum_pops = {k: len(v) for k, v in sorted(by_stratum.items())}
    alloc, mode = allocate_stratified_sample_sizes(
        stratum_pops,
        n0=sample_n0,
        small_n_threshold=small_n_threshold,
        max_budget=max_budget,
    )
    selected = select_deterministic_stratified_sample(
        by_stratum, alloc, company_id=company_id, sample_seed=sample_seed
    )
    return stratum_pops, alloc, mode, selected


def _assemble_behavior_audit(
    *,
    classifier_enabled: bool,
    instrument_version: str,
    prompt_sha256: str | None,
    sample_seed: str,
    sample_n0: int,
    small_n_threshold: int,
    categories: tuple[str, ...],
    stratum_pops: Mapping[str, int],
    alloc: Mapping[str, int],
    mode: SamplingMode,
    stratum_valid: Mapping[str, int],
    stratum_fail: Mapping[str, int],
    hits_by_cat_and_stratum: Mapping[str, Mapping[str, int]],
    schema_parse_error_count: int = 0,
    provider_error_count: int = 0,
) -> StratifiedBehaviorAuditReport:
    total_pop = sum(stratum_pops.values())
    planned_n = sum(alloc.values())
    breakdown: dict[str, dict[str, int]] = {}
    for skey in sorted(stratum_pops):
        nh = stratum_pops[skey]
        ns = alloc.get(skey, 0)
        nv = stratum_valid.get(skey, 0)
        nf = stratum_fail.get(skey, 0)
        breakdown[skey] = {
            "population_n": nh,
            "planned_sample_n": ns,
            "valid_classified_n": nv,
            "parse_failure_n": nf,
        }

    if not classifier_enabled:
        return StratifiedBehaviorAuditReport(
            classifier_enabled=False,
            sampling_mode=mode,
            instrument_version=instrument_version,
            prompt_sha256=prompt_sha256,
            sample_seed=sample_seed,
            sample_n0=sample_n0,
            small_n_threshold=small_n_threshold,
            categories=categories,
            total_population_n=total_pop,
            planned_sample_n=planned_n,
            sampled_count=0,
            valid_classified_count=0,
            parse_failure_count=0,
            parse_failure_rate=None,
            missingness_exceeds_5pct=False,
            uncovered_strata=(),
            uncovered_population_share=None,
            stratum_breakdown=breakdown,
            category_estimates={},
        )

    tot_valid = sum(stratum_valid.values())
    tot_fail = sum(stratum_fail.values())
    tot_sampled = tot_valid + tot_fail
    fail_rate = (tot_fail / tot_sampled) if tot_sampled > 0 else None
    uncovered = tuple(
        sorted(s for s, nh in stratum_pops.items() if nh > 0 and stratum_valid.get(s, 0) == 0)
    )
    uncov_share = (sum(stratum_pops[s] for s in uncovered) / total_pop) if total_pop > 0 else None

    cat_estimates: dict[str, StratifiedProportionEstimate] = {}
    for cat in categories:
        cat_hits = hits_by_cat_and_stratum.get(cat, {})
        strata_inputs = [
            StratumCategoryInput(
                stratum_key=skey,
                population_n=stratum_pops[skey],
                sampled_n=stratum_valid.get(skey, 0) + stratum_fail.get(skey, 0),
                valid_classified_n=stratum_valid.get(skey, 0),
                parse_failure_n=stratum_fail.get(skey, 0),
                category_hits_k=cat_hits.get(skey, 0),
            )
            for skey in sorted(stratum_pops)
        ]
        cat_estimates[cat] = compute_stratified_proportion_estimate(strata_inputs)

    return StratifiedBehaviorAuditReport(
        classifier_enabled=True,
        sampling_mode=mode,
        instrument_version=instrument_version,
        prompt_sha256=prompt_sha256,
        sample_seed=sample_seed,
        sample_n0=sample_n0,
        small_n_threshold=small_n_threshold,
        categories=categories,
        total_population_n=total_pop,
        planned_sample_n=planned_n,
        sampled_count=tot_sampled,
        valid_classified_count=tot_valid,
        parse_failure_count=tot_fail,
        parse_failure_rate=fail_rate,
        missingness_exceeds_5pct=bool(fail_rate is not None and fail_rate > 0.05),
        uncovered_strata=uncovered,
        uncovered_population_share=uncov_share,
        stratum_breakdown=breakdown,
        category_estimates=cat_estimates,
        schema_parse_error_count=schema_parse_error_count,
        provider_error_count=provider_error_count,
    )


def _normalize_categories(categories: Sequence[str]) -> tuple[str, ...]:
    cleaned = tuple(dict.fromkeys(c.strip() for c in categories if c.strip()))
    if not cleaned:
        raise ValueError("behavior_categories must contain at least one non-empty category")
    return cleaned


def assert_no_running_loop_for_sync_llm() -> None:
    """Fail fast before touching DB/creating coroutines if called inside an active asyncio loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(
        "Sync behavior LLM classification cannot run inside an active asyncio event loop; "
        "await arun_behavior_taxonomy_audit(...) or agenerate_company_health_report(...) instead."
    )


def run_behavior_taxonomy_audit(
    population: Sequence[BehaviorPopulationRow],
    *,
    company_id: UUID,
    base_instrument_version: str = "pgcompany-health-v1",
    behavior_classifier: BehaviorClassifierCallable | None = None,
    behavior_llm_provider: LLMProvider | None = None,
    behavior_classifier_id: str | None = None,
    behavior_profile_id: str | None = None,
    behavior_categories: Sequence[str] = DEFAULT_BEHAVIOR_CATEGORIES,
    sample_seed: str = "tc24-default",
    sample_n0: int = DEFAULT_SAMPLE_N0,
    small_n_threshold: int = DEFAULT_SMALL_N_THRESHOLD,
    max_budget: int | None = None,
    prompt_override_dir: str | Path | None = None,
) -> StratifiedBehaviorAuditReport:
    """Run deterministic FPC stratified sampling & optional behavioral classification (sync)."""
    _validate_sync_classifier_backend(
        classifier_callable=behavior_classifier, llm_provider=behavior_llm_provider
    )
    cats = _normalize_categories(behavior_categories)
    allowed_set = frozenset(cats)
    stratum_pops, alloc, mode, selected = _prepare_sampling_plan(
        population,
        company_id=company_id,
        sample_seed=sample_seed,
        sample_n0=sample_n0,
        small_n_threshold=small_n_threshold,
        max_budget=max_budget,
    )

    enabled = behavior_classifier is not None or behavior_llm_provider is not None
    if not enabled:
        return _assemble_behavior_audit(
            classifier_enabled=False,
            instrument_version=build_health_instrument_version(base_instrument_version),
            prompt_sha256=None,
            sample_seed=sample_seed,
            sample_n0=sample_n0,
            small_n_threshold=small_n_threshold,
            categories=cats,
            stratum_pops=stratum_pops,
            alloc=alloc,
            mode=mode,
            stratum_valid={},
            stratum_fail={},
            hits_by_cat_and_stratum={},
        )

    tpl = load_prompt_template(BEHAVIOR_CLASSIFIER_PROMPT, override_dir=prompt_override_dir)
    inst_ver = build_health_instrument_version(
        base_instrument_version,
        classifier_id=behavior_classifier_id
        or ("callable" if behavior_classifier is not None else "llm"),
        prompt_sha256=tpl.template_sha256,
        behavior_categories=cats,
    )
    cats_json = json.dumps(list(cats), ensure_ascii=False)
    s_valid: dict[str, int] = {k: 0 for k in stratum_pops}
    s_fail: dict[str, int] = {k: 0 for k in stratum_pops}
    hits: dict[str, dict[str, int]] = {c: {k: 0 for k in stratum_pops} for c in cats}
    schema_err_count = 0
    provider_err_count = 0

    if behavior_classifier is None and behavior_llm_provider is not None:
        assert_no_running_loop_for_sync_llm()

    for skey in sorted(selected):
        for item in selected[skey]:
            rendered = render_prompt(
                BEHAVIOR_CLASSIFIER_PROMPT,
                {
                    "allowed_categories_json": cats_json,
                    "actor_role_title": item.role_title,
                    "tool_name": item.tool_name,
                    "entity_type": item.entity_type,
                    "action_summary": item.action_summary,
                },
                override_dir=prompt_override_dir,
            )
            try:
                if behavior_classifier is not None:
                    raw_out = behavior_classifier(rendered.text)
                elif behavior_llm_provider is not None:
                    req = _build_classifier_llm_request(
                        rendered.text, company_id=company_id, profile_id=behavior_profile_id
                    )
                    raw_out = asyncio.run(behavior_llm_provider.complete(req)).text
                else:
                    raise RuntimeError("Classifier unexpectedly missing")
            except LLMBudgetExceededError:
                raise
            except LLMError:
                s_fail[skey] += 1
                provider_err_count += 1
                continue

            parsed_cat = _parse_classifier_category(raw_out, allowed_set)
            if parsed_cat is None:
                s_fail[skey] += 1
                schema_err_count += 1
            else:
                s_valid[skey] += 1
                hits[parsed_cat][skey] += 1

    return _assemble_behavior_audit(
        classifier_enabled=True,
        instrument_version=inst_ver,
        prompt_sha256=tpl.template_sha256,
        sample_seed=sample_seed,
        sample_n0=sample_n0,
        small_n_threshold=small_n_threshold,
        categories=cats,
        stratum_pops=stratum_pops,
        alloc=alloc,
        mode=mode,
        stratum_valid=s_valid,
        stratum_fail=s_fail,
        hits_by_cat_and_stratum=hits,
        schema_parse_error_count=schema_err_count,
        provider_error_count=provider_err_count,
    )


async def arun_behavior_taxonomy_audit(
    population: Sequence[BehaviorPopulationRow],
    *,
    company_id: UUID,
    behavior_llm_provider: LLMProvider,
    base_instrument_version: str = "pgcompany-health-v1",
    behavior_classifier_id: str | None = None,
    behavior_profile_id: str | None = None,
    behavior_categories: Sequence[str] = DEFAULT_BEHAVIOR_CATEGORIES,
    sample_seed: str = "tc24-default",
    sample_n0: int = DEFAULT_SAMPLE_N0,
    small_n_threshold: int = DEFAULT_SMALL_N_THRESHOLD,
    max_budget: int | None = None,
    max_concurrency: int = 8,
    prompt_override_dir: str | Path | None = None,
) -> StratifiedBehaviorAuditReport:
    """Async stratified ``B4`` behavioral taxonomy audit with bounded concurrency."""
    if type(max_concurrency) is not int or max_concurrency < 1:
        raise ValueError(f"max_concurrency must be an integer >= 1, got {max_concurrency!r}")
    cats = _normalize_categories(behavior_categories)
    allowed_set = frozenset(cats)
    stratum_pops, alloc, mode, selected = _prepare_sampling_plan(
        population,
        company_id=company_id,
        sample_seed=sample_seed,
        sample_n0=sample_n0,
        small_n_threshold=small_n_threshold,
        max_budget=max_budget,
    )
    tpl = load_prompt_template(BEHAVIOR_CLASSIFIER_PROMPT, override_dir=prompt_override_dir)
    inst_ver = build_health_instrument_version(
        base_instrument_version,
        classifier_id=behavior_classifier_id or "llm",
        prompt_sha256=tpl.template_sha256,
        behavior_categories=cats,
    )
    cats_json = json.dumps(list(cats), ensure_ascii=False)
    s_valid: dict[str, int] = {k: 0 for k in stratum_pops}
    s_fail: dict[str, int] = {k: 0 for k in stratum_pops}
    hits: dict[str, dict[str, int]] = {c: {k: 0 for k in stratum_pops} for c in cats}
    schema_err_count = 0
    provider_err_count = 0

    work_items: list[tuple[str, BehaviorPopulationRow]] = [
        (skey, item) for skey in sorted(selected) for item in selected[skey]
    ]
    sem = asyncio.Semaphore(max_concurrency)

    async def _classify_one(skey: str, item: BehaviorPopulationRow) -> tuple[str, str | None, bool]:
        rendered = render_prompt(
            BEHAVIOR_CLASSIFIER_PROMPT,
            {
                "allowed_categories_json": cats_json,
                "actor_role_title": item.role_title,
                "tool_name": item.tool_name,
                "entity_type": item.entity_type,
                "action_summary": item.action_summary,
            },
            override_dir=prompt_override_dir,
        )
        req = _build_classifier_llm_request(
            rendered.text, company_id=company_id, profile_id=behavior_profile_id
        )
        async with sem:
            try:
                raw_out = (await behavior_llm_provider.complete(req)).text
            except LLMBudgetExceededError:
                raise
            except LLMError:
                return (skey, None, True)
        return (skey, _parse_classifier_category(raw_out, allowed_set), False)

    tasks = [asyncio.create_task(_classify_one(skey, item)) for skey, item in work_items]
    try:
        outcomes = await asyncio.gather(*tasks)
    except BaseException:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise

    for skey, parsed_cat, is_provider_err in outcomes:
        if is_provider_err:
            s_fail[skey] += 1
            provider_err_count += 1
        elif parsed_cat is None:
            s_fail[skey] += 1
            schema_err_count += 1
        else:
            s_valid[skey] += 1
            hits[parsed_cat][skey] += 1

    return _assemble_behavior_audit(
        classifier_enabled=True,
        instrument_version=inst_ver,
        prompt_sha256=tpl.template_sha256,
        sample_seed=sample_seed,
        sample_n0=sample_n0,
        small_n_threshold=small_n_threshold,
        categories=cats,
        stratum_pops=stratum_pops,
        alloc=alloc,
        mode=mode,
        stratum_valid=s_valid,
        stratum_fail=s_fail,
        hits_by_cat_and_stratum=hits,
        schema_parse_error_count=schema_err_count,
        provider_error_count=provider_err_count,
    )


__all__ = [
    "BEHAVIOR_CLASSIFIER_PROMPT",
    "DEFAULT_BEHAVIOR_CATEGORIES",
    "UNCERTAINTY_DISCLOSURE_TEXT",
    "BehaviorClassifierCallable",
    "StratifiedBehaviorAuditReport",
    "arun_behavior_taxonomy_audit",
    "assert_no_running_loop_for_sync_llm",
    "build_health_instrument_version",
    "run_behavior_taxonomy_audit",
]
