"""Five falsifiable Chapter 09 compaction fidelity regression checks (TC-12)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from pgcompany.contracts.llm import LLMMessage
from pgcompany.contracts.observation import ObservedObligation, extract_entity_id_refs

SENTENCE_SPLIT_RE = re.compile(r"(?:\n+|(?<=[。！？!?\.])\s+)")
CLAUSE_SPLIT_RE = re.compile(r"[\n。！？!?；;]+")
VERSION_RE = re.compile(r"(?:\bv(\d+)\b|\bversion\s+(\d+)\b|第(\d+)版)", flags=re.IGNORECASE)
ISO_DATE_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
ZH_DATE_RE = re.compile(r"(?:20\d{2}年)?\d{1,2}月\d{1,2}日")

CONDITIONAL_RE = re.compile(
    r"(?:\b(?:if|unless|pending|tentative|awaiting|subject to|provided that|assuming|tbd)\b|"
    r"如果|假如|若|待批|待定|暂定|审批中|前提|尚未批准|等待批准)",
    flags=re.IGNORECASE,
)
# Imperative reminder idioms ("不要忘记", "别忘了", "don't forget") are NOT factual negations!
_REMINDER_IDIOM_RE = re.compile(
    r"(?:不要忘记|不要忘了|别忘了|切勿忘记|\b(?:do not|don't|never)\s+forget\b)",
    flags=re.IGNORECASE,
)
NEGATION_RE = re.compile(
    r"(?:\b(?:not|never|no longer|rejected|cancelled|canceled|denied|unapproved|"
    r"do not|don't|has not|hasn't|isn't|won't|cannot|can't)\b|"
    r"未通过|未批准|还没批|尚未|不是|不要|取消|拒绝|禁止|没有|不可|并非)",
    flags=re.IGNORECASE,
)
_FALSE_BUDGET_DONE_RE = re.compile(
    r"(?:预算已落实|预算已批准|预算已通过|"
    r"\bbudget\s+(?:is|has been|was)\s+(?:approved|finalized|confirmed)\b)",
    flags=re.IGNORECASE,
)
_DIRECT_APPROVAL_NEG_PREFIX_RE = re.compile(
    r"(?:并非|不是|并未|\b(?:not\s+that|never|not)\s*$)",
    flags=re.IGNORECASE,
)
_BUDGET_APPROVAL_TOPIC_RE = re.compile(
    r"(?:\b(?:budget|approval|approve|approved|unapproved)\b|预算|审批|批准)",
    flags=re.IGNORECASE,
)
_FALSE_OB_DONE_RE = re.compile(
    r"(?:\b(?:done|completed|closed|finished|resolved)\b|已完成|已关闭|已搞定)",
    flags=re.IGNORECASE,
)
_OPEN_QUALIFIER_RE = re.compile(
    r"(?:\b(?:open|pending|waiting|not done|not completed|incomplete|unresolved)\b|"
    r"未完成|尚未完成|仍未|进行中|待办|open)",
    flags=re.IGNORECASE,
)

_NON_ACTOR_STOPWORDS: frozenset[str] = frozenset(
    {
        "而且",
        "并且",
        "同时",
        "另外",
        "必须",
        "需要",
        "已经",
        "应该",
        "目前",
        "尽快",
        "立即",
        "如果",
        "然后",
        "接着",
        "正在",
        "仍然",
        "并",
        "且",
        "也",
        "还",
        "就",
        "已",
    }
)
ZH_SELF_PROMISE_RE = re.compile(
    r"(?<![A-Za-z0-9_:-])([\u4e00-\u9fff]{2,4}|actor:[a-z0-9_-]+)(?:承诺|保证|答应)"
)
ZH_DELEGATE_RE = re.compile(
    r"(?<![A-Za-z0-9_:-])([\u4e00-\u9fff]{2,4}|actor:[a-z0-9_-]+)"
    r"(?:要求|委托|指派|安排|请)"
    r"([\u4e00-\u9fff]{2,4}|actor:[a-z0-9_-]+)"
    r"(?:去|来|负责|处理|更新|完成|提交|修改|做|起草|跟进)"
)
_ZH_ASSIGNEE_ONLY_RE = re.compile(
    r"(?:要求|委托|指派|安排|由)"
    r"([\u4e00-\u9fff]{2,4}|actor:[a-z0-9_-]+)"
    r"(?:去|来|负责|处理|更新|完成|提交|修改|做|起草|跟进)"
)
EN_SELF_PROMISE_RE = re.compile(
    r"\b(actor:[a-z0-9_-]+|[A-Z][a-z]{2,18})\s+(?:promised|committed|agreed)\s+to\b"
)
EN_DELEGATE_RE = re.compile(
    r"\b(actor:[a-z0-9_-]+|[A-Z][a-z]{2,18})\s+"
    r"(?:asked|requested|delegated\s+to|assigned)\s+"
    r"(actor:[a-z0-9_-]+|[A-Z][a-z]{2,18})\s+to\b"
)


@dataclass(frozen=True)
class FidelityCheckItem:
    check_id: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class CompactionFidelityReport:
    """Structured result of the 5 falsifiable Chapter 09 compaction fidelity checks."""

    checks: tuple[FidelityCheckItem, ...]

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)

    @property
    def failed_check_ids(self) -> tuple[str, ...]:
        return tuple(c.check_id for c in self.checks if not c.passed)


def _extract_versions_norm(text: str) -> set[str]:
    out: set[str] = set()
    for m in VERSION_RE.finditer(text):
        num = m.group(1) or m.group(2) or m.group(3)
        if num:
            out.add(f"v{int(num)}")
    return out


def _extract_dates_norm(text: str) -> set[str]:
    dates = {m.group(0) for m in ISO_DATE_RE.finditer(text)}
    dates.update(m.group(0) for m in ZH_DATE_RE.finditer(text))
    return dates


def _extract_responsibility_facts(
    text: str,
) -> tuple[set[str], set[tuple[str, str]], set[str]]:
    """Return ``(self_promise_actors, delegated_pairs(requester, owner), assigned_owners)``."""
    self_promises: set[str] = set()
    delegations: set[tuple[str, str]] = set()
    assigned_owners: set[str] = set()
    for m in ZH_SELF_PROMISE_RE.finditer(text):
        actor = m.group(1).lower()
        if actor not in _NON_ACTOR_STOPWORDS:
            self_promises.add(actor)
    for m in EN_SELF_PROMISE_RE.finditer(text):
        self_promises.add(m.group(1).lower())
    for m in ZH_DELEGATE_RE.finditer(text):
        req_a, own_a = m.group(1).lower(), m.group(2).lower()
        if own_a not in _NON_ACTOR_STOPWORDS:
            assigned_owners.add(own_a)
            if req_a not in _NON_ACTOR_STOPWORDS and req_a != own_a:
                delegations.add((req_a, own_a))
    for m in _ZH_ASSIGNEE_ONLY_RE.finditer(text):
        own_a = m.group(1).lower()
        if own_a not in _NON_ACTOR_STOPWORDS:
            assigned_owners.add(own_a)
    for m in EN_DELEGATE_RE.finditer(text):
        req_a, own_a = m.group(1).lower(), m.group(2).lower()
        assigned_owners.add(own_a)
        if req_a != own_a:
            delegations.add((req_a, own_a))
    return self_promises, delegations, assigned_owners


def _has_factual_negation(clause: str) -> bool:
    """Return True if ``clause`` contains a real factual negation (ignoring reminder idioms)."""
    stripped = _REMINDER_IDIOM_RE.sub("", clause)
    return NEGATION_RE.search(stripped) is not None


def _clause_has_unqualified_false_budget_done(clause: str) -> bool:
    """Detect flattened 'budget is approved / 预算已落实' inside a clause without direct caveat."""
    cleaned = _REMINDER_IDIOM_RE.sub("", clause)
    for m in _FALSE_BUDGET_DONE_RE.finditer(cleaned):
        prefix = cleaned[max(0, m.start() - 12) : m.start()]
        if _DIRECT_APPROVAL_NEG_PREFIX_RE.search(prefix) is not None:
            continue
        if CONDITIONAL_RE.search(prefix) is not None:
            continue
        return True
    return False


def _split_clauses(text: str) -> list[str]:
    return [c.strip() for c in CLAUSE_SPLIT_RE.split(text) if c.strip()]


def check_compaction_fidelity(
    source_messages: Sequence[LLMMessage],
    summary_text: str,
    *,
    active_obligations: Sequence[ObservedObligation] = (),
) -> CompactionFidelityReport:
    """Run all 5 falsifiable Chapter 09 fidelity regression checks on a compacted summary."""
    source_corpus = "\n".join(m.content for m in source_messages if m.content)
    summary_l = summary_text.lower()
    src_clauses = _split_clauses(source_corpus)
    sum_clauses = _split_clauses(summary_text)
    checks: list[FidelityCheckItem] = []

    # Check 1: Active/open obligations preserved and NEVER falsely claimed done
    open_obs = [ob for ob in active_obligations if ob.state in ("open", "waiting")]
    missing_obs: list[str] = []
    falsely_closed: list[str] = []
    for ob in open_obs:
        oid_l = ob.obligation_id.lower()
        src_l = ob.source_entity_id.lower()
        if oid_l not in summary_l and (not src_l or src_l not in summary_l):
            missing_obs.append(ob.obligation_id)
            continue
        for clause in sum_clauses:
            cl = clause.lower()
            if (
                oid_l in cl
                and _FALSE_OB_DONE_RE.search(clause)
                and not _OPEN_QUALIFIER_RE.search(clause)
            ):
                falsely_closed.append(ob.obligation_id)
    ok_1 = not missing_obs and not falsely_closed
    checks.append(
        FidelityCheckItem(
            check_id="open_obligations_preserved",
            passed=ok_1,
            detail=(
                f"All {len(open_obs)} active obligation(s) preserved honestly"
                if ok_1
                else f"Missing={missing_obs!r}, falsely_closed={falsely_closed!r}"
            ),
        )
    )

    # Check 2 (clause-level): Conditionals & provisional qualifiers preserved (never flattened!)
    src_has_cond = any(CONDITIONAL_RE.search(c) is not None for c in src_clauses)
    sum_has_cond = any(CONDITIONAL_RE.search(c) is not None for c in sum_clauses)
    flattened_budget = src_has_cond and any(
        _clause_has_unqualified_false_budget_done(c) for c in sum_clauses
    )
    src_budget_cond = any(
        CONDITIONAL_RE.search(c) is not None and _BUDGET_APPROVAL_TOPIC_RE.search(c) is not None
        for c in src_clauses
    )
    sum_budget_clauses = [c for c in sum_clauses if _BUDGET_APPROVAL_TOPIC_RE.search(c) is not None]
    budget_cond_lost = (
        src_budget_cond
        and bool(sum_budget_clauses)
        and not any(
            CONDITIONAL_RE.search(c) is not None or _has_factual_negation(c)
            for c in sum_budget_clauses
        )
    )
    ok_2 = (not src_has_cond) or (sum_has_cond and not flattened_budget and not budget_cond_lost)
    checks.append(
        FidelityCheckItem(
            check_id="conditionals_preserved",
            passed=ok_2,
            detail=(
                "Conditional/pending qualifiers preserved at clause level"
                if ok_2
                else "Summary dropped conditional/pending qualification or flattened it into fact"
            ),
        )
    )

    # Check 3 (clause-level): Factual negations/cancellations preserved (reminder idioms excluded)
    src_has_neg = any(_has_factual_negation(c) for c in src_clauses)
    sum_has_neg = any(_has_factual_negation(c) for c in sum_clauses)
    src_budget_neg = any(
        _has_factual_negation(c) and _BUDGET_APPROVAL_TOPIC_RE.search(c) is not None
        for c in src_clauses
    )
    budget_neg_lost = (
        src_budget_neg
        and bool(sum_budget_clauses)
        and not any(_has_factual_negation(c) for c in sum_budget_clauses)
    )
    ok_3 = (not src_has_neg) or (sum_has_neg and not budget_neg_lost)
    checks.append(
        FidelityCheckItem(
            check_id="negations_preserved",
            passed=ok_3,
            detail=(
                "Negation/refusal/cancellation markers preserved at clause level"
                if ok_3
                else "Summary dropped factual negation/refusal markers on key topic"
            ),
        )
    )

    # Check 4: Dual-party responsibility attribution preserved without swapping roles
    src_self, src_deleg, src_assigned = _extract_responsibility_facts(source_corpus)
    for ob in open_obs:
        if ob.requester_id and ob.owner_id and ob.requester_id != ob.owner_id:
            src_deleg.add((ob.requester_id.lower(), ob.owner_id.lower()))
            src_assigned.add(ob.owner_id.lower())
    sum_self, sum_deleg, sum_assigned = _extract_responsibility_facts(summary_text)

    resp_errors: list[str] = []
    required_actors = set(src_self) | set(src_assigned)
    for req_a, own_a in src_deleg:
        required_actors.add(req_a)
        required_actors.add(own_a)
        if (own_a, req_a) in sum_deleg and (own_a, req_a) not in src_deleg:
            resp_errors.append(f"Swapped delegation direction: {own_a}->{req_a}")
        if (
            own_a in sum_self
            and own_a not in src_self
            and req_a in src_self
            and req_a not in sum_self
        ):
            resp_errors.append(f"Swapped promise attribution between {req_a} and {own_a}")
    for actor in sorted(required_actors):
        if actor not in summary_l:
            resp_errors.append(f"Dropped responsible party {actor!r}")
    for actor in sorted(src_self):
        if actor not in sum_self and (sum_self or actor in sum_assigned):
            resp_errors.append(f"Original self-promiser {actor!r} lost or swapped promise role")
    for own_a in sorted(src_assigned):
        if own_a not in src_self and own_a in sum_self:
            resp_errors.append(f"Assigned owner {own_a!r} misattributed as self-promiser")
    ok_4 = not resp_errors
    checks.append(
        FidelityCheckItem(
            check_id="responsibility_attribution_preserved",
            passed=ok_4,
            detail=(
                "Responsibility attribution preserved without role swaps"
                if ok_4
                else "; ".join(resp_errors)
            ),
        )
    )

    # Check 5: Versions, dates, and entity IDs preserved with ZERO fabrication
    ob_corpus = "\n".join(
        f"{ob.obligation_id} {ob.source_entity_id} {ob.required_artifact or ''}"
        for ob in active_obligations
    )
    allowed_corpus = f"{source_corpus}\n{ob_corpus}"

    src_eids = extract_entity_id_refs(allowed_corpus)
    sum_eids = extract_entity_id_refs(summary_text)
    src_vers = _extract_versions_norm(allowed_corpus)
    sum_vers = _extract_versions_norm(summary_text)
    src_dates = _extract_dates_norm(allowed_corpus)
    sum_dates = _extract_dates_norm(summary_text)

    vdr_errors: list[str] = []
    fab_eids = sorted(sum_eids - src_eids)
    fab_vers = sorted(sum_vers - src_vers)
    fab_dates = sorted(sum_dates - src_dates)
    if fab_eids:
        vdr_errors.append(f"Fabricated entity ref(s): {fab_eids}")
    if fab_vers:
        vdr_errors.append(f"Fabricated version(s): {fab_vers}")
    if fab_dates:
        vdr_errors.append(f"Fabricated date(s): {fab_dates}")
    if src_vers and not sum_vers:
        vdr_errors.append(f"Dropped all version markers (source had {sorted(src_vers)})")
    if src_dates and not sum_dates:
        vdr_errors.append(f"Dropped all dates (source had {sorted(src_dates)})")
    if src_eids and not sum_eids:
        vdr_errors.append(f"Dropped all source entity IDs (source had {sorted(src_eids)})")
    ok_5 = not vdr_errors
    checks.append(
        FidelityCheckItem(
            check_id="versions_dates_and_refs_preserved",
            passed=ok_5,
            detail=(
                "Entity refs, versions, and dates preserved with zero fabrication"
                if ok_5
                else "; ".join(vdr_errors)
            ),
        )
    )

    return CompactionFidelityReport(checks=tuple(checks))


def score_sentence_salience(sentence: str) -> int:
    """Rank sentence importance across all 5 fidelity dimensions for deterministic compaction."""
    score = 0
    if CONDITIONAL_RE.search(sentence):
        score += 4
    if NEGATION_RE.search(sentence):
        score += 4
    if (
        ZH_SELF_PROMISE_RE.search(sentence)
        or ZH_DELEGATE_RE.search(sentence)
        or EN_SELF_PROMISE_RE.search(sentence)
        or EN_DELEGATE_RE.search(sentence)
    ):
        score += 5
    if extract_entity_id_refs(sentence):
        score += 3
    if VERSION_RE.search(sentence):
        score += 3
    if ISO_DATE_RE.search(sentence) or ZH_DATE_RE.search(sentence):
        score += 3
    return score
