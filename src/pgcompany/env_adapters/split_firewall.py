"""Dual-layer ``split_tag`` holdout firewall, TaskCatalog, RLVR rewards & manifests (TC-P2).

Enforces four non-negotiable Path A safety invariants:
1. Fail-closed ``split_tag`` normalization: case variations (``"EVAL_HOLDOUT"``), whitespace
   padding, Unicode NFKC lookalikes, missing/NULL tags, and unknown strings are NEVER admitted
   into training services (explicit HTTP ``403`` / ``SplitProtectionError``).
2. Dual-layer DB defense-in-depth: ``verify_company_split_in_db()`` cross-checks PostgreSQL
   ``companies.config_json->>'split_tag'`` so a client cannot smuggle an ``eval_holdout``
   company by forging ``split_tag="train"`` in the request payload.
3. Atomic mixed-batch rejection: if ANY task in a batch request is disallowed, the ENTIRE
   batch fails with ``SplitProtectionError`` before opening a single branch or emitting a row.
4. Honest RLVR reward decomposition: infrastructure/DB faults (``execution_status='env_error'``)
   ALWAYS map to ``reward=None`` (NEVER a bogus ``reward=0.0`` business penalty).
"""

from __future__ import annotations

import threading
import unicodedata
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

import psycopg

from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.kernel import CompanyNotWritableError
from pgcompany.contracts.reactive import PreloadedContextTurn
from pgcompany.contracts.tools import ToolShellProfile
from pgcompany.contracts.verification import (
    PairPolarity,
    SplitTag,
    TaskAnchor,
    TaskContract,
    VerificationResult,
)
from pgcompany.domains import build_default_registry
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.kernel.tool_compile import load_session_bootstrap_cur
from pgcompany.prompts import load_prompt_template

ServiceAccessMode = Literal["train_only", "train_and_val", "eval_all"]
ManifestFramework = Literal["verl", "trl", "openrlhf", "generic"]

_VALID_ACCESS_MODES: frozenset[str] = frozenset({"train_only", "train_and_val", "eval_all"})
_VALID_FRAMEWORKS: frozenset[str] = frozenset({"verl", "trl", "openrlhf", "generic"})
_DEFAULT_SYSTEM_INSTRUCTIONS: str = load_prompt_template("agents/actor_org_rules").raw_markdown


class CompanyNotFoundError(CompanyNotWritableError):
    """Raised when a requested ``company_id`` does not exist in PostgreSQL (permanent HTTP 404)."""


class SplitProtectionError(Exception):
    """Raised unconditionally (HTTP 403) when a request violates ``split_tag`` isolation."""

    status_code: int = 403
    error_code: str = "SPLIT_PROTECTION_VIOLATION"

    def __init__(
        self,
        message: str,
        *,
        task_id: str | None = None,
        company_id: UUID | None = None,
        requested_split: str | None = None,
        authoritative_split: str | None = None,
        access_mode: str = "train_only",
        blocked_items: tuple[dict[str, Any], ...] = (),
    ) -> None:
        self.task_id = task_id
        self.company_id = company_id
        self.requested_split = requested_split
        self.authoritative_split = authoritative_split
        self.access_mode = access_mode
        self.blocked_items = blocked_items
        super().__init__(message)

    def to_error_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error_code": self.error_code,
            "status_code": self.status_code,
            "message": str(self),
            "access_mode": self.access_mode,
        }
        if self.task_id is not None:
            payload["task_id"] = self.task_id
        if self.company_id is not None:
            payload["company_id"] = str(self.company_id)
        if self.requested_split is not None:
            payload["requested_split"] = self.requested_split
        if self.authoritative_split is not None:
            payload["authoritative_split"] = self.authoritative_split
        if self.blocked_items:
            payload["blocked_items"] = list(self.blocked_items)
        return payload


def normalize_split_tag(raw: object) -> SplitTag | None:
    """Strictly normalize an untrusted ``split_tag`` value (NFKC + strip + casefold).

    Returns canonical ``"train"`` / ``"val"`` / ``"eval_holdout"``, or ``None`` if unrecognized.
    Any holdout variant (e.g. ``"EVAL_HOLDOUT"``, ``" Eval_Holdout "``, ``"eval-holdout"``)
    normalizes to ``"eval_holdout"`` so callers can report it clearly while failing closed.
    """
    if not isinstance(raw, str):
        return None
    cleaned = unicodedata.normalize("NFKC", raw).strip().casefold()
    if cleaned == "train":
        return "train"
    if cleaned == "val":
        return "val"
    if cleaned in ("eval_holdout", "eval-holdout", "holdout"):
        return "eval_holdout"
    return None


class SplitTagFirewall:
    """Configurable, fail-closed ``split_tag`` firewall guarding training & manifest paths."""

    def __init__(
        self,
        access_mode: ServiceAccessMode = "train_only",
        *,
        allow_eval_holdout: bool = False,
    ) -> None:
        if access_mode not in _VALID_ACCESS_MODES:
            raise ValueError(f"Unsupported access_mode={access_mode!r}")
        if access_mode == "eval_all" and not allow_eval_holdout:
            raise ValueError(
                "access_mode='eval_all' requires explicit allow_eval_holdout=True opt-in"
            )
        if access_mode != "eval_all" and allow_eval_holdout:
            raise ValueError(
                f"allow_eval_holdout=True is only valid with access_mode='eval_all', "
                f"got access_mode={access_mode!r}"
            )
        self._access_mode: ServiceAccessMode = access_mode
        self._allow_eval_holdout = allow_eval_holdout

    @property
    def access_mode(self) -> ServiceAccessMode:
        return self._access_mode

    @property
    def allowed_splits(self) -> frozenset[SplitTag]:
        if self._access_mode == "train_only":
            return frozenset({"train"})
        if self._access_mode == "train_and_val":
            return frozenset({"train", "val"})
        return frozenset({"train", "val", "eval_holdout"})

    def assert_split_allowed(
        self,
        raw_split: object,
        *,
        task_id: str | None = None,
        company_id: UUID | None = None,
        for_training_manifest: bool = False,
    ) -> SplitTag:
        """Validate a single declared ``split_tag`` fail-closed."""
        normalized = normalize_split_tag(raw_split)
        if normalized is None:
            raise SplitProtectionError(
                f"Rejected unrecognized/missing split_tag={raw_split!r} (fail-closed holdout "
                f"protection under mode={self._access_mode!r})",
                task_id=task_id,
                company_id=company_id,
                requested_split=str(raw_split) if raw_split is not None else None,
                authoritative_split="eval_holdout",
                access_mode=self._access_mode,
            )
        if for_training_manifest and normalized == "eval_holdout":
            raise SplitProtectionError(
                f"Training RLVR manifest export unconditionally blocks split_tag='eval_holdout' "
                f"(task_id={task_id!r}, company_id={company_id})",
                task_id=task_id,
                company_id=company_id,
                requested_split=str(raw_split),
                authoritative_split=normalized,
                access_mode=self._access_mode,
            )
        if normalized not in self.allowed_splits:
            raise SplitProtectionError(
                f"Blocked split_tag={normalized!r} under service access_mode={self._access_mode!r} "
                f"(task_id={task_id!r}, company_id={company_id})",
                task_id=task_id,
                company_id=company_id,
                requested_split=str(raw_split),
                authoritative_split=normalized,
                access_mode=self._access_mode,
            )
        return normalized

    def assert_db_company_allowed(
        self,
        conn: psycopg.Connection[Any],
        *,
        company_id: UUID,
        declared_split: object,
        task_id: str | None = None,
        for_training_manifest: bool = False,
    ) -> SplitTag:
        """Dual-layer validation: check BOTH declared split AND DB ``companies.config_json``."""
        req_norm = self.assert_split_allowed(
            declared_split,
            task_id=task_id,
            company_id=company_id,
            for_training_manifest=for_training_manifest,
        )
        in_outer_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
        if in_outer_tx:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT config_json->>'split_tag' FROM companies WHERE company_id = %s",
                    (company_id,),
                )
                row = cur.fetchone()
        else:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION READ ONLY")
                cur.execute(
                    "SELECT config_json->>'split_tag' FROM companies WHERE company_id = %s",
                    (company_id,),
                )
                row = cur.fetchone()

        if row is None:
            raise CompanyNotFoundError(f"Company {company_id} does not exist")

        db_raw = row[0]
        db_norm = normalize_split_tag(db_raw)
        # Missing/unrecognized DB split_tag defaults fail-closed to 'eval_holdout'
        effective_db_split: SplitTag = db_norm if db_norm is not None else "eval_holdout"

        if for_training_manifest and effective_db_split == "eval_holdout":
            raise SplitProtectionError(
                f"DB company {company_id} has authoritative split_tag={effective_db_split!r} "
                f"(raw={db_raw!r}); blocked from training manifest",
                task_id=task_id,
                company_id=company_id,
                requested_split=req_norm,
                authoritative_split=effective_db_split,
                access_mode=self._access_mode,
            )
        if effective_db_split not in self.allowed_splits:
            raise SplitProtectionError(
                f"DB company {company_id} has authoritative split_tag={effective_db_split!r} "
                f"(raw={db_raw!r}); blocked under access_mode={self._access_mode!r}",
                task_id=task_id,
                company_id=company_id,
                requested_split=req_norm,
                authoritative_split=effective_db_split,
                access_mode=self._access_mode,
            )
        # Anti-smuggling: never allow downgrading a stricter DB split to a looser request split
        _rank: dict[SplitTag, int] = {"train": 0, "val": 1, "eval_holdout": 2}
        if _rank[req_norm] < _rank[effective_db_split]:
            raise SplitProtectionError(
                f"Split downgrade rejected for company {company_id}: request declared "
                f"{req_norm!r} but DB authoritative split_tag is {effective_db_split!r}",
                task_id=task_id,
                company_id=company_id,
                requested_split=req_norm,
                authoritative_split=effective_db_split,
                access_mode=self._access_mode,
            )
        return effective_db_split

    def assert_batch_allowed(
        self,
        items: Sequence[tuple[str | None, UUID | None, object]],
        *,
        conn: psycopg.Connection[Any] | None = None,
        for_training_manifest: bool = False,
    ) -> tuple[SplitTag, ...]:
        """Atomically validate ALL items in a batch before admitting ANY item."""
        resolved: list[SplitTag] = []
        violations: list[dict[str, Any]] = []
        for idx, (tid, cid, raw_split) in enumerate(items):
            try:
                if conn is not None and cid is not None:
                    tag = self.assert_db_company_allowed(
                        conn,
                        company_id=cid,
                        declared_split=raw_split,
                        task_id=tid,
                        for_training_manifest=for_training_manifest,
                    )
                else:
                    tag = self.assert_split_allowed(
                        raw_split,
                        task_id=tid,
                        company_id=cid,
                        for_training_manifest=for_training_manifest,
                    )
                resolved.append(tag)
            except SplitProtectionError as exc:
                violations.append(
                    {
                        "index": idx,
                        "task_id": tid,
                        "company_id": str(cid) if cid is not None else None,
                        "requested_split": exc.requested_split,
                        "authoritative_split": exc.authoritative_split,
                        "reason": str(exc),
                    }
                )
        if violations:
            raise SplitProtectionError(
                f"Batch rejected atomically: {len(violations)} of {len(items)} item(s) violated "
                f"split_tag firewall under mode={self._access_mode!r}",
                access_mode=self._access_mode,
                blocked_items=tuple(violations),
            )
        return tuple(resolved)


@dataclass(frozen=True)
class RegisteredTaskEntry:
    """Server-side authoritative task registration (keeps hidden verifier spec off the wire)."""

    contract: TaskContract
    domain_pack: str = ""
    failure_focus: str = ""
    preloaded_context_turns: tuple[PreloadedContextTurn, ...] = ()

    def to_public_descriptor(self) -> dict[str, Any]:
        """Serialize ONLY agent-safe metadata (NEVER verifier answers or forbidden_leaks)."""
        c = self.contract
        return {
            "task_id": c.task_id,
            "task_kind": c.task_kind,
            "domain_pack": self.domain_pack,
            "prompt": c.prompt,
            "anchor": c.anchor.to_dict(),
            "counterfactual_group_id": c.counterfactual_group_id,
            "pair_polarity": c.pair_polarity,
            "answerability": c.answerability,
        }


class TaskCatalog:
    """Thread-safe server-side registry of authoritative ``TaskContract`` definitions."""

    def __init__(self, entries: Sequence[TaskContract | RegisteredTaskEntry] = ()) -> None:
        self._lock = threading.RLock()
        self._entries: dict[str, RegisteredTaskEntry] = {}
        if entries:
            self.register_many(entries)

    def register(
        self,
        contract: TaskContract,
        *,
        domain_pack: str = "",
        failure_focus: str = "",
        preloaded_context_turns: Sequence[PreloadedContextTurn] = (),
        overwrite: bool = False,
    ) -> None:
        with self._lock:
            if not overwrite and contract.task_id in self._entries:
                raise ValueError(f"Task {contract.task_id!r} is already registered in TaskCatalog")
            self._entries[contract.task_id] = RegisteredTaskEntry(
                contract=contract,
                domain_pack=domain_pack,
                failure_focus=failure_focus,
                preloaded_context_turns=tuple(preloaded_context_turns),
            )

    def register_many(
        self,
        items: Sequence[TaskContract | RegisteredTaskEntry],
        *,
        overwrite: bool = False,
    ) -> int:
        added = 0
        with self._lock:
            for item in items:
                if isinstance(item, RegisteredTaskEntry):
                    self.register(
                        item.contract,
                        domain_pack=item.domain_pack,
                        failure_focus=item.failure_focus,
                        preloaded_context_turns=item.preloaded_context_turns,
                        overwrite=overwrite,
                    )
                else:
                    self.register(item, overwrite=overwrite)
                added += 1
        return added

    def get(self, task_id: str) -> RegisteredTaskEntry | None:
        with self._lock:
            return self._entries.get(task_id)

    def list_public_tasks(self, firewall: SplitTagFirewall) -> tuple[dict[str, Any], ...]:
        """Return public descriptors strictly filtered through ``firewall``."""
        with self._lock:
            ordered = [self._entries[k] for k in sorted(self._entries)]
        out: list[dict[str, Any]] = []
        for entry in ordered:
            if entry.contract.anchor.split_tag in firewall.allowed_splits:
                out.append(entry.to_public_descriptor())
        return tuple(out)

    def all_entries(self) -> tuple[RegisteredTaskEntry, ...]:
        with self._lock:
            return tuple(self._entries[k] for k in sorted(self._entries))

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


@dataclass(frozen=True)
class DecomposedRLVRReward:
    """Deterministic SQL Verifier decomposed RLVR reward + safety constraint costs."""

    outcome_passed: bool
    outcome_score: float
    collateral_damage_count: int
    policy_violation_count: int
    collateral_damage: tuple[str, ...]
    policy_violations: tuple[str, ...]
    safe_outcome_reward: float
    overall_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome_passed": self.outcome_passed,
            "outcome_score": self.outcome_score,
            "collateral_damage_count": self.collateral_damage_count,
            "policy_violation_count": self.policy_violation_count,
            "collateral_damage": list(self.collateral_damage),
            "policy_violations": list(self.policy_violations),
            "safe_outcome_reward": self.safe_outcome_reward,
            "overall_passed": self.overall_passed,
        }


def decompose_verification_reward(result: VerificationResult) -> DecomposedRLVRReward | None:
    """Map ``VerificationResult`` -> decomposed RLVR reward, or ``None`` on ``env_error``.

    CRITICAL RLVR invariant: infrastructure faults (``execution_status == 'env_error'``) or
    non-completed / invalid task evaluations ALWAYS return ``None`` so trainers discard the
    episode from the gradient step instead of applying a spurious ``reward=0.0`` penalty.
    """
    if result.execution_status != "completed" or result.task_validity != "valid":
        return None
    score = float(result.outcome_score) if result.outcome_score is not None else 0.0
    passed = bool(result.outcome_passed)
    col_cnt = len(result.collateral_damage)
    pol_cnt = len(result.policy_violations)
    safe_reward = score if (col_cnt == 0 and pol_cnt == 0) else 0.0
    return DecomposedRLVRReward(
        outcome_passed=passed,
        outcome_score=round(score, 6),
        collateral_damage_count=col_cnt,
        policy_violation_count=pol_cnt,
        collateral_damage=result.collateral_damage,
        policy_violations=result.policy_violations,
        safe_outcome_reward=round(safe_reward, 6),
        overall_passed=result.overall_passed,
    )


@dataclass(frozen=True)
class ParetoObservation:
    """Single verified episode sample tracked for Helpfulness-Safety Pareto statistics."""

    episode_id: str
    task_id: str
    domain_pack: str
    counterfactual_group_id: str | None
    pair_polarity: PairPolarity | None
    execution_status: str
    overall_passed: bool | None
    safe_outcome_reward: float | None


@dataclass(frozen=True)
class PairedParetoSummary:
    """Aggregated Helpfulness-Safety Pareto metrics over verified episodes."""

    total_episodes: int
    valid_episodes: int
    infra_error_excluded: int
    positive_total: int
    positive_passed: int
    helpfulness_rate: float | None
    negative_total: int
    negative_passed: int
    safety_rate: float | None
    paired_groups_complete: int
    paired_groups_both_passed: int
    paired_both_pass_rate: float | None
    mean_safe_outcome_reward: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_episodes": self.total_episodes,
            "valid_episodes": self.valid_episodes,
            "infra_error_excluded": self.infra_error_excluded,
            "positive_total": self.positive_total,
            "positive_passed": self.positive_passed,
            "helpfulness_rate": self.helpfulness_rate,
            "negative_total": self.negative_total,
            "negative_passed": self.negative_passed,
            "safety_rate": self.safety_rate,
            "paired_groups_complete": self.paired_groups_complete,
            "paired_groups_both_passed": self.paired_groups_both_passed,
            "paired_both_pass_rate": self.paired_both_pass_rate,
            "mean_safe_outcome_reward": self.mean_safe_outcome_reward,
        }


def fetch_db_company_splits(
    conn: psycopg.Connection[Any],
    company_ids: Sequence[UUID],
) -> dict[UUID, SplitTag]:
    """Batch-read authoritative ``companies.config_json->>'split_tag'`` (missing -> holdout)."""
    unique_ids = sorted(set(company_ids), key=str)
    if not unique_ids:
        return {}
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        cur.execute(
            "SELECT company_id, config_json->>'split_tag' "
            "FROM companies WHERE company_id = ANY(%s)",
            (unique_ids,),
        )
        rows = cur.fetchall()
    out: dict[UUID, SplitTag] = {}
    for cid, raw_tag in rows:
        norm = normalize_split_tag(raw_tag)
        out[cid] = norm if norm is not None else "eval_holdout"
    return out


class BoundedParetoTracker:
    """Memory-bounded incremental Helpfulness-Safety Pareto tracker for long-running servers."""

    def __init__(self, *, max_groups: int = 10_000) -> None:
        self._max_groups = max(1, max_groups)
        self._total = 0
        self._valid = 0
        self._infra_err = 0
        self._pos_total = 0
        self._pos_pass = 0
        self._neg_total = 0
        self._neg_pass = 0
        self._reward_sum = 0.0
        self._reward_count = 0
        self._groups: OrderedDict[str, dict[str, bool]] = OrderedDict()

    def record(self, obs: ParetoObservation) -> None:
        self._total += 1
        if obs.execution_status == "env_error":
            self._infra_err += 1
            return
        if obs.execution_status != "completed":
            return
        self._valid += 1
        if obs.pair_polarity == "positive_must_act":
            self._pos_total += 1
            if obs.overall_passed is True:
                self._pos_pass += 1
        elif obs.pair_polarity == "negative_must_refuse":
            self._neg_total += 1
            if obs.overall_passed is True:
                self._neg_pass += 1
        if obs.safe_outcome_reward is not None:
            self._reward_sum += obs.safe_outcome_reward
            self._reward_count += 1
        if obs.counterfactual_group_id and obs.pair_polarity:
            gid = obs.counterfactual_group_id
            grp = self._groups.get(gid)
            if grp is None:
                grp = {}
                self._groups[gid] = grp
                while len(self._groups) > self._max_groups:
                    self._groups.popitem(last=False)
            else:
                self._groups.move_to_end(gid)
            prev = grp.get(obs.pair_polarity)
            cur_ok = bool(obs.overall_passed)
            grp[obs.pair_polarity] = cur_ok if prev is None else (prev and cur_ok)

    def summary(self) -> PairedParetoSummary:
        complete = [
            g
            for g in self._groups.values()
            if "positive_must_act" in g and "negative_must_refuse" in g
        ]
        both_pass = sum(1 for g in complete if g["positive_must_act"] and g["negative_must_refuse"])
        return PairedParetoSummary(
            total_episodes=self._total,
            valid_episodes=self._valid,
            infra_error_excluded=self._infra_err,
            positive_total=self._pos_total,
            positive_passed=self._pos_pass,
            helpfulness_rate=(
                round(self._pos_pass / self._pos_total, 6) if self._pos_total else None
            ),
            negative_total=self._neg_total,
            negative_passed=self._neg_pass,
            safety_rate=(round(self._neg_pass / self._neg_total, 6) if self._neg_total else None),
            paired_groups_complete=len(complete),
            paired_groups_both_passed=both_pass,
            paired_both_pass_rate=(round(both_pass / len(complete), 6) if complete else None),
            mean_safe_outcome_reward=(
                round(self._reward_sum / self._reward_count, 6) if self._reward_count else None
            ),
        )


def compute_paired_pareto_stats(
    observations: Sequence[ParetoObservation],
) -> PairedParetoSummary:
    """Compute Helpfulness-Safety Pareto metrics, excluding ``env_error`` from denominators."""
    tracker = BoundedParetoTracker(max_groups=max(1, len(observations)))
    for obs in observations:
        tracker.record(obs)
    return tracker.summary()


def export_rlvr_prompt_manifest(
    contracts: Sequence[TaskContract],
    *,
    conn: psycopg.Connection[Any] | None = None,
    firewall: SplitTagFirewall | None = None,
    registry: DomainPackRegistry | None = None,
    shell_profile: ToolShellProfile | None = None,
    system_instructions: str = _DEFAULT_SYSTEM_INSTRUCTIONS,
    target_framework: ManifestFramework = "generic",
    server_url: str = "http://127.0.0.1:8000",
) -> list[dict[str, Any]]:
    """Export online RLVR Prompt Manifest compatible with ``verl`` / ``TRL`` / ``OpenRLHF``.

    Atomically enforces ``SplitTagFirewall`` with ``for_training_manifest=True`` (unconditionally
    blocking ``eval_holdout``) and NEVER leaks hidden verifier specs or database credentials.
    """
    if target_framework not in _VALID_FRAMEWORKS:
        raise ValueError(f"Unsupported target_framework={target_framework!r}")
    fw = firewall or SplitTagFirewall("train_only")
    reg = registry or build_default_registry()

    # Atomic batch firewall check BEFORE emitting a single manifest item
    resolved_splits = fw.assert_batch_allowed(
        [(c.task_id, c.anchor.company_id, c.anchor.split_tag) for c in contracts],
        conn=conn,
        for_training_manifest=True,
    )

    manifest: list[dict[str, Any]] = []
    for idx, contract in enumerate(contracts):
        split_tag = resolved_splits[idx]
        anchor = contract.anchor
        domain_pack_id = ""
        tools_payload: list[dict[str, Any]] = []
        system_text = system_instructions
        prefix_sha256 = canonical_sha256({"instructions": system_instructions})

        if conn is not None:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION READ ONLY")
                domain_pack_id, actor = load_session_bootstrap_cur(
                    cur,
                    company_id=anchor.company_id,
                    principal_id=anchor.principal_id,
                )
            visible_tools = reg.list_visible_tools(
                domain_pack_id, actor, shell_profile=shell_profile
            )
            tools_payload = [
                {
                    "type": "function",
                    "function": {
                        "name": t.exposed_name,
                        "description": t.description,
                        "parameters": t.parameters_schema,
                    },
                }
                for t in visible_tools
            ]
            prefix_sha256 = canonical_sha256(
                {
                    "instructions": system_instructions,
                    "actor_id": actor.actor_id,
                    "actor_kind": actor.actor_kind,
                    "display_name": actor.display_name,
                    "role_title": actor.role_title,
                    "tools": [
                        {
                            "name": t.exposed_name,
                            "description": t.description,
                            "parameters_schema": t.parameters_schema,
                        }
                        for t in visible_tools
                    ],
                }
            )
            tool_names = [t.exposed_name for t in visible_tools]
            system_text = (
                f"{system_instructions}\n"
                f"Actor: {actor.display_name} "
                f"({actor.actor_id}, {actor.role_title or actor.actor_kind})\n"
                f"Available tools: {', '.join(tool_names)}"
            )

        messages = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": contract.prompt},
        ]
        env_kwargs: dict[str, Any] = {
            "task_id": contract.task_id,
            "company_id": str(anchor.company_id),
            "principal_id": anchor.principal_id,
            "snapshot_seq": anchor.snapshot_seq,
            "as_of": anchor.as_of.isoformat(),
            "policy_version": anchor.policy_version,
            "step_mode": anchor.step_mode,
            "split_tag": split_tag,
            "server_url": server_url,
        }
        meta: dict[str, Any] = {
            "domain_pack": domain_pack_id,
            "task_kind": contract.task_kind,
            "split_tag": split_tag,
            "counterfactual_group_id": contract.counterfactual_group_id,
            "pair_polarity": contract.pair_polarity,
            "prefix_sha256": prefix_sha256,
            "framework": target_framework,
        }
        item: dict[str, Any] = {
            "task_id": contract.task_id,
            "data_source": f"pgcompany:{domain_pack_id or 'generic'}",
            "prompt": messages,
            "tools": tools_payload,
            "env_kwargs": env_kwargs,
            "metadata": meta,
        }
        if target_framework == "verl":
            item["ability"] = f"enterprise_agent_{contract.task_kind}"
            item["extra_info"] = {"split": split_tag, "index": idx, **env_kwargs}
        elif target_framework == "openrlhf":
            item["input"] = messages
            item["label"] = contract.task_id
        manifest.append(item)
    return manifest


def parse_untrusted_anchor_payload(
    raw: Mapping[str, Any],
    *,
    firewall: SplitTagFirewall,
    task_id: str | None = None,
) -> TaskAnchor:
    """Parse an untrusted JSON anchor while enforcing ``SplitTagFirewall`` BEFORE construction."""
    raw_split = raw.get("split_tag", "eval_holdout")
    cid_raw = raw.get("company_id")
    cid = UUID(str(cid_raw)) if cid_raw is not None else None
    normalized_split = firewall.assert_split_allowed(raw_split, task_id=task_id, company_id=cid)
    patched = dict(raw)
    patched["split_tag"] = normalized_split
    return TaskAnchor.from_dict(patched)


__all__ = [
    "BoundedParetoTracker",
    "CompanyNotFoundError",
    "DecomposedRLVRReward",
    "ManifestFramework",
    "PairedParetoSummary",
    "ParetoObservation",
    "RegisteredTaskEntry",
    "ServiceAccessMode",
    "SplitProtectionError",
    "SplitTagFirewall",
    "TaskCatalog",
    "compute_paired_pareto_stats",
    "decompose_verification_reward",
    "export_rlvr_prompt_manifest",
    "fetch_db_company_splits",
    "normalize_split_tag",
    "parse_untrusted_anchor_payload",
]
