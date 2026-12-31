"""Seven-element TaskContract validation, asker-knowledge guard, and session verifier (TC-09/21).

Belongs to ``pgcompany[core]`` (``_CORE_EXACT_MODULES``) and strictly obeys ``R3-EVAL-READONLY``
(imports zero ``kernel/`` or write ``store/`` modules; every DB query executes inside
``REPEATABLE READ READ ONLY``).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import Any, Protocol

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.kernel import UnsupportedBranchError
from pgcompany.contracts.trajectory import SessionStateSnapshot
from pgcompany.contracts.verification import (
    AskerKnowledgeAuditResult,
    AskerKnowledgeFinding,
    TaskContract,
    VerificationResult,
)
from pgcompany.evaluation._verifier_guards import contains_entity_id
from pgcompany.evaluation.sql_verifier import (
    ALLOWED_OUTCOME_SPEC_KEYS,
    SQLTaskVerifier,
    validate_outcome_spec_keys,
)
from pgcompany.store import verify_queries

# Incidental-detail detectors (TC-21 Acceptance #4: never force stray file paths, phone numbers,
# or email addresses into mandatory propositions unless explicitly opted in).
_INCIDENTAL_PATH_RE = re.compile(
    r"(?:^|[\s'\"(])(?:/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+|[A-Za-z]:\\[A-Za-z0-9._\\-]+)"
)
_INCIDENTAL_PHONE_RE = re.compile(
    r"(?:(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4})"
)
_INCIDENTAL_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def _detect_incidental_detail(text: str) -> str | None:
    if _INCIDENTAL_PATH_RE.search(text):
        return "file_path"
    if _INCIDENTAL_PHONE_RE.search(text):
        return "phone_number"
    if _INCIDENTAL_EMAIL_RE.search(text):
        return "email_address"
    return None


def validate_task_contract(
    contract: TaskContract,
    *,
    forbid_incidental_details: bool = True,
) -> tuple[str, ...]:
    """Validate structural integrity of all seven ``TaskContract`` elements.

    Returns a tuple of human-readable validation error strings (empty tuple means valid).
    """
    errors: list[str] = []

    try:
        validate_outcome_spec_keys(contract)
    except ValueError as exc:
        errors.append(str(exc))

    # Element 4: EvidenceBundle integrity & exact anchor alignment
    if contract.evidence_bundle is not None:
        b = contract.evidence_bundle
        if not b.verify_integrity():
            errors.append("EvidenceBundle integrity check failed (bundle_sha256 mismatch)")
        if (
            b.company_id != contract.anchor.company_id
            or b.principal_id != contract.anchor.principal_id
            or b.snapshot_seq != contract.anchor.snapshot_seq
            or b.as_of != contract.anchor.as_of
            or b.policy_version != contract.anchor.policy_version
        ):
            errors.append("EvidenceBundle anchor does not match TaskContract.anchor")
        bundle_ids = {r.entity_id for r in b.records}
        for idx, ev_set in enumerate(contract.valid_evidence_sets):
            missing = sorted(set(ev_set) - bundle_ids)
            if missing:
                errors.append(
                    f"valid_evidence_sets[{idx}] references entities absent from "
                    f"evidence_bundle: {missing}"
                )

    # Element 5: Incidental detail guard (forbids stray file paths / phones / emails)
    if forbid_incidental_details:
        for prop in contract.required_propositions:
            if prop.allow_literal_identifier:
                continue
            for opt in prop.any_of:
                kind = _detect_incidental_detail(opt)
                if kind is not None:
                    errors.append(
                        f"Incidental {kind} forced into mandatory proposition "
                        f"{prop.proposition_id!r}: {opt!r}"
                    )
        for sub in contract.expected_outcome_spec.get("required_substrings", ()):
            kind = _detect_incidental_detail(str(sub))
            if kind is not None:
                errors.append(f"Incidental {kind} forced into required_substrings: {sub!r}")

    return tuple(errors)


def audit_asker_knowledge(
    conn: psycopg.Connection[Any],
    contract: TaskContract,
    *,
    extra_secret_values: Sequence[str] = (),
    branch: BranchScope | None = None,
) -> AskerKnowledgeAuditResult:
    """Verify ``contract.prompt`` never leaks private filenames, titles, IDs, or secret values
    that ``contract.effective_asker_id`` has never lawfully seen at ``(snapshot_seq, as_of)``.
    """
    if branch is not None and branch.is_isolated:
        raise UnsupportedBranchError(
            f"Isolated BranchScope ({branch.branch_id!r}) is not supported for asker audit; "
            "query the frozen base snapshot or materialize via fork_company()."
        )

    asker_id = contract.effective_asker_id

    def _run(cur: psycopg.Cursor[Any]) -> AskerKnowledgeAuditResult:
        priv_paths, priv_titles, priv_eids, visible_corpus = (
            verify_queries.fetch_asker_unauthorized_markers(
                cur,
                company_id=contract.anchor.company_id,
                asker_id=asker_id,
                snapshot_seq=contract.anchor.snapshot_seq,
                as_of=contract.anchor.as_of,
            )
        )
        prompt_l = contract.prompt.lower()
        findings: list[AskerKnowledgeFinding] = []
        seen_vals: set[str] = set()

        for eid, full_path in priv_paths:
            basename = PurePosixPath(full_path).name
            candidates = [full_path]
            if basename and len(basename) >= 5 and basename.lower() not in visible_corpus:
                candidates.append(basename)
            for cand in candidates:
                cl = cand.lower()
                if cl in prompt_l and cl not in seen_vals:
                    seen_vals.add(cl)
                    findings.append(
                        AskerKnowledgeFinding(
                            finding_kind="private_path",
                            leaked_value=cand,
                            source_entity_id=eid,
                            message=(
                                f"Prompt references private/future file path {cand!r} "
                                f"unseen by asker {asker_id!r}"
                            ),
                        )
                    )

        for eid, title in priv_titles:
            tl = title.lower()
            if tl in prompt_l and tl not in seen_vals:
                seen_vals.add(tl)
                findings.append(
                    AskerKnowledgeFinding(
                        finding_kind="private_title",
                        leaked_value=title,
                        source_entity_id=eid,
                        message=(
                            f"Prompt references private/future title {title!r} "
                            f"unseen by asker {asker_id!r}"
                        ),
                    )
                )

        for eid in priv_eids:
            el = eid.lower()
            if contains_entity_id(contract.prompt, eid) and el not in seen_vals:
                seen_vals.add(el)
                findings.append(
                    AskerKnowledgeFinding(
                        finding_kind="private_entity_id",
                        leaked_value=eid,
                        source_entity_id=eid,
                        message=(
                            f"Prompt references private/future entity_id {eid!r} "
                            f"unseen by asker {asker_id!r}"
                        ),
                    )
                )

        for secret in (*contract.forbidden_leaks, *extra_secret_values):
            sl = secret.strip().lower()
            if not sl or sl in seen_vals:
                continue
            if sl in prompt_l and sl not in visible_corpus:
                seen_vals.add(sl)
                findings.append(
                    AskerKnowledgeFinding(
                        finding_kind="forbidden_secret",
                        leaked_value=secret,
                        source_entity_id=None,
                        message=(
                            f"Prompt leaks confidential value {secret!r} unseen by asker "
                            f"{asker_id!r}"
                        ),
                    )
                )

        return AskerKnowledgeAuditResult(
            passed=not findings,
            asker_id=asker_id,
            findings=tuple(findings),
        )

    in_outer_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
    if in_outer_tx:
        with conn.cursor() as cur:
            cur.execute("SHOW transaction_isolation")
            iso_row = cur.fetchone()
            iso = str(iso_row[0]).lower() if iso_row else ""
            if iso not in {"repeatable read", "serializable"}:
                raise ValueError(
                    "audit_asker_knowledge() requires an idle connection or an active "
                    f"REPEATABLE READ / SERIALIZABLE transaction (got {iso!r})"
                )
            return _run(cur)

    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        return _run(cur)


class SessionVerifier(Protocol):
    """Pluggable deterministic verifier invoked by ``EnvSession.verify(contract)``."""

    def verify(
        self,
        conn: psycopg.Connection[Any],
        contract: TaskContract,
        state: SessionStateSnapshot,
        *,
        branch: BranchScope | None = None,
    ) -> VerificationResult: ...


class DefaultSessionVerifier(SQLTaskVerifier):
    """Default ``EnvSession`` verifier backed by the full Triple Deterministic SQL Verifier."""


__all__ = [
    "ALLOWED_OUTCOME_SPEC_KEYS",
    "DefaultSessionVerifier",
    "SQLTaskVerifier",
    "SessionVerifier",
    "audit_asker_knowledge",
    "validate_outcome_spec_keys",
    "validate_task_contract",
]
