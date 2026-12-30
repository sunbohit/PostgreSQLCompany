"""Zero-dependency, zero-hot-path-I/O prompt asset loader (M3 Discipline #8).

Design invariants:
1. Pure standard-library leaf package (``R10-PROMPTS-PURE``: zero internal ``pgcompany.*``
   imports and zero third-party dependencies — no Jinja2, no YAML, no HTTP).
2. Process-level ``functools.lru_cache`` over ``importlib.resources`` so hot-path prompt
   rendering performs ZERO disk I/O after first load.
3. Single-pass strict ``{{var}}`` whitelist replacement:
   - Missing variable or unexpected extra variable -> fail-closed ``PromptTemplateError``.
   - Variable values containing ``{{other}}`` are NEVER re-substituted (blocks template
     injection from untrusted record content).
   - Malformed/unclosed ``{{`` or ``}}`` markers in template files fail fast at load time.
4. Every loaded/rendered prompt carries deterministic ``template_sha256`` and ``prompt_sha256``
   for audit fingerprinting (``prefix_sha256`` / ``input_sha256`` / ``instrument_version``)
   and supports optional ``override_dir`` for zero-code-change A/B prompt comparisons.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.resources
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

_VALID_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*(?:/[a-z][a-z0-9_]*)*$")
_PLACEHOLDER_RE = re.compile(r"\{\{([a-z][a-z0-9_]{0,63})\}\}")


class PromptTemplateError(ValueError):
    """Raised when a prompt template is missing, malformed, or given mismatched variables."""


@dataclass(frozen=True)
class LoadedPromptTemplate:
    """Immutable cached Markdown prompt template with its canonical SHA-256 digest."""

    name: str
    raw_markdown: str
    variables: frozenset[str]
    template_sha256: str
    source: str


@dataclass(frozen=True)
class RenderedPrompt:
    """Immutable rendered prompt text bound to both template and rendered SHA-256 digests."""

    name: str
    text: str
    template_sha256: str
    prompt_sha256: str
    source: str


def _normalize_name(name: str) -> str:
    cleaned = name.strip().replace("\\", "/")
    if cleaned.endswith(".md"):
        cleaned = cleaned[:-3]
    if not _VALID_NAME_RE.fullmatch(cleaned):
        raise PromptTemplateError(
            f"Invalid prompt template name {name!r}: must use lowercase segments like "
            "'agents/actor_org_rules' with no path traversal"
        )
    return cleaned


def _validate_and_extract_variables(name: str, raw_markdown: str) -> frozenset[str]:
    stripped_valid = _PLACEHOLDER_RE.sub("", raw_markdown)
    if "{{" in stripped_valid or "}}" in stripped_valid:
        raise PromptTemplateError(
            f"Prompt template {name!r} contains malformed or invalid '{{{{...}}}}' placeholder "
            "(variables must match '{{{{lowercase_snake_case}}}}')"
        )
    return frozenset(m.group(1) for m in _PLACEHOLDER_RE.finditer(raw_markdown))


@functools.lru_cache(maxsize=128)
def _load_cached(normalized_name: str, resolved_override_dir: str | None) -> LoadedPromptTemplate:
    rel_parts = normalized_name.split("/")
    filename = f"{rel_parts[-1]}.md"

    raw_bytes: bytes | None = None
    source = "package"

    if resolved_override_dir is not None:
        override_root = Path(resolved_override_dir)
        candidate = (override_root.joinpath(*rel_parts[:-1], filename)).resolve()
        try:
            candidate.relative_to(override_root)
        except ValueError as exc:
            raise PromptTemplateError(
                f"Override prompt path escapes override_dir for {normalized_name!r}"
            ) from exc
        if candidate.is_file():
            raw_bytes = candidate.read_bytes()
            source = str(candidate)

    if raw_bytes is None:
        resource = importlib.resources.files("pgcompany.prompts")
        for seg in rel_parts[:-1]:
            resource = resource.joinpath(seg)
        resource = resource.joinpath(filename)
        try:
            raw_bytes = resource.read_bytes()
        except (FileNotFoundError, IsADirectoryError, ModuleNotFoundError) as exc:
            raise PromptTemplateError(
                f"Prompt template {normalized_name!r} not found in package assets"
            ) from exc

    # Normalize CRLF -> LF so template_sha256 is byte-identical across Windows & Linux!
    raw_text = raw_bytes.decode("utf-8").replace("\r\n", "\n").strip()
    if not raw_text:
        raise PromptTemplateError(f"Prompt template {normalized_name!r} is empty")
    variables = _validate_and_extract_variables(normalized_name, raw_text)
    template_sha256 = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    return LoadedPromptTemplate(
        name=normalized_name,
        raw_markdown=raw_text,
        variables=variables,
        template_sha256=template_sha256,
        source=source,
    )


def load_prompt_template(
    name: str,
    *,
    override_dir: str | Path | None = None,
) -> LoadedPromptTemplate:
    """Load and cache one externalized Markdown prompt asset (zero disk I/O after 1st call)."""
    norm = _normalize_name(name)
    resolved_override = str(Path(override_dir).resolve()) if override_dir is not None else None
    return _load_cached(norm, resolved_override)


def render_prompt(
    name: str,
    variables: Mapping[str, str] | None = None,
    *,
    override_dir: str | Path | None = None,
) -> RenderedPrompt:
    """Render a cached Markdown prompt using strict single-pass ``{{var}}`` whitelist checks."""
    tpl = load_prompt_template(name, override_dir=override_dir)
    provided = dict(variables) if variables is not None else {}

    provided_keys = frozenset(provided.keys())
    missing = sorted(tpl.variables - provided_keys)
    extra = sorted(provided_keys - tpl.variables)
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append(f"missing={missing}")
        if extra:
            details.append(f"unexpected={extra}")
        raise PromptTemplateError(
            f"Prompt template {tpl.name!r} variable mismatch ({', '.join(details)})"
        )

    for key, val in provided.items():
        if not isinstance(val, str):
            raise PromptTemplateError(
                f"Prompt variable {key!r} for {tpl.name!r} must be str, got {type(val).__name__}"
            )

    if tpl.variables:
        rendered = _PLACEHOLDER_RE.sub(lambda m: provided[m.group(1)], tpl.raw_markdown)
    else:
        rendered = tpl.raw_markdown
    prompt_sha256 = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
    return RenderedPrompt(
        name=tpl.name,
        text=rendered,
        template_sha256=tpl.template_sha256,
        prompt_sha256=prompt_sha256,
        source=tpl.source,
    )


def clear_prompt_cache() -> None:
    """Clear the process-level prompt template cache (for tests or controlled hot-reload)."""
    _load_cached.cache_clear()


__all__ = [
    "LoadedPromptTemplate",
    "PromptTemplateError",
    "RenderedPrompt",
    "clear_prompt_cache",
    "load_prompt_template",
    "render_prompt",
]
