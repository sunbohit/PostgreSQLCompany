"""Independent deterministic named RNG streams (TC-14 / Chapter 05 / Appendix A Exp. 4).

Design invariants:
1. NEVER uses or mutates Python's process-global ``random`` singleton.
2. Every stream seed is derived deterministically via length-prefixed canonical SHA-256 of
   ``(root_seed, company_id, namespace, occurrence_id)``, preventing tuple-boundary collisions
   (e.g. ``("a:b", "c")`` vs ``("a", "b:c")``) and guaranteeing complete cross-namespace
   isolation: sampling 100 times in ``metrics_sampling`` leaves ``external_arrivals``
   byte-for-byte identical.
3. Supports both stateless occurrence-indexed streams (``registry.stream(ns, occ_id)``) and
   per-namespace stateful sequences (``registry.namespace_stream(ns)``).
"""

from __future__ import annotations

import hashlib
from collections.abc import MutableSequence, Sequence
from random import Random
from typing import TypeVar
from uuid import UUID

_T = TypeVar("_T")


def _require_non_empty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be a non-empty string")
    return cleaned


def derive_stream_seed_bytes(
    *,
    root_seed: str | int,
    company_id: UUID,
    namespace: str,
    occurrence_id: str,
) -> bytes:
    """Derive a collision-free 32-byte SHA-256 seed for one named simulation random stream."""
    ns = _require_non_empty(namespace, "namespace")
    occ = _require_non_empty(occurrence_id, "occurrence_id")
    parts = (str(root_seed), str(company_id).lower(), ns, occ)
    hasher = hashlib.sha256()
    for part in parts:
        encoded = part.encode("utf-8")
        hasher.update(len(encoded).to_bytes(4, "big"))
        hasher.update(encoded)
    return hasher.digest()


def derive_stream_seed_hex(
    *,
    root_seed: str | int,
    company_id: UUID,
    namespace: str,
    occurrence_id: str,
) -> str:
    """Hexadecimal SHA-256 seed digest for audit logging & replay verification."""
    return derive_stream_seed_bytes(
        root_seed=root_seed,
        company_id=company_id,
        namespace=namespace,
        occurrence_id=occurrence_id,
    ).hex()


class NamedRNGStream:
    """Isolated deterministic PRNG for ``(root_seed, company_id, namespace, occurrence_id)``."""

    def __init__(
        self,
        *,
        root_seed: str | int,
        company_id: UUID,
        namespace: str,
        occurrence_id: str,
    ) -> None:
        self._root_seed = str(root_seed)
        self._company_id = company_id
        self._namespace = _require_non_empty(namespace, "namespace")
        self._occurrence_id = _require_non_empty(occurrence_id, "occurrence_id")
        self._seed_bytes = derive_stream_seed_bytes(
            root_seed=self._root_seed,
            company_id=self._company_id,
            namespace=self._namespace,
            occurrence_id=self._occurrence_id,
        )
        # Private Random instance seeded from immutable SHA-256 bytes (zero global random usage!)
        self._rng = Random(self._seed_bytes)  # noqa: S311

    @property
    def namespace(self) -> str:
        return self._namespace

    @property
    def occurrence_id(self) -> str:
        return self._occurrence_id

    @property
    def seed_hex(self) -> str:
        return self._seed_bytes.hex()

    def fork_occurrence(self, sub_occurrence_id: str) -> NamedRNGStream:
        """Derive an independent child stream under the same namespace."""
        sub = _require_non_empty(sub_occurrence_id, "sub_occurrence_id")
        return NamedRNGStream(
            root_seed=self._root_seed,
            company_id=self._company_id,
            namespace=self._namespace,
            occurrence_id=f"{self._occurrence_id}/{sub}",
        )

    def random(self) -> float:
        return self._rng.random()

    def uniform(self, a: float, b: float) -> float:
        return self._rng.uniform(a, b)

    def randint(self, a: int, b: int) -> int:
        return self._rng.randint(a, b)

    def randrange(self, start: int, stop: int | None = None, step: int = 1) -> int:
        if stop is None:
            return self._rng.randrange(start)
        return self._rng.randrange(start, stop, step)

    def choice(self, seq: Sequence[_T]) -> _T:
        return self._rng.choice(seq)

    def choices(
        self,
        population: Sequence[_T],
        weights: Sequence[float] | None = None,
        *,
        k: int = 1,
    ) -> list[_T]:
        return self._rng.choices(population, weights=weights, k=k)

    def sample(self, population: Sequence[_T], k: int) -> list[_T]:
        return self._rng.sample(population, k)

    def shuffle(self, x: MutableSequence[_T]) -> None:
        self._rng.shuffle(x)

    def gauss(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        return self._rng.gauss(mu, sigma)

    def expovariate(self, lambd: float) -> float:
        return self._rng.expovariate(lambd)

    def randbytes(self, n: int) -> bytes:
        return self._rng.randbytes(n)


class NamedRNGRegistry:
    """Per-company factory & isolated cache of named deterministic random streams."""

    def __init__(self, *, root_seed: str | int, company_id: UUID) -> None:
        self._root_seed = str(root_seed)
        self._company_id = company_id
        self._namespace_streams: dict[str, NamedRNGStream] = {}

    @property
    def root_seed(self) -> str:
        return self._root_seed

    @property
    def company_id(self) -> UUID:
        return self._company_id

    def stream(self, namespace: str, occurrence_id: str) -> NamedRNGStream:
        """Create a fresh deterministic stream for an exact ``(namespace, occurrence_id)``."""
        return NamedRNGStream(
            root_seed=self._root_seed,
            company_id=self._company_id,
            namespace=namespace,
            occurrence_id=occurrence_id,
        )

    def namespace_stream(self, namespace: str) -> NamedRNGStream:
        """Return isolated stateful stream for ``namespace`` (zero cross-namespace bleed)."""
        ns = _require_non_empty(namespace, "namespace")
        existing = self._namespace_streams.get(ns)
        if existing is None:
            existing = NamedRNGStream(
                root_seed=self._root_seed,
                company_id=self._company_id,
                namespace=ns,
                occurrence_id="__stream__",
            )
            self._namespace_streams[ns] = existing
        return existing


__all__ = [
    "NamedRNGRegistry",
    "NamedRNGStream",
    "derive_stream_seed_bytes",
    "derive_stream_seed_hex",
]
