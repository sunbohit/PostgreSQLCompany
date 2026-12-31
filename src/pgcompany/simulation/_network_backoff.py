"""Pure-stdlib network backoff jitter & sleep helpers for Decision Barrier retries (TC-27).

Kept separate from ``simulation/scheduler.py`` so the discrete-event virtual clock scheduler
contains zero ``random`` imports and zero ``sleep`` calls (preserving the ``TC-14`` AST guard
that forbids virtual-time sleeping inside the simulation kernel).

Uses an independent OS-backed ``random.SystemRandom`` instance strictly isolated from Python's
global ``random`` module and enterprise ``NamedRNGRegistry`` streams.
"""

from __future__ import annotations

import asyncio
import random

_NETWORK_JITTER_RNG = random.SystemRandom()


def network_jitter_uniform(lo: float, hi: float) -> float:
    """Draw non-deterministic network retry jitter isolated from enterprise RNG."""
    if hi <= lo:
        return lo
    return _NETWORK_JITTER_RNG.uniform(lo, hi)


async def network_backoff_sleep(seconds: float) -> None:
    """Async real-time backoff pause used exclusively between retryable network barrier halts."""
    if seconds > 0.0:
        await asyncio.sleep(seconds)
