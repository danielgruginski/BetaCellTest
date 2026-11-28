"""Named random streams (SPEC 7.5 "Randomness").

One ``numpy.random.SeedSequence(seed)`` per run; child streams are derived from the run seed and a NAME
(``"background"``, ``"effects"``, ``"permutation"``, ``"sample"``), plus optional integer indices such as a member
or stage number - never from a worker index, chunk order or wall clock. Results therefore do not depend on worker
count or chunk order (test N08).
"""
from __future__ import annotations

import hashlib

import numpy as np

__all__ = ["STREAMS", "seed_sequence", "generator", "sobol_seed"]

#: Stream names used by the screen (SPEC 7.5).
STREAMS: tuple[str, ...] = ("background", "effects", "permutation", "sample")


def _name_words(name: str) -> list[int]:
    """Four 32-bit words of the SHA-256 of ``name`` (stable across processes and Python versions)."""
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return [int.from_bytes(digest[i:i + 4], "little") for i in range(0, 16, 4)]


def seed_sequence(seed: int, name: str, *index: int) -> np.random.SeedSequence:
    """SeedSequence of the stream ``name`` of run ``seed``; ``index`` selects a sub-stream (member, stage ...).

    Deterministic in ``(seed, name, index)`` only. Different names or indices give statistically independent
    streams.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("stream name must be a non-empty string")
    if int(seed) < 0 or any(int(i) < 0 for i in index):
        raise ValueError("seed and indices must be non-negative integers")
    return np.random.SeedSequence(entropy=[int(seed), *_name_words(name)], spawn_key=tuple(int(i) for i in index))


def generator(seed: int, name: str, *index: int) -> np.random.Generator:
    """``numpy.random.Generator`` (PCG64) of the named stream."""
    return np.random.default_rng(seed_sequence(seed, name, *index))


def sobol_seed(seed: int, name: str, *index: int) -> int:
    """Integer seed of the named stream for ``scipy.stats.qmc.Sobol(..., seed=...)`` (scrambled designs)."""
    return int(seed_sequence(seed, name, *index).generate_state(1, dtype=np.uint64)[0] >> np.uint64(1))
