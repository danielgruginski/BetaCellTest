"""Effect-size uncertainty with common random numbers (SPEC 6.5).

``ln m ~ Normal(ln median, (ln gsd)^2)`` for a ``scale`` effect; for near-neutral medians (``|ln median| < 0.1``,
common variants) the draw is on the deviation: ``m = 1 + (median - 1) exp(ln(gsd) z)``. A ``shift`` is drawn as
``d = median exp(ln(gsd) z)``; ``set`` effects are not sampled.

One standard-normal score ``z`` and one uniform score ``u`` per (allele, ensemble member): ``z`` is shared by all
effects of the allele and by its het and hom forms and is reused for every genotype of that member (common random
numbers, so epistasis is computed on paired draws). The sign flip is one draw per allele and member as well: an
effect is flipped (``m -> 1/m``, ``d -> -d``) iff ``u < sign_flip_prob``.

Scores come from a scrambled Sobol sequence seeded from the run seed through the named stream ``"effects"``. By
default every allele's column is then re-paired with the members by an independent permutation (a Latin hypercube
whose strata are the Sobol points): the raw design has about 600 dimensions for 64 members and its two-dimensional
projections are far from independent - measured on the packaged catalog, 3% of the allele pairs have score
correlations above 0.5 (largest 0.91), against 0.005% (largest 0.5) for independent draws - which would let the
effect sizes of two alleles move together across the ensemble and bias every per-pair summary (SPEC 11.1
assumption 11: effect-size uncertainty is independent). ``decorrelate=False`` returns the raw Sobol rows.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from ..rng import generator, sobol_seed
from .catalog import Catalog
from .schema import NEAR_NEUTRAL_LN

__all__ = ["SCALE_FLOOR", "EffectDraws", "sample_effect_draws", "sampled_values"]

#: Numerical guard (ASSUMED): a sampled scale multiplier stays positive. Only the far tail of a near-neutral draw
#: (deviation below -1) can reach it; the composed parameter is then clipped to its hard bound and flagged.
SCALE_FLOOR = 1e-6
_STREAM = "effects"
_PAIRING_SUBSTREAM = 1          # sub-stream of "effects" that pairs the Sobol columns with the members
_U_EPS = 1e-12


@dataclass(frozen=True, eq=False)
class EffectDraws:
    """Scores of the effect-size draws: one row per ensemble member, one column per allele (SPEC 6.5, 7.9).

    ``z`` standard-normal scores, ``u`` uniform scores of the sign flip, both ``(n_members, n_alleles)`` in the
    order of ``allele_ids``; ``flip_prob`` ``(n_alleles,)`` is the largest ``sign_flip_prob`` of each allele.
    """

    allele_ids: tuple[str, ...]
    z: np.ndarray
    u: np.ndarray
    flip_prob: np.ndarray
    seed: int
    profile: str

    def __post_init__(self) -> None:
        shape = (self.z.shape[0], len(self.allele_ids))
        if self.z.shape != shape or self.u.shape != shape or self.flip_prob.shape != shape[1:]:
            raise ValueError("EffectDraws: z and u must be (n_members, n_alleles) and flip_prob (n_alleles,)")
        object.__setattr__(self, "_index", {a: i for i, a in enumerate(self.allele_ids)})

    @property
    def n_members(self) -> int:
        return int(self.z.shape[0])

    @property
    def n_alleles(self) -> int:
        return len(self.allele_ids)

    @property
    def flipped(self) -> np.ndarray:
        """Bool ``(n_members, n_alleles)``: the sign flip fires for the allele's most uncertain effect."""
        return self.u < self.flip_prob

    def index(self, allele_id: str) -> int:
        """Column of ``allele_id``."""
        try:
            return self._index[allele_id]            # type: ignore[attr-defined]
        except KeyError:
            raise KeyError(f"no effect draw for allele {allele_id!r}") from None

    def columns(self, allele_ids) -> np.ndarray:
        """Column indices of several alleles (int array)."""
        return np.array([self.index(a) for a in allele_ids], dtype=np.int64)

    def to_frame(self):
        """Long table ``member_id, allele_id, z, flipped`` - the schema of ``draws.parquet`` (SPEC 7.9)."""
        import pandas as pd

        members = np.repeat(np.arange(self.n_members), self.n_alleles)
        return pd.DataFrame({
            "member_id": members,
            "allele_id": np.tile(np.asarray(self.allele_ids, dtype=object), self.n_members),
            "z": self.z.reshape(-1),
            "flipped": self.flipped.reshape(-1),
        })

    @classmethod
    def median(cls, catalog: Catalog, n_members: int = 1) -> "EffectDraws":
        """Degenerate draws that reproduce the median effects in every member (``z = 0``, no flip)."""
        ids = tuple(sorted(catalog.alleles))
        shape = (int(n_members), len(ids))
        flip = np.array([catalog.alleles[a].max_flip_prob for a in ids], dtype=np.float64)
        return cls(ids, np.zeros(shape), np.ones(shape), flip, seed=0, profile=catalog.profile)


def sample_effect_draws(catalog: Catalog, n_members: int, seed: int, profile: str, *,
                        decorrelate: bool = True) -> EffectDraws:
    """Draw the effect-size scores of every catalog allele for ``n_members`` ensemble members (SPEC 6.5, 8.4).

    ``profile`` must be the profile the catalog was loaded for: per-species medians and the species-transfer factor
    on ln(gsd) (loader rule 4) are resolved at load time. Deterministic in ``(seed, sorted allele ids, n_members)``.

    ``decorrelate`` (default): each column of the scrambled Sobol design is permuted over the members independently,
    which keeps every allele's scores stratified and removes the strong pairwise correlations of the raw design
    (module docstring). With ``decorrelate=False`` the rows are the raw Sobol points; member ``i`` then has the same
    scores whatever ``n_members`` is (the sequence is extensible), at the price of correlated allele pairs.
    """
    if profile != catalog.profile:
        raise ValueError(f"the catalog was loaded for profile {catalog.profile!r}, not {profile!r}; load it with "
                         "the registry of the run's profile")
    if n_members < 1:
        raise ValueError("n_members must be >= 1")
    ids = tuple(sorted(catalog.alleles))
    n_alleles = len(ids)
    flip = np.array([catalog.alleles[a].max_flip_prob for a in ids], dtype=np.float64)
    if n_alleles == 0:
        empty = np.zeros((n_members, 0))
        return EffectDraws(ids, empty, empty.copy(), flip, int(seed), profile)
    engine = qmc.Sobol(d=2 * n_alleles, scramble=True, seed=sobol_seed(int(seed), _STREAM))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)     # n_members need not be a power of two
        points = engine.random(int(n_members))
    if decorrelate:
        points = generator(int(seed), _STREAM, _PAIRING_SUBSTREAM).permuted(points, axis=0)
    z = ndtri(np.clip(points[:, :n_alleles], _U_EPS, 1.0 - _U_EPS))
    u = np.ascontiguousarray(points[:, n_alleles:])
    for arr in (z, u, flip):
        arr.setflags(write=False)
    return EffectDraws(ids, z, u, flip, int(seed), profile)


def sampled_values(kind: np.ndarray, median: np.ndarray, ln_gsd: np.ndarray, flip_prob: np.ndarray,
                   z: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Sampled effect values, elementwise (SPEC 6.5).

    ``kind``: 0 scale, 1 shift, 2 set (codes of :class:`betacell.genes.catalog.EffectTable`). Truncation keeps a
    loss ``<= 1`` and a gain ``>= 1``; then the sign flip (``u < flip_prob``) turns ``m`` into ``1/m`` and ``d``
    into ``-d``. With ``z = 0`` and ``u >= flip_prob`` the result is the median exactly.
    """
    kind = np.asarray(kind)
    median = np.asarray(median, dtype=np.float64)
    growth = np.exp(np.asarray(ln_gsd, dtype=np.float64) * np.asarray(z, dtype=np.float64))
    flipped = np.asarray(u) < np.asarray(flip_prob)
    is_scale = kind == 0
    safe = np.where(is_scale & (median > 0.0), median, 1.0)
    near = np.abs(np.log(safe)) < NEAR_NEUTRAL_LN
    m = np.where(near, 1.0 + (safe - 1.0) * growth, safe * growth)
    m = np.where(safe < 1.0, np.minimum(m, 1.0), np.where(safe > 1.0, np.maximum(m, 1.0), 1.0))
    m = np.maximum(m, SCALE_FLOOR)
    m = np.where(flipped, 1.0 / m, m)
    d = median * growth
    d = np.where(flipped, -d, d)
    return np.where(is_scale, m, np.where(kind == 1, d, median))
