"""Granule fusion closures of the Chen 2008 pool model as used by Tier R (SPEC 4.1, stage R9).

Tier F integrates the granule pools ``N6 -> N5 -> N1 .. N4 -> fused`` (SPEC 4.2). Tier R needs only their steady
state, which is available in closed form:

* :func:`kfus` - the three-Ca fusion sensor ``N1 .. N4`` at steady state for a given docked pool ``N5``: the fusion
  flux ``u1 N4`` per unit ``N5`` (1/s).
* :func:`release_fraction` - the two slow pools ``N6`` (resupplied at rate ``r3``) and ``N5`` at steady state: the
  fraction ``eta`` of the resupply flux that is released instead of being lost through ``r_m3``.

Units: Ca in uM, rate constants in 1/s (``fast.k1`` in 1/(uM s)). Elementwise numpy; parameters are read by
registry name from a :class:`~betacell.params.ParamSet` (columns ``(N, 1)``) and broadcast against the other
arguments.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["ParamColumns", "kfus", "release_fraction"]


class ParamColumns(Protocol):
    """What the fast-layer equations need from a parameter set: ``p["fast.x"]`` -> float64 column, and
    ``p.scalar("num.x")`` -> float for settings that are the same for every row.

    A :class:`~betacell.params.ParamSet` satisfies it (columns ``(N, 1)``); Tier R passes a view of one that hands
    out a column shared by all rows as ``(1, 1)`` (same values, cheaper arithmetic).
    """

    def __getitem__(self, name: str) -> np.ndarray: ...

    def scalar(self, name: str) -> float: ...


def kfus(c_md: ArrayLike, p: ParamColumns) -> np.ndarray:
    """Effective fusion rate constant of the docked pool at microdomain Ca ``c_md`` (uM), in 1/s (SPEC 4.1, R9).

    Steady state of the Ca-sensor chain of the Chen pool model (three identical Ca sites, hence the factors 3, 2, 1
    on binding and 1, 2, 3 on unbinding), written as the continued fraction of the pool ratios
    ``C4 = N4/N3``, ``C3 = N3/N2``, ``C2 = N2/N1``, ``C1 = N1/N5``::

        k    = k1 ca_sens
        C4   = k c_md / (3 k_m1 + u1)
        C3   = [2 k c_md/(2 k_m1 + k c_md)] / (1 - [3 k_m1/(2 k_m1 + k c_md)] C4)
        C2   = [3 k c_md/(2 k c_md + k_m1)] / (1 - [2 k_m1/(2 k c_md + k_m1)] C3)
        C1   = [r1/(3 k c_md + r_m1)]       / (1 - [k_m1/(3 k c_md + r_m1)] C2)
        kfus = u1 C4 C3 C2 C1

    so that the fusion flux is ``u1 N4 = kfus N5``. Check values at the defaults: ``kfus(0.24) = 0.0165``,
    ``kfus(1.15) = 0.441`` (SPEC 4.1). ``fast.ca_sens`` is the gene handle of the Ca sensor.
    """
    kc = p["fast.k1"] * p["fast.ca_sens"] * np.asarray(c_md, dtype=np.float64)
    k_m1 = p["fast.k_m1"]
    u1 = p["fast.u1"]
    r_m1 = p["fast.r_m1"]
    C4 = kc / (3.0 * k_m1 + u1)
    C3 = (2.0 * kc / (2.0 * k_m1 + kc)) / (1.0 - (3.0 * k_m1 / (2.0 * k_m1 + kc)) * C4)
    C2 = (3.0 * kc / (2.0 * kc + k_m1)) / (1.0 - (2.0 * k_m1 / (2.0 * kc + k_m1)) * C3)
    C1 = (p["fast.r1"] / (3.0 * kc + r_m1)) / (1.0 - (k_m1 / (3.0 * kc + r_m1)) * C2)
    return u1 * C4 * C3 * C2 * C1


def release_fraction(r2: ArrayLike, k_f: ArrayLike, p: ParamColumns) -> np.ndarray:
    """Released fraction ``eta`` of the granule resupply flux (SPEC 4.1, R9); dimensionless, in [0, 1).

    Exact steady state of the two slow Chen pools with priming rate ``r2`` (1/s) and effective fusion rate ``k_f``
    (1/s, from :func:`kfus`): ``N5 = r2 N6/(k_f + r_m2)`` gives::

        x   = r2 k_f/(k_f + r_m2)        net forward rate constant out of N6
        eta = x/(r_m3 + x)               release k_f N5 divided by resupply r3
    """
    r2 = np.asarray(r2, dtype=np.float64)
    k_f = np.asarray(k_f, dtype=np.float64)
    x = r2 * k_f / (k_f + p["fast.r_m2"])
    return x / (p["fast.r_m3"] + x)
