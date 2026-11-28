"""Reference normalisation (SPEC 4.6): :func:`calibrate_reference`.

For the wild-type parameters of one or more ensemble members it computes the constants that make the reference
individual (``gamma = 0``; ``m_ox = s_ER = C = Bp = X = Mh = Id = 1``; ``SUM_k B_k = 1``) an exact fixed point of
the whole model with fasting glucose ``org.G_fast_ref``. Gene effects are applied to the parameter set afterwards;
the constants of a member are never recomputed for its mutants (``J_th`` and ``K_TJ`` in particular, SPEC 4.1).

The algorithm is the one of SPEC 4.6, each step delegated to the layer that owns the equations:

1. ``J_th``, ``K_TJ``                                   ``fast.reduced.reference_constants``
2. ``I_ref`` (renal term included), ``kappa_I``          ``organism.glucose.required_insulin`` and Tier R
3. ``G_fed_ref``                                         ``organism.glucose.solve_glucose``
4.-7. daily means, ``kap``, UPR constants, ``rho_norm``  ``slow.cell.slow_reference_constants``
8. ``Sec11_ref``                                         Tier R at ``org.G_sec11``

Everything is elementwise in the member axis, so a member's constants do not depend on the other rows.
"""
from __future__ import annotations

import numpy as np

from ..fast.reduced import reference_constants, reference_mods, tier_r
from ..organism.glucose import (glucose_supply, initial_glucose, make_insulin_fn, required_insulin, solve_glucose)
from ..params import ParamSet
from ..slow.cell import slow_reference_constants
from ..types import INC, OP_FASTING, OP_FED, Reference

__all__ = ["calibrate_reference", "wild_type_rows", "match_rows"]

#: The fed point is solved this many times, each solve warm-started from the last, so that ``G_fed_ref`` is the
#: root of (O1)-(O2) to rounding and the kernel's own warm-started solve reproduces it (test N02).
_FED_SOLVES = 3


def calibrate_reference(p: ParamSet, K: int = 3) -> Reference:
    """Reference constants of the wild-type members ``p`` (SPEC 4.6), one ``Reference`` row per row of ``p``.

    Parameters
    ----------
    p : WILD-TYPE parameters, one row per ensemble member. Rows that carry gene effects give a reference in
        which the mutant itself is the "reference individual", which is never what a screen wants.
    K : number of heterogeneity classes (SPEC 4.8); fixes ``z``, ``w`` and the shape of ``rho_norm``.

    Returns
    -------
    Reference with every constant of SPEC 8.3, ``Prime_ref`` (regression value of 4.6) and ``wt = p``.

    Raises ``ValueError`` if a member cannot hold ``org.G_fast_ref`` with positive insulin, or if a constant is
    not finite (a parameter row far outside the registry bounds).
    """
    if K < 1:
        raise ValueError("K must be >= 1")
    n = p.n
    stage1 = reference_constants(p)                                       # step 1: J_th, K_TJ
    ref0 = Reference.build(n, 1, **stage1)
    mods = reference_mods(n, 1)

    # step 2: fasting point. I_ref from (O1) at G_fast_ref with the renal term; kappa_I from (O2) with B Id = 1.
    G0 = initial_glucose(p)
    I_ref = required_insulin(G0, p)[OP_FASTING][:, None]
    if not np.all(I_ref > 0.0):
        raise ValueError("org.G_fast_ref cannot be held with positive insulin (check org.R0, E_G0, k_ren, G_ren)")
    isr_fast = tier_r(G0[OP_FASTING][:, None], p, mods, 0.0, ref0).ISR
    kappa_I = I_ref * p["org.k_I"] / isr_fast

    # step 3: fed point from the organism solve itself (R = meal R0, inc = 1)
    one = np.ones((n, 1))
    insulin_fn = make_insulin_fn(lambda G, inc: tier_r(G, p, mods, inc, ref0), one, one, kappa_I, p)
    R = glucose_supply(p)
    G = G0
    for _ in range(_FED_SOLVES):
        sol = solve_glucose(insulin_fn, p, 1.0, R, G)
        G = sol.G
    G_fed_ref = G[OP_FED][:, None]

    # steps 4-7: slow-layer constants at the two operating points of the reference individual
    points = tier_r(G[:, :, None], p, mods, INC, ref0)
    slow = slow_reference_constants(points, p, p["org.w_fed"], K)

    # step 8: per-cell secretion at the standard challenge
    Sec11_ref = tier_r(p["org.G_sec11"], p, mods, 0.0, ref0).ISR

    ref = Reference.build(n, K, kappa_I=kappa_I, I_ref=I_ref, G_fed_ref=G_fed_ref, Sec11_ref=Sec11_ref, wt=p,
                          **stage1, **slow)
    for name in Reference.ROW_FIELDS + ("rho_norm",):
        if not np.all(np.isfinite(getattr(ref, name))):
            raise ValueError(f"calibrate_reference: constant {name} is not finite")
    return ref


def match_rows(ref: Reference, n: int) -> Reference:
    """``ref`` with ``n`` rows: unchanged if it has them, a one-row reference repeated (one member, many rows)."""
    if ref.n == n:
        return ref
    if ref.n == 1:
        return ref.take(np.zeros(n, dtype=np.int64))
    raise ValueError(f"Reference has {ref.n} rows for {n} parameter rows")


def wild_type_rows(p: ParamSet, ref: Reference) -> ParamSet:
    """The wild-type counterpart of every row of ``p``: the member's wild-type parameters (``ref.wt``) in the
    SAME environment and with the same numerics as the row (SPEC 5.1: "the same ensemble member's wild-type run
    at the same age and environment").

    Parameters of role ``environment`` and ``numeric`` are copied from ``p``; everything else (constants,
    baseline, gene handles including the out-of-cell handles ``env.S_mult``, ``env.E_add``, ``env.FFA_add``) is
    the member's wild type.
    """
    if ref.wt is None:
        raise ValueError("this Reference carries no wild-type rows (Reference.wt); build it with "
                         "calibrate_reference or pass wt= to Reference.build")
    wt = match_rows(ref, p.n).wt
    registry = p.registry
    varying = set(p.varying())
    copied = {}
    for name in registry.by_role("environment") + registry.by_role("numeric"):
        copied[name] = p[name][:, 0] if name in varying else p.scalar(name)
    return wt.replace(copied)
