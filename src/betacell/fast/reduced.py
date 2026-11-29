"""Tier R: the reduced fast map, the model of record of the fast layer (SPEC 4.1, equations R1-R11).

An algebraic, time-averaged map from extracellular glucose, incretin state, parameters and four slow-state
modifiers to flux, K(ATP) open fraction, active fraction, Ca, secretion and proinsulin translation::

    glucose -> transport (R1) -> glucokinase flux (R2) -> metabolic signal (R3) -> K(ATP) (R4)
            -> active fraction (R5) -> Ca, ER Ca (R6) -> amplification (R7) -> granule supply (R8)
            -> release (R9) -> secretion (R10);   metabolic signal -> translation (R11)

Equations are those of SPEC 4.1 after the Appendix B.1 corrections: the plateau law of (R5) is linear in the
conductance margin with a smooth cap at 1 (``fast.D_sat``, ``fast.w_sat``), the background K conductance is
``fast.g_Kbg``, and ``J_th`` / ``K_TJ`` are wild-type constants taken from the :class:`~betacell.types.Reference`
(they are NOT recomputed from a mutant's ``fast.K_GK`` / ``fast.v_GK``). The transporter balance (R1) is solved
to convergence (SPEC 8.4.1), not by two fixed-point passes.

Units (SPEC 3.1): glucose mM; Ca uM; conductances relative to the reference maximal K(ATP) conductance; fluxes
``J`` as fraction of glucokinase Vmax; ``GF`` in granules/min/cell; no time (time-averaged).

Shapes (SPEC 3.3): parameters ``(N, 1)``; modifiers ``(N, K)``; glucose broadcastable to ``(N, K)`` or
``(2, N, K)``; every output has the common broadcast shape. Everything is elementwise numpy without a Python
branch on values, with one exception: in the solve of (R1) the elements that are not converged after the common
Newton steps are iterated further as a subset. Which elements those are is decided per element from its own
values, so a row never depends on the other rows of its batch (bitwise, test N07).

This module imports only ``params``, ``types``, ``units`` and :mod:`betacell.fast.exocytosis`; it knows nothing
about the slow or organism layers.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from ..params import ParamSet
from ..types import FastMods, FastOut, Reference
from ..units import S_PER_MIN
from .exocytosis import ParamColumns, kfus, release_fraction

__all__ = [
    "hill", "softplus", "reference_constants", "reference_mods",
    "gk_flux", "intracellular_glucose", "katp_open_fraction", "threshold_open_fraction", "plateau_fraction",
    "tier_r",
]

#: Smallest positive normal float: keeps ``0/0`` out of the Newton slope of (R1) at zero glucose (a floating-point
#: guard, not a model constant).
_TINY = float(np.finfo(np.float64).tiny)


# ---------------------------------------------------------------------------------------------------------------------
# helper functions of SPEC section 4
# ---------------------------------------------------------------------------------------------------------------------
def hill(x: ArrayLike, K: ArrayLike, n: ArrayLike) -> np.ndarray:
    """``hill(x, K, n) = x_+^n / (K^n + x_+^n)`` with ``x_+ = max(x, 0)`` (SPEC 4, helper functions)."""
    xn = np.power(np.maximum(x, 0.0), n)
    return xn / (np.power(K, n) + xn)


def softplus(x: ArrayLike, s: ArrayLike) -> np.ndarray:
    """``sp(x, s) = s ln(1 + exp(x/s))`` (SPEC 4, helper functions); overflow-safe, ``sp(-inf) = 0``."""
    return s * np.logaddexp(0.0, np.asarray(x, dtype=np.float64) / s)


# ---------------------------------------------------------------------------------------------------------------------
# parameter access on the hot path
# ---------------------------------------------------------------------------------------------------------------------
class _SharedColumns(dict):
    """The stored columns of a :class:`ParamSet` for the hot path (``ParamSet.columns`` as a plain dict): a column
    shared by all rows is ``(1, 1)``, a per-row column ``(N, 1)``.

    ``ParamSet.__getitem__`` returns a shared column as a zero-stride ``(N, 1)`` broadcast view; arithmetic on it
    loops over ``N`` identical values. The stored ``(1, 1)`` column gives numpy a scalar operand instead: the same
    values and bitwise the same results, in 10-25% less time per Tier R call at batches of a few thousand rows.
    One instance is kept per parameter set (``ParamSet.memo``).
    """

    __slots__ = ()

    def scalar(self, name: str) -> float:
        """Value of a setting that is the same for every row (``ParamSet.scalar``)."""
        col = self[name]
        first = float(col[0, 0])
        if col.shape[0] > 1 and not np.all(col == first):
            raise ValueError(f"parameter {name!r} differs between rows; it has no scalar value")
        return first


class _Transport(NamedTuple):
    """Constants of the transporter balance (R1)-(R2) for a set of elements (mutually broadcastable arrays)."""

    K: np.ndarray           #: fast.K_glut, mM
    V: np.ndarray           #: fast.V_glut
    scale: np.ndarray       #: glucokinase prefactor of (R2): v_GK (1 - phi_G6PC2)/(1 - phi_ref)
    K_GK_n: np.ndarray      #: K_GK^n_GK
    n_GK: np.ndarray        #: fast.n_GK
    v_HK: np.ndarray        #: fast.v_HK
    K_HK: np.ndarray        #: fast.K_HK, mM


class _TransportSolver(NamedTuple):
    """Settings of the solve of (R1) (``num.glut_*``; the same for every row)."""

    newton: int             #: Newton steps taken by every element
    newton_extra: int       #: further Newton steps of the elements that are not converged after those
    tol: float              #: accepted relative error of G_i
    bisect: int             #: bisection steps of the elements that Newton does not converge


class _Static(NamedTuple):
    """Stage quantities of Tier R that depend on parameters only (not on glucose or the slow state); computed
    once per parameter set with the same expressions the stages would use."""

    transport: _Transport   #: constants of (R1)-(R2)
    solver: _TransportSolver
    c_act: np.ndarray       #: cytosolic Ca of the active state c_a' (R6)
    H_r: np.ndarray         #: hill(c_r, K_S, 2), SERCA drive when silent (R6)
    H_act: np.ndarray       #: hill(c_a', K_S, 2), SERCA drive when active (R6)
    cK_r: np.ndarray        #: c_r/(c_r + K_p), priming Ca dependence when silent (R9)
    cK_act: np.ndarray      #: c_a'/(c_a' + K_p), when active (R9)
    kf_r: np.ndarray        #: kfus(cmd_r), fusion rate when silent (R9)
    kf_act: np.ndarray      #: kfus(cmd_a'), when active (R9)


def _transport_constants(p: ParamColumns) -> _Transport:
    n_GK = p["fast.n_GK"]
    return _Transport(K=p["fast.K_glut"], V=p["fast.V_glut"],
                      scale=p["fast.v_GK"] * (1.0 - p["fast.phi_G6PC2"]) / (1.0 - p["fast.phi_ref"]),
                      K_GK_n=np.power(p["fast.K_GK"], n_GK), n_GK=n_GK, v_HK=p["fast.v_HK"], K_HK=p["fast.K_HK"])


def _transport_solver(p: ParamColumns) -> _TransportSolver:
    return _TransportSolver(newton=int(p.scalar("num.glut_newton")),
                            newton_extra=int(p.scalar("num.glut_newton_extra")), tol=p.scalar("num.glut_tol"),
                            bisect=int(p.scalar("num.glut_bisect")))


def _static(p: _SharedColumns) -> _Static:
    c_r, g_Ca, K_S, K_p, cmd_r = p["fast.c_r"], p["fast.g_Ca"], p["fast.K_S"], p["fast.K_p"], p["fast.cmd_r"]
    c_act = c_r + (p["fast.c_a"] - c_r) * g_Ca * np.power(p["fast.g_Kv"], -p["fast.e_Kv"])
    cmd_act = cmd_r + (p["fast.cmd_a"] - cmd_r) * g_Ca
    return _Static(transport=_transport_constants(p), solver=_transport_solver(p), c_act=c_act,
                   H_r=hill(c_r, K_S, 2.0), H_act=hill(c_act, K_S, 2.0), cK_r=c_r / (c_r + K_p),
                   cK_act=c_act / (c_act + K_p), kf_r=kfus(cmd_r, p), kf_act=kfus(cmd_act, p))


# ---------------------------------------------------------------------------------------------------------------------
# reference constants and wild-type modifiers
# ---------------------------------------------------------------------------------------------------------------------
def reference_constants(p: ParamSet) -> dict[str, np.ndarray]:
    """The two Tier R reference constants ``{"J_th", "K_TJ"}``, each ``(N, 1)`` (SPEC 4.6 step 1).

    ``J_th = hill(G_thr, K_GK, n_GK)`` is the metabolic signal at the activity threshold (it fixes the threshold
    conductance ``o_th`` of R4) and ``K_TJ = hill(G_T, K_GK, n_GK)`` the half-point of translation (R11).

    ``p`` must be the WILD-TYPE parameter set of the ensemble member: the result belongs in the member's
    ``Reference`` (``Reference.build(p.n, K, **reference_constants(p))``) and is not recomputed for genotypes.
    """
    K_GK, n_GK = p["fast.K_GK"], p["fast.n_GK"]
    return {"J_th": hill(p["fast.G_thr"], K_GK, n_GK), "K_TJ": hill(p["fast.G_T"], K_GK, n_GK)}


def reference_mods(n: int, K: int = 1) -> FastMods:
    """Slow-state modifiers of the reference state, each ``(n, K)``: ``gamma = 0``, ``m_ox = s_ER = C = 1``."""
    one = np.ones((n, K))
    return FastMods(gamma=np.zeros((n, K)), m_ox=one, s_ER=one.copy(), C=one.copy())


# ---------------------------------------------------------------------------------------------------------------------
# stages R1-R5 (public so that protocols can inspect them; tier_r composes them)
# ---------------------------------------------------------------------------------------------------------------------
def _flux(x: np.ndarray, t: _Transport) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(R2) at intracellular glucose ``x >= 0``: ``(J, h, hk)`` with the saturations ``h`` of glucokinase and
    ``hk`` of the low-Km hexokinase."""
    xn = np.power(x, t.n_GK)
    h = xn / (t.K_GK_n + xn)
    hk = x / (t.K_HK + x)
    return t.scale * h + t.v_HK * hk, h, hk


def gk_flux(G_i: ArrayLike, p: ParamColumns) -> np.ndarray:
    """(R2) Glucose phosphorylation flux at intracellular glucose ``G_i`` (mM), fraction of glucokinase Vmax.

    ``J = v_GK (1 - phi_G6PC2)/(1 - phi_ref) hill(G_i, K_GK, n_GK) + v_HK G_i/(K_HK + G_i)``. ``phi_G6PC2`` is the
    futile-cycle fraction and ``phi_ref`` its fixed wild-type normaliser, so the wild type has
    ``J = v_GK hill(G_i)``; ``v_HK`` is the disallowed low-Km hexokinase (0 in the wild type).
    """
    return _flux(np.maximum(np.asarray(G_i, dtype=np.float64), 0.0), _transport_constants(p))[0]


def _newton_step(a: np.ndarray, occupancy: np.ndarray, t: _Transport) -> np.ndarray:
    """One Newton step on ``g(a) = a + J(G_i(a))/V_glut - occupancy`` (R1), kept inside ``[0, occupancy]``.

    With ``G_i = K_glut a/(1 - a)`` both terms of (R2) are sigmoids of ``ln G_i`` and ``dG_i/da = G_i/(a (1 - a))``,
    so ``dg/da = 1 + [n_GK scale h (1 - h) + v_HK hk (1 - hk)] / (V_glut a (1 - a))``.
    """
    outside = 1.0 - a
    J, h, hk = _flux(t.K * a / outside, t)
    inside = np.maximum(a * outside, _TINY)                 # a = 0: the slope term is 0/tiny = 0
    slope = 1.0 + (t.n_GK * t.scale * h * (1.0 - h) + t.v_HK * hk * (1.0 - hk)) / inside / t.V
    return np.clip(a - (a + J / t.V - occupancy) / slope, 0.0, occupancy)


def _balance(a: np.ndarray, occupancy: np.ndarray, t: _Transport) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(G_i, J, g)`` at inside occupancy ``a``: ``G_i = K_glut a/(1 - a)``, ``J`` of (R2) and the residual
    ``g = a + J/V_glut - occupancy`` of the transporter balance."""
    G_i = t.K * a / (1.0 - a)
    J = _flux(G_i, t)[0]
    return G_i, J, a + J / t.V - occupancy


def _unconverged(a: np.ndarray, g: np.ndarray, tol: float) -> np.ndarray:
    """True where the relative error of ``G_i`` may exceed ``tol``. Because ``dg/da >= 1`` the root is within
    ``|g|`` of ``a``, and ``d ln G_i = da/(a (1 - a))``. A non-finite residual counts as not converged."""
    return ~(np.abs(g) <= tol * a * (1.0 - a))


def _transport_slow(a: np.ndarray, occupancy: np.ndarray, t: _Transport, solver: _TransportSolver) -> np.ndarray:
    """Occupancy of the elements (1-D arrays) that the first Newton steps left unconverged: further Newton steps,
    then bisection on ``[0, occupancy]`` for those still outside the tolerance (``g`` is increasing in ``a``,
    ``g(0) <= 0 <= g(occupancy)``). A NaN stays NaN."""
    for _ in range(solver.newton_extra):
        a = _newton_step(a, occupancy, t)
    stuck = _unconverged(a, _balance(a, occupancy, t)[2], solver.tol)
    if stuck.any():
        occ, ts = occupancy[stuck], _Transport(*(field[stuck] for field in t))
        lo, hi = 0.0 * occ, occ
        for _ in range(solver.bisect):
            mid = 0.5 * (lo + hi)
            below = _balance(mid, occ, ts)[2] < 0.0
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        a[stuck] = 0.5 * (lo + hi)
    return a


def _transport(G: np.ndarray, t: _Transport, solver: _TransportSolver) -> tuple[np.ndarray, np.ndarray]:
    """(R1)-(R2): intracellular glucose ``G_i`` and flux ``J(G_i)`` at the root of the transporter balance.

    Every element takes ``solver.newton`` Newton steps from ``a = occupancy`` (``G_i = G``). An element whose
    residual then bounds the relative error of ``G_i`` by ``solver.tol`` is done; the others go through
    :func:`_transport_slow`. The path of an element depends on its own values only, so a row never depends on
    its batch (test N07).
    """
    G = np.maximum(G, 0.0)
    occupancy = G / (t.K + G)
    a = occupancy
    for _ in range(solver.newton):
        a = _newton_step(a, occupancy, t)
    G_i, J, g = _balance(a, occupancy, t)
    slow = _unconverged(a, g, solver.tol)
    if slow.any():
        a = np.array(np.broadcast_to(a, slow.shape))
        a[slow] = _transport_slow(a[slow], np.broadcast_to(occupancy, slow.shape)[slow],
                                  _Transport(*(np.broadcast_to(field, slow.shape)[slow] for field in t)), solver)
        G_i, J, _ = _balance(a, occupancy, t)
    return G_i, J


def intracellular_glucose(G: ArrayLike, p: ParamColumns) -> np.ndarray:
    """(R1) Intracellular glucose ``G_i`` (mM): facilitated transport in balance with phosphorylation.

    ``G_i`` is the root in ``[0, G]`` of ``V_glut [G/(K_glut + G) - G_i/(K_glut + G_i)] = J(G_i)`` with ``J`` of
    (R2). The root is unique (both sides are monotone in ``G_i``) and is found to a relative error of
    ``num.glut_tol`` by Newton steps on the inside occupancy ``a = G_i/(K_glut + G_i)`` with a bisection
    fall-back (:func:`_transport`). ``G = 0`` gives ``G_i = 0``.
    """
    return _transport(np.asarray(G, dtype=np.float64), _transport_constants(p), _transport_solver(p))[0]


def katp_open_fraction(J_m: ArrayLike, p: ParamColumns) -> np.ndarray:
    """(R4) K(ATP) open fraction ``o = 1/(1 + exp(kappa (J_m - J_half))/f_ATP^nK)``, in (0, 1).

    A logistic in the metabolic signal; ``f_ATP`` (fold change of the ATP half-inhibition) shifts it by
    ``nK ln(f_ATP)/kappa`` in ``J``. The exponent is clipped to ``+-num.exp_clip``.
    """
    clip = p["num.exp_clip"]
    exponent = np.clip(p["fast.kappa"] * (J_m - p["fast.J_half"]) - p["fast.nK"] * np.log(p["fast.f_ATP"]),
                       -clip, clip)
    return 1.0 / (1.0 + np.exp(exponent))


def threshold_open_fraction(p: ParamColumns, ref: Reference) -> np.ndarray:
    """(R4) Open fraction at the activity threshold, ``o_th = 1/(1 + exp(kappa (J_th - J_half)))``, ``(N, 1)``.

    ``J_th`` comes from the member's ``Reference``: ``o_th`` is a fixed "conductance at threshold" that contains
    neither ``f_ATP`` nor ``gbar_KATP`` nor the genotype's glucokinase parameters.
    """
    clip = p["num.exp_clip"]
    return 1.0 / (1.0 + np.exp(np.clip(p["fast.kappa"] * (ref.J_th - p["fast.J_half"]), -clip, clip)))


def plateau_fraction(o: ArrayLike, o_th: ArrayLike, p: ParamColumns) -> np.ndarray:
    """(R4)-(R5) Active (plateau) fraction ``PF`` in [0, 1] from the K(ATP) open fraction.

    ``g = gbar_KATP o + g_Kbg o_th`` (total K conductance), ``D = ln(o_th g_Ca/g)`` (conductance margin),
    ``D_+ = sp(D, w_th)`` (sharp threshold), ``x = D_+/D_sat`` and ``PF = clip(x - sp(x - 1, w_sat), 0, 1)``:
    linear in ``D_+`` with a smooth cap at 1 (Appendix B.1 item 1). The cap is evaluated in the algebraically
    identical form ``1 - sp(1 - x, w_sat)``, which has no cancellation at large ``x`` (``g -> 0`` gives ``PF = 1``).
    ``g_Kbg`` bounds ``D`` by ``ln(g_Ca/g_Kbg)`` and so caps ``PF`` below 1.
    """
    g = p["fast.gbar_KATP"] * o + p["fast.g_Kbg"] * o_th
    with np.errstate(divide="ignore"):          # g = 0 (no K conductance) -> D = +inf; g_Ca = 0 -> D = -inf
        D = np.log(o_th * p["fast.g_Ca"] / g)
    x = softplus(D, p["fast.w_th"]) / p["fast.D_sat"]
    return np.clip(1.0 - softplus(1.0 - x, p["fast.w_sat"]), 0.0, 1.0)


# ---------------------------------------------------------------------------------------------------------------------
# the map
# ---------------------------------------------------------------------------------------------------------------------
def tier_r(G: ArrayLike, p: ParamSet, mods: FastMods, inc: ArrayLike, ref: Reference, *,
           pf_clamp: ArrayLike | None = None) -> FastOut:
    """Tier R, the reduced fast map (SPEC 4.1, R1-R11). Pure and elementwise.

    Parameters
    ----------
    G : extracellular glucose, mM; broadcastable to ``(N, K)`` or ``(2, N, K)``. Glucose per trajectory and
        operating point, ``(2, N)``, must be passed with the class axis: ``G[:, :, None]``.
    p : parameters of the ``N`` rows (the genotype's composed set).
    mods : slow-state modifiers ``(gamma, m_ox, s_ER, C)``, each ``(N, K)``: adaptation shift of the metabolic
        signal, mitochondrial competence ``Mh mt``, SERCA integrity, insulin store.
    inc : incretin state, 0 (fasting) or 1 (fed); scalar or ``(2, 1, 1)`` (``betacell.types.INC``).
    ref : reference constants of the member; only ``J_th`` and ``K_TJ`` are read.
    pf_clamp : optional protocol clamp of the active fraction (depolarisation clamp, test F23): replaces the
        ``PF`` of (R5) by this value in [0, 1] for all downstream stages; ``o`` stays the metabolic value.

    Returns
    -------
    FastOut with ``J, J_raw, J_m, o, PF, c, c_er, GF, ISR, Tr, amp, eta``, each float64 of the common broadcast
    shape of the inputs (``(N, K)`` or ``(2, N, K)``).
    """
    gamma, m_ox, s_ER, C = mods
    G = np.asarray(G, dtype=np.float64)
    inc = np.asarray(inc, dtype=np.float64)
    n_rows = p.n
    source = p
    p = source.memo("fast.reduced.columns", lambda: _SharedColumns(source.columns))
    static: _Static = source.memo("fast.reduced.static", lambda: _static(p))

    # (R1)-(R2) transport in balance with glucokinase flux
    J = _transport(G, static.transport, static.solver)[1]

    # (R3) metabolic signal: oxidative flux, shifted by the adaptation
    J_raw = J * m_ox
    J_m = np.maximum(J_raw + gamma, 0.0)

    # (R4)-(R5) K(ATP) and active fraction
    o = katp_open_fraction(J_m, p)
    if pf_clamp is None:
        PF = plateau_fraction(o, threshold_open_fraction(p, ref), p)
    else:
        PF = np.clip(np.asarray(pf_clamp, dtype=np.float64), 0.0, 1.0)
    silent = 1.0 - PF

    # (R6) two-state (silent / active) Ca averages; less repolarising K conductance gives more Ca per active time
    c_r, g_Ca, c_act = p["fast.c_r"], p["fast.g_Ca"], static.c_act
    c = c_r + (c_act - c_r) * PF
    H = silent * static.H_r + PF * static.H_act
    c_er = c + p["fast.cer_max"] * p["fast.serca"] * s_ER * H / p["fast.leak"]

    # (R7) amplification: incretin and Gi tone act only through cAMP
    camp = np.maximum(1.0 + p["fast.a_inc"] * inc - p["fast.gi_tone"], p["fast.camp_min"])
    amp = 1.0 + p["fast.v_amp"] * p["fast.amp_gain"] * hill(J_m, p["fast.K_amp"], p["fast.n_amp"]) * camp

    # (R8) Ca-gated, metabolically amplified granule supply, limited by the store
    exo = p["fast.exo"]
    trig = np.minimum(PF * g_Ca, 1.0)
    K_C = p["fast.K_C"]
    avail = (1.0 + K_C) * C / (K_C + C)
    r3 = (p["fast.r3b"] + p["fast.r30"] * (amp * trig + p["fast.tau_r"] * silent)) * avail * exo

    # (R9) release probability from the two slow Chen pools
    cK = silent * static.cK_r + PF * static.cK_act
    r2 = p["fast.r20"] * exo * p["fast.prime"] * cK
    k_f = silent * static.kf_r + PF * static.kf_act
    eta = release_fraction(r2, k_f, p)

    # (R10) secretion: granule flux (workload) and bioactive insulin (plasma)
    GF = p["fast.isr_scale"] * S_PER_MIN * r3 * eta
    ISR = GF * p["fast.q_ins"] * p["fast.proc"]

    # (R11) proinsulin translation
    T_min = p["fast.T_min"]
    Tr = T_min + (1.0 - T_min) * hill(J_m, ref.K_TJ, p["fast.n_TJ"])

    fields = (J, J_raw, J_m, o, PF, c, c_er, GF, ISR, Tr, amp, eta)
    shape = np.broadcast_shapes((n_rows, 1), *(f.shape for f in fields))
    return FastOut(*(f if f.shape == shape else np.array(np.broadcast_to(f, shape)) for f in fields))
