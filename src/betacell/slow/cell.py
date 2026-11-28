"""All algebraic slow quantities of one kernel step (SPEC 4.3, 4.7 step 2): :func:`cell_algebra`.

The aggregate of the slow layer: from the Tier R output at the two daily operating points, the current slow state,
the parameters, the member's reference constants and the environment it evaluates (S1)-(S5), (S7)-(S10),
(S12)-(S15) and the adaptation target of (S16), and returns them as a :class:`~betacell.types.CellAlg`.

Timescale bridge C (SPEC 4.7): every nonlinear quantity is evaluated PER OPERATING POINT and then averaged with
the weights ``1 - w_fed`` (fasting) and ``w_fed`` (fed) - never at the mean glucose. UPR signalling is at
quasi-steady state on the day scale. Nothing here reads plasma glucose (decision 5): the fast layer enters only
through fluxes, Ca, granule flux and translation.

:func:`slow_reference_constants` computes the slow-layer part of the reference normalisation (SPEC 4.6 steps 4-7)
with the same functions, so that the reference individual is an exact fixed point of :func:`cell_algebra`.

Shapes (SPEC 3.3): fast output ``(2, N, K)``; slow state ``(N, K)``; parameters, reference constants and
environment ``(N, 1)``; every field of the result ``(N, K)``. Elementwise numpy: a row never depends on its batch.
This module imports only ``params``, ``types`` and the other slow modules; it knows nothing about the fast or
organism layers (the engine passes their outputs in).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import ArrayLike

from ..params import ParamSet
from ..types import CellAlg, EnvNow, FastOut, Reference, SlowState, class_nodes
from . import er, fate, redox_mito

__all__ = ["daily_mean", "cell_algebra", "slow_reference_constants"]


def daily_mean(x: ArrayLike, w_fed: ArrayLike) -> np.ndarray:
    """Daily mean over the two operating points, ``xbar = (1 - w_fed) x[fasting] + w_fed x[fed]`` (SPEC 4).

    ``x`` has the operating-point axis first, ``(2, ...)``; ``w_fed`` is a scalar or ``(N, 1)``.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.shape[0] != 2:
        raise ValueError(f"daily_mean needs the operating-point axis of size 2 first, got shape {x.shape}")
    return (1.0 - w_fed) * x[0] + w_fed * x[1]


def _averager(fast: FastOut, w_fed: ArrayLike) -> Callable[[np.ndarray], np.ndarray]:
    """Daily mean for a two-point fast output ``(2, N, K)``; identity for a single operating point ``(N, K)``."""
    if np.ndim(fast.J) == 3:
        return lambda x: daily_mean(x, w_fed)
    if np.ndim(fast.J) == 2:
        return lambda x: np.asarray(x, dtype=np.float64)
    raise ValueError(f"FastOut fields must be (2, N, K) or (N, K), got shape {np.shape(fast.J)}")


def cell_algebra(fast: FastOut, st: SlowState, p: ParamSet, ref: Reference, env: EnvNow,
                 w_fed: ArrayLike) -> CellAlg:
    """All algebraic slow quantities of one step at the current (old) slow state (SPEC 4.7 step 2).

    Parameters
    ----------
    fast : Tier R output at the two operating points, fields ``(2, N, K)`` (0 = fasting, 1 = fed). Read:
        ``Tr`` and ``c_er`` (ER balance), ``J`` (TXNIP, identity), ``J_raw`` (ROS, adaptation), ``c`` (Ca
        overload), ``GF`` (workload). A single operating point ``(N, K)`` is taken as lasting all day (the
        closed forms hours mode relaxes to, test N05); ``w_fed`` is then unused.
    st : slow state; read only (``Bp``, ``X``, ``Mh``, ``O`` and ``age``).
    p : composed parameters of the ``N`` rows.
    ref : reference constants of the member (wild type; never recomputed for a genotype).
    env : environment now: lipid load ``FFA`` and autoimmune pressure ``E`` (= cytokine level), each ``(N, 1)``;
        ``S`` is not read by the slow layer.
    w_fed : weight of the fed point in daily means (``org.w_fed``), scalar or ``(N, 1)``.

    Returns
    -------
    CellAlg, every field ``(N, K)``: daily means ``U, att, R, CHOP``; ``Jsyn`` (S5); the relaxation targets
    ``Bp_inf`` (S7), ``s_inf`` (S8), ``ROS`` (target of ``X``, S10), ``Mh_inf`` with ``tau_Mh`` in days (S11),
    ``gam_inf`` (S16); ``TX`` (S9); workload ``W`` (S6); ``Prime`` (S13); hazard ``h`` and replication ``rho``
    per day (S14, S15); identity stress ``S_id`` (S12); and the daily means ``J_bar``, ``J_raw_bar``, ``c_bar``.
    The IAPP target is not part of ``CellAlg``: where ``slow.iapp_on = 1`` the kernel gets it from
    ``redox_mito.iapp_target(alg.W, p)``.
    """
    mean = _averager(fast, w_fed)
    q = er.SharedColumns(p)
    FFA, cyt = env.FFA, env.E
    X = st.X

    # (S1)-(S5) ER balance and UPR outputs per operating point, then daily means
    J0 = er.synthesis_load(fast.Tr, q, ref.T_ref)
    Phi = er.clearance_capacity(fast.c_er, st.Bp, X, q, ref.phiCa_ref)
    balance = er.er_balance(J0, Phi, FFA, q, ref.kap)
    upr = er.upr_outputs(balance.U, q)
    Jsyn = mean(er.folded_yield(J0, balance.att, upr.R, upr.phix, q)) / ref.Jsyn_ref
    U_bar, att_bar = mean(balance.U), mean(balance.att)
    R_bar, CHOP_bar = mean(upr.R), mean(upr.CHOP)

    # daily means of the fast read-outs; workload (S6)
    J_bar, J_raw_bar, c_bar = mean(fast.J), mean(fast.J_raw), mean(fast.c)
    W = mean(fast.GF) / ref.GF_ref

    # (S7)-(S11) chaperone target, SERCA, TXNIP, ROS, mitochondria
    Bp_inf = er.bp_target(U_bar, q)
    s_inf = redox_mito.serca_target(CHOP_bar, X, FFA, cyt, q, ref.CHOP_ref)
    TX = redox_mito.txnip(J_bar, CHOP_bar, R_bar, q, ref.J_set, ref.TX_ref)
    O_excess = redox_mito.iapp_excess(st.O, q, ref.O_ref)
    ROS = redox_mito.ros(J_raw_bar, st.Mh, Jsyn, TX, X, FFA, cyt, O_excess, q, ref.J_set, ref.ROS_ref)
    Mh_inf, tau_Mh = redox_mito.mito_target(X, q)

    # (S12)-(S16) identity, priming, hazard, replication, adaptation target
    S_id = fate.identity_stress(X, U_bar, J_bar, cyt, q, ref.J_set)
    Prime = fate.priming(CHOP_bar, R_bar, TX, X, c_bar, att_bar, cyt, O_excess, q, ref.c_ref, ref.att_ref)
    h = fate.hazard(Prime, U_bar, cyt, q, ref.z)
    rho = fate.replication(W, CHOP_bar, st.age[:, None], q, ref.rho_norm, ref.CHOP_ref)
    gam_inf = fate.gamma_target(J_raw_bar, q, ref.J_set)

    shape = np.shape(st.B)
    fields = (U_bar, att_bar, R_bar, CHOP_bar, Jsyn, Bp_inf, TX, s_inf, ROS, W, Prime, h, rho, S_id, gam_inf,
              Mh_inf, tau_Mh, J_bar, J_raw_bar, c_bar)
    return CellAlg(*(f if f.shape == shape else np.array(np.broadcast_to(f, shape)) for f in fields))


def slow_reference_constants(fast: FastOut, p: ParamSet, w_fed: ArrayLike, K: int = 3) -> dict[str, np.ndarray]:
    """Slow-layer reference constants of SPEC 4.6 steps 4-7 for wild-type members.

    Parameters
    ----------
    fast : Tier R output of the REFERENCE individual (``gamma = 0``, ``m_ox = s_ER = C = 1``) at its two
        operating points ``(G_fast_ref, inc = 0)`` and ``(G_fed_ref, inc = 1)``; fields ``(2, N, 1)``.
    p : wild-type parameters, one row per ensemble member.
    w_fed : weight of the fed point (``org.w_fed``), scalar or ``(N, 1)``.
    K : number of heterogeneity classes (SPEC 4.8).

    Returns
    -------
    dict ready for ``Reference.build(p.n, K, **constants, ...)``: ``T_ref, J_set, GF_ref, c_ref, phiCa_ref`` (step
    4), ``kap`` (step 5: bisection on ``[num.kap_lo, num.kap_hi]``, ``num.kap_iter`` iterations, so that the daily
    mean of ``U`` is 1), ``att_ref, CHOP_ref, R_ref, Jsyn_ref, TX_ref, ROS_ref`` (step 6), ``Prime_ref`` and
    ``rho_norm`` ``(N, K)`` (step 7), ``O_ref`` (``k_nuc/k_clr`` where the IAPP module is on, else 0), and the
    class nodes ``z``, ``w``. The engine adds ``kappa_I, J_th, K_TJ, I_ref, G_fed_ref, Sec11_ref``.

    Every constant is computed with the equation functions of this package at the reference state (``Bp = X =
    Mh = 1``, no lipid, no cytokines), which for wild-type gene handles is the algorithm of SPEC 4.6 and makes
    the reference individual a fixed point of :func:`cell_algebra` to rounding.
    """
    if np.ndim(fast.J) != 3 or np.shape(fast.J)[0] != 2 or np.shape(fast.J)[2] != 1:
        raise ValueError(f"reference fast output must be (2, N, 1), got shape {np.shape(fast.J)}")
    z, w = class_nodes(K)
    mean = lambda x: daily_mean(x, w_fed)

    # step 4: daily means at the two operating points
    T_ref, J_set, GF_ref, c_ref = mean(fast.Tr), mean(fast.J_raw), mean(fast.GF), mean(fast.c)
    phiCa_ref = mean(er.hill(fast.c_er, p["slow.K_f"], p["slow.h_f"]))

    # step 5: clearance constant kap such that the daily mean burden is exactly 1
    J0 = er.synthesis_load(fast.Tr, p, T_ref)
    Phi = er.clearance_capacity(fast.c_er, 1.0, 1.0, p, phiCa_ref)
    lo = np.array(np.broadcast_to(p["num.kap_lo"], T_ref.shape))
    hi = np.array(np.broadcast_to(p["num.kap_hi"], T_ref.shape))
    kap = 0.5 * (lo + hi)
    for _ in range(int(p.scalar("num.kap_iter"))):
        kap = 0.5 * (lo + hi)
        above = mean(er.er_balance(J0, Phi, 0.0, p, kap).U) > 1.0      # burden too high: clearance too weak
        lo = np.where(above, kap, lo)
        hi = np.where(above, hi, kap)

    # step 6: UPR outputs, yield, TXNIP and ROS at reference
    balance = er.er_balance(J0, Phi, 0.0, p, kap)
    upr = er.upr_outputs(balance.U, p)
    att_ref, CHOP_ref, R_ref = mean(balance.att), mean(upr.CHOP), mean(upr.R)
    Jsyn_ref = mean(er.folded_yield(J0, balance.att, upr.R, upr.phix, p))
    TX_ref = redox_mito.txnip(J_set, CHOP_ref, R_ref, p, J_set, 1.0)
    ROS_ref = redox_mito.ros(J_set, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, p, J_set, 1.0)

    # step 7: priming and the per-class balance of replication against the reference hazard
    Prime_ref = fate.priming(CHOP_ref, R_ref, 1.0, 1.0, c_ref, att_ref, 0.0, 0.0, p, c_ref, att_ref)
    rho_norm = fate.hazard(Prime_ref, 1.0, 0.0, p, z) / p["slow.rho0"]

    O_ref = np.where(p["slow.iapp_on"] > 0.0, p["slow.k_nuc"] / p["slow.k_clr"], 0.0)
    return {"T_ref": T_ref, "J_set": J_set, "GF_ref": GF_ref, "c_ref": c_ref, "phiCa_ref": phiCa_ref, "kap": kap,
            "att_ref": att_ref, "CHOP_ref": CHOP_ref, "R_ref": R_ref, "Jsyn_ref": Jsyn_ref, "TX_ref": TX_ref,
            "ROS_ref": ROS_ref, "Prime_ref": Prime_ref, "rho_norm": rho_norm, "O_ref": O_ref, "z": z, "w": w}
