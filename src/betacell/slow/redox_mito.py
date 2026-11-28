"""ER Ca integrity, TXNIP, redox damage, mitochondrial health and the optional IAPP burden
(SPEC 4.3.2, equations S8-S11; SPEC 4.3.7).

Design rule (SPEC decision 5): no slow equation reads plasma glucose. Toxicity is flux-driven: TXNIP follows the
GLYCOLYTIC flux ``Jbar``, mitochondrial ROS follows the OXIDATIVE flux ``J_raw_bar``. Two closed loops live here:
CHOP -> SERCA down -> ER Ca down -> folding down -> burden up (ER loop), and ROS -> ``Mh`` down -> more ROS per
unit flux and a weaker metabolic signal (redox-mitochondria loop).

Each function returns the TARGET of a relaxation state (``s_ER``, ``X``, ``Mh``, ``O``) or an algebraic
intermediate; the kernel (``engine.kernel.step``) and hours mode apply the time constants. States are
dimensionless (1 at the reference individual); rates per day. Shapes: parameters ``(N, 1)``, states and daily
means ``(N, K)``, environment ``(N, 1)``. Elementwise numpy; reference constants are explicit arguments.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .er import ParamColumns, hill, positive_part

__all__ = ["serca_target", "txnip", "antioxidant", "ros", "mito_target", "iapp_excess", "iapp_target"]


def serca_target(CHOP_bar: ArrayLike, X: ArrayLike, FFA: ArrayLike, cyt: ArrayLike, p: ParamColumns,
                 CHOP_ref: ArrayLike) -> np.ndarray:
    """(S8) Target of SERCA integrity:
    ``s_inf = (1 + k_sC CHOP_ref)/(1 + k_sC CHOPbar + k_sX (X - 1)_+ + k_sF FFA + k_sN cyt)``.

    SERCA is inhibited by CHOP, oxidative damage, lipid and cytokines; 1 at reference. ``s_ER`` relaxes to it
    with ``slow.tau_s`` and multiplies ER Ca uptake in Tier R (R6).
    """
    inhibition = (1.0 + p["slow.k_sC"] * CHOP_bar + p["slow.k_sX"] * positive_part(np.asarray(X) - 1.0)
                  + p["slow.k_sF"] * FFA + p["slow.k_sN"] * cyt)
    return (1.0 + p["slow.k_sC"] * CHOP_ref) / inhibition


def txnip(J_bar: ArrayLike, CHOP_bar: ArrayLike, R_bar: ArrayLike, p: ParamColumns, J_set: ArrayLike,
          TX_ref: ArrayLike) -> np.ndarray:
    """(S9) TXNIP, ``TX = txnip [hill(Jbar, k_tx J_set, 2) + t_U (CHOPbar + Rbar)] / TX_ref``; 1 at reference.

    Driven by the GLYCOLYTIC flux ``Jbar`` (half-point ``k_tx`` times the set-point flux) and induced by the UPR.
    ``TX_ref`` is the bracket at reference (SPEC 4.6 step 6); pass 1 to get the un-normalised value.
    """
    drive = hill(J_bar, p["slow.k_tx"] * J_set, 2.0) + p["slow.t_U"] * (np.asarray(CHOP_bar) + R_bar)
    return p["slow.txnip"] * drive / TX_ref


def antioxidant(X: ArrayLike, p: ParamColumns) -> np.ndarray:
    """(S10) Antioxidant capacity ``AOX = aox (1 + n_N nrf2 X/(K_N + X)) / (1 + n_N/(K_N + 1))``; 1 at reference.

    Basal capacity ``aox`` times the NRF2-dependent induction by damage ``X``, normalised to the wild type at
    ``X = 1``.
    """
    X = np.asarray(X, dtype=np.float64)
    n_N, K_N = p["slow.n_N"], p["slow.K_N"]
    return p["slow.aox"] * (1.0 + n_N * p["slow.nrf2"] * X / (K_N + X)) / (1.0 + n_N / (K_N + 1.0))


def ros(J_raw_bar: ArrayLike, Mh: ArrayLike, Jsyn: ArrayLike, TX: ArrayLike, X: ArrayLike, FFA: ArrayLike,
        cyt: ArrayLike, O_excess: ArrayLike, p: ParamColumns, J_set: ArrayLike, ROS_ref: ArrayLike) -> np.ndarray:
    """(S10) ROS production over antioxidant capacity = target of the oxidative damage ``X``; 1 at reference.

    ``ROS = [rho_m (J_raw_bar/J_set)(1 + d_mito (1 - Mh)) + rho_er Jsyn + rho_tx TX + rho_cy cyt + rho_F FFA
    + rho_O O~] / (AOX ROS_ref)``: mitochondrial ROS follows the OXIDATIVE flux and rises when mitochondria are
    damaged; disulfide formation follows the folded-proinsulin flux ``Jsyn``; plus TXNIP, cytokines, lipid and the
    excess IAPP oligomer burden ``O~`` (:func:`iapp_excess`). ``ROS_ref = rho_m + rho_er + rho_tx`` (SPEC 4.6).
    ``X`` relaxes to ``ROS`` with ``slow.tau_X``.
    """
    mito = p["slow.rho_m"] * (np.asarray(J_raw_bar) / J_set) * (1.0 + p["slow.d_mito"] * (1.0 - np.asarray(Mh)))
    sources = (mito + p["slow.rho_er"] * Jsyn + p["slow.rho_tx"] * TX + p["slow.rho_cy"] * cyt
               + p["slow.rho_F"] * FFA + p["slow.rho_O"] * O_excess)
    return sources / (antioxidant(X, p) * ROS_ref)


def mito_target(X: ArrayLike, p: ParamColumns) -> tuple[np.ndarray, np.ndarray]:
    """(S11) Relaxation form of mitochondrial health: ``(Mh_inf, tau_eff)``, the second in days.

    ``dMh/dt = [q_mph (1 - Mh) - delta_M (X - 1)_+ Mh]/tau_M`` is linear in ``Mh``, so with
    ``k = q_mph + delta_M (X - 1)_+``: ``Mh_inf = q_mph/k`` and ``tau_eff = tau_M/k``. ``m_ox = Mh mt`` is the
    mitochondrial competence handed to Tier R (R3).
    """
    rate = p["slow.q_mph"] + p["slow.delta_M"] * positive_part(np.asarray(X, dtype=np.float64) - 1.0)
    return p["slow.q_mph"] / rate, p["slow.tau_M"] / rate


# ---------------------------------------------------------------------------------------------------------------------
# IAPP module (SPEC 4.3.7; optional, off by default)
# ---------------------------------------------------------------------------------------------------------------------
def iapp_excess(O: ArrayLike, p: ParamColumns, O_ref: ArrayLike) -> np.ndarray:
    """Excess IAPP oligomer burden ``O~ = O - O_ref`` if ``slow.iapp_on = 1``, else 0 (SPEC 4.3.2, 4.3.7).

    Enters ROS (S10, weight ``rho_O``) and priming (S13, weight ``w_O``). With the module off the result is
    exactly 0 whatever ``O`` and ``O_ref`` hold (including NaN placeholders).
    """
    O = np.asarray(O, dtype=np.float64)
    return np.where(p["slow.iapp_on"] > 0.0, O - O_ref, 0.0)


def iapp_target(W: ArrayLike, p: ParamColumns) -> tuple[np.ndarray, np.ndarray]:
    """Relaxation form of the IAPP oligomer burden (SPEC 4.3.7): ``(O_inf, tau_O)``, the second in days.

    ``dO/dt = k_nuc iapp W^2 - k_clr aut O`` gives ``O_inf = k_nuc iapp W^2/(k_clr aut)`` and
    ``tau_O = 1/(k_clr aut)``: nucleation grows with the square of the workload ``W`` (co-secretion with
    insulin), clearance is autophagic. ``O_ref = k_nuc/k_clr`` is the wild-type value at ``W = 1``. The state is
    only advanced where ``slow.iapp_on = 1``.
    """
    clearance = p["slow.k_clr"] * p["slow.aut"]
    return p["slow.k_nuc"] * p["slow.iapp"] * np.square(np.asarray(W, dtype=np.float64)) / clearance, 1.0 / clearance
