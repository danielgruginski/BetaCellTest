"""ER proinsulin balance and the unfolded-protein response (SPEC 4.3.1, equations S1-S5 and S7).

One scalar burden ``U`` of unfolded / misfolded proinsulin (1 at the reference individual) is set by a load /
capacity balance with PERK-dependent translational attenuation (S3). Its static outputs on the day scale are IRE1
hyperactivation ``R``, the terminal output ``CHOP``, ER-exit congestion ``phix`` (S4, S5) and the target ``Bp_inf``
of the adaptive chaperone pool (S7)::

    Tr, c_er (fast)  ->  J0 (S1), Phi (S2)  ->  U, att (S3)  ->  R, CHOP (S4), phix, folded yield (S5), Bp_inf (S7)

The balance is evaluated PER OPERATING POINT (fasting, fed); :mod:`betacell.slow.cell` takes the daily means.
Hours mode (SPEC 4.3.6) integrates ``U`` and the signalling variables instead and reuses the same terms
(:func:`burden_inputs`, :func:`attenuation`, :func:`upr_outputs` with ``A4``, :func:`bp_from_activation`).

Units: everything here is dimensionless (states normalised to 1 at the reference individual) except ER Ca in uM.
Shapes (SPEC 3.3): parameters ``(N, 1)``; states ``(N, K)``; per-point quantities ``(2, N, K)`` or ``(N, K)``.
All functions are elementwise numpy without a Python branch on values.

Reference constants (``T_ref``, ``phiCa_ref``, ``kap`` ...) are explicit arguments, so the same functions serve
``engine.reference.calibrate_reference`` (which is computing them) and ``cell_algebra`` (which reads them from a
:class:`~betacell.types.Reference`). This module imports only numpy.
"""
from __future__ import annotations

from typing import NamedTuple, Protocol

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "ParamColumns", "SharedColumns", "hill", "positive_part",
    "synthesis_load", "clearance_capacity", "burden_inputs", "perk_output", "attenuation",
    "ErBalance", "er_balance", "atf6_signal", "UprOutputs", "upr_outputs", "folded_yield",
    "induction_strength", "chaperone_activation", "bp_from_activation", "bp_target",
]


# ---------------------------------------------------------------------------------------------------------------------
# parameter access and helper functions of SPEC section 4
# ---------------------------------------------------------------------------------------------------------------------
class ParamColumns(Protocol):
    """What the slow-layer equations need from a parameter set: ``p["slow.x"]`` -> float64 column ``(N, 1)``.

    A :class:`~betacell.params.ParamSet` satisfies it; so does :class:`SharedColumns`.
    """

    def __getitem__(self, name: str) -> np.ndarray: ...


class SharedColumns:
    """View of a ``ParamSet`` for the hot path: a column stored once for all rows is handed out as ``(1, 1)``.

    ``ParamSet.__getitem__`` returns such a column as a zero-stride ``(N, 1)`` broadcast view, and arithmetic on it
    loops over ``N`` identical values. One row of it gives numpy a scalar operand: the same values and bitwise
    the same results per row, with less work per call.
    """

    __slots__ = ("_p",)

    def __init__(self, p: ParamColumns) -> None:
        self._p = p

    def __getitem__(self, name: str) -> np.ndarray:
        col = self._p[name]
        return col[:1] if col.strides[0] == 0 else col


def hill(x: ArrayLike, K: ArrayLike, n: ArrayLike) -> np.ndarray:
    """``hill(x, K, n) = x_+^n / (K^n + x_+^n)`` with ``x_+ = max(x, 0)`` (SPEC 4, helper functions)."""
    xn = np.power(np.maximum(x, 0.0), n)
    return xn / (np.power(K, n) + xn)


def positive_part(x: ArrayLike) -> np.ndarray:
    """``(x)_+ = max(x, 0)`` (SPEC 4, helper functions)."""
    return np.maximum(x, 0.0)


# ---------------------------------------------------------------------------------------------------------------------
# (S1)-(S3) load, capacity, balance
# ---------------------------------------------------------------------------------------------------------------------
def synthesis_load(Tr: ArrayLike, p: ParamColumns, T_ref: ArrayLike) -> np.ndarray:
    """(S1) Unattenuated proinsulin synthesis ``J0 = f_ins Tr / T_ref`` at one operating point.

    ``Tr`` is the translation drive of Tier R (R11) and ``T_ref`` its daily mean at reference, so the daily mean of
    ``J0`` is 1 for the reference individual. ``slow.f_ins`` is the insulin gene output (gene handle).
    """
    return p["slow.f_ins"] * np.asarray(Tr, dtype=np.float64) / T_ref


def clearance_capacity(c_er: ArrayLike, Bp: ArrayLike, X: ArrayLike, p: ParamColumns,
                       phiCa_ref: ArrayLike) -> np.ndarray:
    """(S2) Clearance capacity ``Phi = Bp [w_f fold phiCa phiX + (1 - w_f)((1 - w_aut) erad + w_aut aut)]``.

    Productive folding (share ``w_f``) needs ER Ca, ``phiCa = hill(c_er, K_f, h_f)/phiCa_ref`` (``c_er`` in uM),
    and is impaired by oxidative damage, ``phiX = 1/(1 + k_fX (X - 1)_+)``; disposal is ERAD plus autophagy. Both
    scale with the adaptive chaperone pool ``Bp``. ``Phi`` is 1 on the daily mean at reference.
    """
    phiCa = hill(c_er, p["slow.K_f"], p["slow.h_f"]) / phiCa_ref
    phiX = 1.0 / (1.0 + p["slow.k_fX"] * positive_part(np.asarray(X, dtype=np.float64) - 1.0))
    w_f, w_aut = p["slow.w_f"], p["slow.w_aut"]
    disposal = (1.0 - w_aut) * p["slow.erad"] + w_aut * p["slow.aut"]
    return Bp * (w_f * p["slow.fold"] * phiCa * phiX + (1.0 - w_f) * disposal)


def burden_inputs(J0: ArrayLike, FFA: ArrayLike, p: ParamColumns) -> tuple[np.ndarray, np.ndarray]:
    """(S3) Burden production ``(S_tr, S_x)``: translation-coupled and external.

    ``S_tr = J0 f_mis (1 + k_mut m_frac)`` is the misfolding flux that scales with synthesis (and is therefore
    reduced by attenuation); ``m_frac`` is the dominant-mutant share of proinsulin. ``S_x = S_ext + k_lipo FFA``
    is the chemical and lipotoxic input, which attenuation cannot reduce.
    """
    S_tr = J0 * p["slow.f_mis"] * (1.0 + p["slow.k_mut"] * p["slow.m_frac"])
    S_x = p["slow.S_ext"] + p["slow.k_lipo"] * FFA
    return S_tr, S_x


def perk_output(p: ParamColumns) -> np.ndarray:
    """PERK output ``max(slow.perk, num.perk_floor)`` as it enters the balance (S3: "perk floored at 1e-6")."""
    return np.maximum(p["slow.perk"], p["num.perk_floor"])


def attenuation(Ep: ArrayLike, p: ParamColumns) -> np.ndarray:
    """Translational attenuation ``att = 1/(1 + Ep/K_att)`` for an eIF2a-P level ``Ep`` (S3; SPEC 4.3.6).

    In days mode ``Ep`` is at quasi-steady state, ``Ep = perk U``; hours mode passes the dynamic ``Ep``.
    """
    return 1.0 / (1.0 + np.asarray(Ep, dtype=np.float64) / p["slow.K_att"])


class ErBalance(NamedTuple):
    """Solution of the ER balance (S3) at one operating point."""

    U: np.ndarray       #: unfolded-proinsulin burden; 1 on the daily mean at reference
    att: np.ndarray     #: translational attenuation ``1/(1 + U perk/K_att)``, in (0, 1]


def er_balance(J0: ArrayLike, Phi: ArrayLike, FFA: ArrayLike, p: ParamColumns, kap: ArrayLike) -> ErBalance:
    """(S3) Burden ``U`` and attenuation ``att`` from the load / capacity balance at one operating point.

    ``U`` is the positive root of ``kap Phi U = S_tr/(1 + U perk/K_att) + S_x`` (clearance = attenuated
    translation-coupled production + external input), i.e. of ``a U^2 + b U + c = 0`` with::

        a = kap Phi perk/K_att ,   b = kap Phi - S_x perk/K_att ,   c = -(S_tr + S_x)

    With ``a > 0`` and ``c <= 0`` the two roots have opposite signs, so the positive root is unique. It is
    evaluated in the cancellation-free form of the quadratic formula (``2|c|/(b + sqrt(disc))`` when ``b >= 0``,
    ``(-b + sqrt(disc))/(2a)`` otherwise), which is the root ``(-b + sqrt(b^2 - 4ac))/(2a)`` of the SPEC and stays
    accurate as ``perk -> 0`` (``a -> 0``, ``U -> (S_tr + S_x)/(kap Phi)``). ``perk`` is floored at
    ``num.perk_floor``.

    Parameters: ``J0`` from :func:`synthesis_load`, ``Phi`` from :func:`clearance_capacity`, ``FFA`` the lipid
    load in [0, 1], ``kap`` the reference constant that makes the daily mean of ``U`` equal 1 (SPEC 4.6 step 5).
    """
    S_tr, S_x = burden_inputs(J0, FFA, p)
    pe = perk_output(p) / p["slow.K_att"]
    cap = kap * np.asarray(Phi, dtype=np.float64)
    a = cap * pe
    b = cap - S_x * pe
    c = -(S_tr + S_x)
    root = np.sqrt(b * b - 4.0 * a * c)
    with np.errstate(divide="ignore", invalid="ignore"):     # only in the branch that np.where discards
        U = np.where(b >= 0.0, -2.0 * c / (b + root), (root - b) / (2.0 * a))
    return ErBalance(U=U, att=1.0 / (1.0 + U * pe))


# ---------------------------------------------------------------------------------------------------------------------
# (S4)-(S5) UPR outputs and proinsulin yield
# ---------------------------------------------------------------------------------------------------------------------
def atf6_signal(p: ParamColumns) -> np.ndarray:
    """(S4) ATF6 signalling strength ``a6sig = atf6 (1 + k_W (1 - min(wfs1, 1)))``, ``(N, 1)``.

    WFS1 loss disinhibits ATF6; ``slow.k_W`` is the gain at complete loss (not the workload half-point
    ``slow.K_W``). 1 in the wild type.
    """
    return p["slow.atf6"] * (1.0 + p["slow.k_W"] * (1.0 - np.minimum(p["slow.wfs1"], 1.0)))


class UprOutputs(NamedTuple):
    """Static outputs of the unfolded-protein response for a burden ``U`` (S4, S5)."""

    R: np.ndarray       #: IRE1 hyperactivation (RIDD, JNK) ``ire1 hill(U, K_R, 4)``
    CHOP: np.ndarray    #: terminal UPR output ``chop hill(drive, K_c, n_c)``
    phix: np.ndarray    #: ER-exit factor ``export (1 + K_x^-2)/(1 + (U/K_x)^2)``; ``export`` at ``U = 1``


def upr_outputs(U: ArrayLike, p: ParamColumns, *, A4: ArrayLike | None = None) -> UprOutputs:
    """(S4)-(S5) IRE1 hyperactivation, CHOP and ER-exit congestion for a burden ``U``.

    The CHOP drive is ``U [(1 - a_6) perk + a_6 a6sig]``: the PERK arm (through ATF4) plus the ATF6 share. Days
    mode has ATF4 at quasi-steady state (``A4 = perk U``, the default). Hours mode passes the dynamic ``A4`` and
    the drive becomes ``(1 - a_6) A4 + a_6 a6sig U`` (SPEC 4.3.6); the returned ``R`` and ``CHOP`` are then the
    relaxation targets of the dynamic variables.
    """
    U = np.asarray(U, dtype=np.float64)
    a_6 = p["slow.a_6"]
    if A4 is None:
        drive = U * ((1.0 - a_6) * p["slow.perk"] + a_6 * atf6_signal(p))
    else:
        drive = (1.0 - a_6) * np.asarray(A4, dtype=np.float64) + a_6 * atf6_signal(p) * U
    R = p["slow.ire1"] * hill(U, p["slow.K_R"], 4.0)
    CHOP = p["slow.chop"] * hill(drive, p["slow.K_c"], p["slow.n_c"])
    K_x = p["slow.K_x"]
    phix = p["slow.export"] * (1.0 + K_x ** -2.0) / (1.0 + (U / K_x) ** 2)
    return UprOutputs(R=R, CHOP=CHOP, phix=phix)


def folded_yield(J0: ArrayLike, att: ArrayLike, R: ArrayLike, phix: ArrayLike, p: ParamColumns) -> np.ndarray:
    """(S5) Folded proinsulin delivered to granules at one operating point, BEFORE normalisation by ``Jsyn_ref``:
    ``J0 (1 - m_frac) att (1 - rho_ridd R) phix``.

    Synthesis, minus the dominant-mutant share, times attenuation, times the mRNA left by RIDD, times ER exit.
    ``Jsyn`` of the SPEC is the daily mean of this divided by its reference value ``Jsyn_ref``.
    """
    return J0 * (1.0 - p["slow.m_frac"]) * att * (1.0 - p["slow.rho_ridd"] * R) * phix


# ---------------------------------------------------------------------------------------------------------------------
# (S7) adaptive chaperone induction
# ---------------------------------------------------------------------------------------------------------------------
def induction_strength(p: ParamColumns) -> np.ndarray:
    """(S7) Adaptive induction strength ``ind = i_X xbp1 ire1 + i_6 a6sig + i_4 min(perk, 1)``, ``(N, 1)``.

    The XBP1, ATF6 and ATF4 shares of BiP induction (Diedrichs ratios); 1 in the wild type. The ATF4 share makes
    part of the adaptive response PERK-dependent.
    """
    return (p["slow.i_X"] * p["slow.xbp1"] * p["slow.ire1"] + p["slow.i_6"] * atf6_signal(p)
            + p["slow.i_4"] * np.minimum(p["slow.perk"], 1.0))


def chaperone_activation(u: ArrayLike, p: ParamColumns) -> np.ndarray:
    """(S7) Activation of the adaptive arm ``A(u) = u^2/(K_A^2 + u^2)`` for a burden ``u >= 0``."""
    u2 = np.square(np.asarray(u, dtype=np.float64))
    return u2 / (p["slow.K_A"] ** 2 + u2)


def bp_from_activation(x: ArrayLike, p: ParamColumns) -> np.ndarray:
    """(S7) Chaperone target ``bip [1 + beta_B ind (x - A(1))]`` for an activation level ``x``.

    Days mode uses ``x = A(Ubar)`` (:func:`bp_target`); hours mode passes its dynamic variable ``x`` and the
    result is the target of the BiP message ``b`` (SPEC 4.3.6).
    """
    return p["slow.bip"] * (1.0 + p["slow.beta_B"] * induction_strength(p)
                            * (np.asarray(x, dtype=np.float64) - chaperone_activation(1.0, p)))


def bp_target(U_bar: ArrayLike, p: ParamColumns) -> np.ndarray:
    """(S7) Target of the chaperone pool, ``Bp_inf = bip [1 + beta_B ind (A(Ubar) - A(1))]``.

    ``U_bar`` is the DAILY MEAN burden; ``Bp`` relaxes to this target with ``slow.tau_B`` (days). 1 at reference;
    at most ``bip (1 + beta_B (1 - A(1)))`` (3.4 at the defaults).
    """
    return bp_from_activation(chaperone_activation(U_bar, p), p)
