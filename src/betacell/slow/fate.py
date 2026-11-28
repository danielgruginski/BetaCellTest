"""Cell fate: identity, BCL-2-family priming, death hazard, replication, adaptation target and cell number
(SPEC 4.3.3-4.3.4, equations S12-S17).

* Identity (S12): a stress score drives reversible dedifferentiation; ``Id`` multiplies the number of secreting
  cells, not the per-cell rate.
* Priming (S13): BH3-only activators (BIM, PUMA) scaled by the stress inputs, over the guardians (MCL1, BCL2,
  BCL-XL) - separate terms, so each family member is its own gene handle. MCL1 is short-lived and
  translation-dependent: its share scales with attenuation (PERK protects the ER but lowers the guardian).
* Hazard (S14): baseline + Hill function (n = ``n_P``) of the priming ratio with a class-specific half-point
  ``K_P,k = K_P exp(sigma_het z_k)`` + immune killing.
* Replication (S15): balanced against the reference hazard per class (``rho_norm``); only the workload-inducible
  part declines with age; PERK-dependent; suppressed by CHOP.
* Adaptation (S16): target of the additive shift ``gamma`` of the metabolic signal, sensing OXIDATIVE flux.
* Number (S17): exact integral of ``dB/dt = (rho - h) B`` over one step with births and deaths booked separately.

Rates are per day; states dimensionless; age in years. Shapes: parameters ``(N, 1)``, states and daily means
``(N, K)``, environment ``(N, 1)``, class nodes ``z`` ``(K,)``. Elementwise numpy; reference constants are
explicit arguments.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .er import ParamColumns, hill, positive_part

__all__ = [
    "identity_stress", "identity_rates", "activators", "guardians", "priming",
    "class_half_point", "stress_hazard", "immune_hazard", "hazard",
    "workload_gain", "replication_capacity", "replication", "gamma_target", "number_update",
]


# ---------------------------------------------------------------------------------------------------------------------
# (S12) identity
# ---------------------------------------------------------------------------------------------------------------------
def identity_stress(X: ArrayLike, U_bar: ArrayLike, J_bar: ArrayLike, cyt: ArrayLike, p: ParamColumns,
                    J_set: ArrayLike) -> np.ndarray:
    """(S12) Identity stress ``S_id = w_iX (X - 1)_+ + w_iU (Ubar - 1)_+ + w_iG (Jbar/(k_ok J_set) - 1)_+ + w_iC cyt``.

    Oxidative damage, ER burden, GLYCOLYTIC flux above ``k_ok`` times the set-point flux (glucotoxicity is
    flux-driven, decision 5) and cytokines. 0 at reference.
    """
    return (p["slow.w_iX"] * positive_part(np.asarray(X) - 1.0)
            + p["slow.w_iU"] * positive_part(np.asarray(U_bar) - 1.0)
            + p["slow.w_iG"] * positive_part(np.asarray(J_bar) / (p["slow.k_ok"] * J_set) - 1.0)
            + p["slow.w_iC"] * cyt)


def identity_rates(S_id: ArrayLike, p: ParamColumns) -> tuple[np.ndarray, np.ndarray]:
    """(S12) Rates ``(r, d)`` per day of ``dId/dt = r (1 - Id) - d Id``.

    ``r = k_re redif`` (redifferentiation, ``(N, 1)``) and ``d = k_de id_frag hill(S_id, K_id, q_id)``
    (dedifferentiation). Relaxation form: ``Id_inf = r/(r + d)`` with rate ``r + d``; ``k_de/k_re`` caps
    dedifferentiation (60% at the defaults).
    """
    r = p["slow.k_re"] * p["slow.redif"]
    d = p["slow.k_de"] * p["slow.id_frag"] * hill(S_id, p["slow.K_id"], p["slow.q_id"])
    return r, d


# ---------------------------------------------------------------------------------------------------------------------
# (S13) priming
# ---------------------------------------------------------------------------------------------------------------------
def activators(CHOP_bar: ArrayLike, R_bar: ArrayLike, TX: ArrayLike, X: ArrayLike, c_bar: ArrayLike,
               cyt: ArrayLike, O_excess: ArrayLike, p: ParamColumns, c_ref: ArrayLike) -> np.ndarray:
    """(S13) BH3-only activator load ``Act``.

    ``Act = (b_bim bim + (1 - b_bim) puma) [w_C CHOPbar + w_J Rbar + w_T (TX - 1)_+ + w_dam (X - 1)_+
    + w_Ca calp (cbar/c_ref - c_tox)_+ + w_cy cyt_sens cyt + w_O O~]``: BIM and PUMA dosage times the stress
    inputs (terminal UPR, IRE1 / JNK, TXNIP, oxidative damage, Ca overload through calpain, cytokines, IAPP).
    ``c_bar`` and ``c_ref`` are mean cytosolic Ca in uM; the Ca term is 0 in any normoglycaemic state.
    """
    bh3 = p["slow.b_bim"] * p["slow.bim"] + (1.0 - p["slow.b_bim"]) * p["slow.puma"]
    stress = (p["slow.w_C"] * CHOP_bar + p["slow.w_J"] * R_bar
              + p["slow.w_T"] * positive_part(np.asarray(TX) - 1.0)
              + p["slow.w_dam"] * positive_part(np.asarray(X) - 1.0)
              + p["slow.w_Ca"] * p["slow.calp"] * positive_part(np.asarray(c_bar) / c_ref - p["slow.c_tox"])
              + p["slow.w_cy"] * p["slow.cyt_sens"] * cyt
              + p["slow.w_O"] * O_excess)
    return bh3 * stress


def guardians(att_bar: ArrayLike, p: ParamColumns, att_ref: ArrayLike) -> np.ndarray:
    """(S13) Anti-apoptotic guard ``Guard = g_M mcl1 min(attbar/att_ref, att_cap) + g_2 bcl2 + g_X bclxl``.

    The MCL1 share follows translation (attenuation relative to reference, capped at ``att_cap`` so unattenuated
    translation cannot raise it without bound); BCL2 and BCL-XL are constitutive. 1 at reference.
    """
    mcl1 = p["slow.g_M"] * p["slow.mcl1"] * np.minimum(np.asarray(att_bar) / att_ref, p["slow.att_cap"])
    return mcl1 + p["slow.g_2"] * p["slow.bcl2"] + p["slow.g_X"] * p["slow.bclxl"]


def priming(CHOP_bar: ArrayLike, R_bar: ArrayLike, TX: ArrayLike, X: ArrayLike, c_bar: ArrayLike,
            att_bar: ArrayLike, cyt: ArrayLike, O_excess: ArrayLike, p: ParamColumns, c_ref: ArrayLike,
            att_ref: ArrayLike) -> np.ndarray:
    """(S13) Priming ratio ``Prime = bax Act / Guard`` (:func:`activators`, :func:`guardians`).

    ``Prime_ref = (w_C CHOP_ref + w_J R_ref)/(g_M + g_2 + g_X)`` at reference (0.102 at the defaults).
    """
    act = activators(CHOP_bar, R_bar, TX, X, c_bar, cyt, O_excess, p, c_ref)
    return p["slow.bax"] * act / guardians(att_bar, p, att_ref)


# ---------------------------------------------------------------------------------------------------------------------
# (S14) hazard
# ---------------------------------------------------------------------------------------------------------------------
def class_half_point(p: ParamColumns, z: ArrayLike) -> np.ndarray:
    """Hazard half-point per class, ``K_P,k = K_P exp(sigma_het z_k)``, ``(N, K)`` (SPEC 4.8)."""
    return p["slow.K_P"] * np.exp(p["slow.sigma_het"] * np.asarray(z, dtype=np.float64))


def stress_hazard(Prime: ArrayLike, p: ParamColumns, z: ArrayLike) -> np.ndarray:
    """(S14) Stress-induced hazard ``exec h_max hill(Prime, K_P,k, n_P)``, 1/day.

    ``exec`` scales execution downstream of MOMP. Hours mode evaluates it at the lagged priming ``Peff``.
    """
    return p["slow.exec"] * p["slow.h_max"] * hill(Prime, class_half_point(p, z), p["slow.n_P"])


def immune_hazard(U_bar: ArrayLike, E: ArrayLike, p: ParamColumns) -> np.ndarray:
    """(S14) Immune killing ``h_imm = kap_imm vis E (1 + v_U (Ubar - 1)_+)``, 1/day.

    ``E`` is the prescribed autoimmune pressure; ER stress raises the visibility of the cell.
    """
    return p["slow.kap_imm"] * p["slow.vis"] * E * (1.0 + p["slow.v_U"] * positive_part(np.asarray(U_bar) - 1.0))


def hazard(Prime: ArrayLike, U_bar: ArrayLike, E: ArrayLike, p: ParamColumns, z: ArrayLike) -> np.ndarray:
    """(S14) Death hazard ``h = h0 + exec h_max hill(Prime, K_P,k, n_P) + h_imm``, 1/day, ``(N, K)``."""
    return p["slow.h0"] + stress_hazard(Prime, p, z) + immune_hazard(U_bar, E, p)


# ---------------------------------------------------------------------------------------------------------------------
# (S15) replication
# ---------------------------------------------------------------------------------------------------------------------
def workload_gain(W: ArrayLike, p: ParamColumns) -> np.ndarray:
    """(S15) Inducible replication drive ``gW = max((hill(W, K_W, 4) - hill(1, K_W, 4))/(1 - hill(1, K_W, 4)), 0)``.

    0 at and below the reference workload ``W = 1`` (no restoring term below it), rising to 1 at high workload.
    """
    base = hill(1.0, p["slow.K_W"], 4.0)
    return np.maximum((hill(W, p["slow.K_W"], 4.0) - base) / (1.0 - base), 0.0)


def replication_capacity(age: ArrayLike, p: ParamColumns) -> np.ndarray:
    """(S15) Age decline of the inducible part, ``cap = c_inf + (1 - c_inf) exp(-(age - age_ref)_+/tau_age)``.

    ``age`` in years, broadcastable against ``(N, 1)`` (pass ``st.age[:, None]``).
    """
    c_inf = p["slow.c_inf"]
    decline = np.exp(-positive_part(np.asarray(age, dtype=np.float64) - p["slow.age_ref"]) / p["slow.tau_age"])
    return c_inf + (1.0 - c_inf) * decline


def replication(W: ArrayLike, CHOP_bar: ArrayLike, age: ArrayLike, p: ParamColumns, rho_norm: ArrayLike,
                CHOP_ref: ArrayLike) -> np.ndarray:
    """(S15) Replication rate, 1/day:
    ``rho = rho_norm,k rho0 rep prep [(1 - CHOPbar)_+/(1 - CHOP_ref)] (1 + cap (F_rho - 1) gW)``.

    ``rho_norm,k rho0`` equals the reference hazard of the class (baseline turnover is balanced at every age);
    ``prep = 1 - p_rep (1 - min(perk, 1))^2`` is the PERK dependence; CHOP suppresses replication; the workload
    term at most multiplies it by ``F_rho`` (:func:`workload_gain`, :func:`replication_capacity`).
    """
    prep = 1.0 - p["slow.p_rep"] * (1.0 - np.minimum(p["slow.perk"], 1.0)) ** 2
    chop_brake = positive_part(1.0 - np.asarray(CHOP_bar)) / (1.0 - CHOP_ref)
    inducible = 1.0 + replication_capacity(age, p) * (p["slow.F_rho"] - 1.0) * workload_gain(W, p)
    return rho_norm * p["slow.rho0"] * p["slow.rep"] * prep * chop_brake * inducible


# ---------------------------------------------------------------------------------------------------------------------
# (S16) adaptation target, (S17) number
# ---------------------------------------------------------------------------------------------------------------------
def gamma_target(J_raw_bar: ArrayLike, p: ParamColumns, J_set: ArrayLike) -> np.ndarray:
    """(S16) Target of the adaptation, ``gam_inf = gam_max tanh((J_raw_bar - J_set)/J_w)``.

    An integral-like controller with limited authority ``gam_max``: it pins the daily mean OXIDATIVE flux to
    ``J_set``. ``gamma`` relaxes to it with ``slow.tau_g``; the kernel takes that step linearly implicitly
    (SPEC 4.7 step 3).
    """
    return p["slow.gam_max"] * np.tanh((np.asarray(J_raw_bar) - J_set) / p["slow.J_w"])


def number_update(B: ArrayLike, D_cum: ArrayLike, births: ArrayLike, rho: ArrayLike, h: ArrayLike, dt: float,
                  p: ParamColumns) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(S17) Exact step of ``dB/dt = (rho - h) B``, ``dD_cum/dt = h B`` over ``dt`` days at constant rates.

    With ``g = rho - h`` and ``phi = expm1(g dt)/g`` (``phi = dt`` where ``|g dt| < num.g_small``)::

        D_cum <- D_cum + h B phi ;   births <- births + rho B phi ;   B <- B + g B phi   (= B exp(g dt))

    Returns the new ``(B, D_cum, births)``. The bookkeeping identity ``B = B(0) + births - D_cum`` then holds to
    rounding (SPEC 4.7 step 4, Appendix B.1 item 5; test N11).
    """
    B = np.asarray(B, dtype=np.float64)
    g = np.asarray(rho, dtype=np.float64) - h
    small = np.abs(g * dt) < p["num.g_small"]
    phi = np.where(small, dt, np.expm1(dt * g) / np.where(small, 1.0, g))
    return B + g * B * phi, D_cum + h * B * phi, births + rho * B * phi
