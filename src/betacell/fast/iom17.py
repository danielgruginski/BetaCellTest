"""Tier F: the reference ODE model of the fast layer (SPEC 4.2).

The Integrated Oscillator Model 1.7 with the Chen 2008 granule pools, transcribed from the author file "IOM 1.7 +
Chen secretion" (Fletcher, Marinelli, Bertram, Satin, Sherman 2022), 17 states::

    V, n, c, c_er, c_md, ADP, F6P, FBP, af, N6, N5, N1, N2, N3, N4, NF, NR

Units (SPEC 3.1): time ms; V mV; conductances pS; currents fA; capacitance fF; Ca, nucleotides, F6P, FBP uM;
glucose mM; pool rate constants per second (multiplied by ``1 / MS_PER_S``). Every constant is read from the
``fastF.`` namespace of the registry, whose defaults are the file's values.

Switchable additions (all ``ASSUMED``, off or neutral by default; SPEC 4.2): the transport / G6PC2 / HK front end of
(R1)-(R2) at quasi-steady state (``fastF.transport_on``), the glucokinase multiplier ``fastF.x_GK``, mitochondrial
competence ``fastF.chi``, a background K conductance ``fastF.g_bg``, multipliers on any constant (``mods``) and the
named parameter set ``secretion="gsis"`` (``r3_bas = 0``, ``r20 = 0.006``, the Chen 2008 original values).

What Tier F is for: dynamic acceptance tests, the Ca sub-maps of Tier R and the sign-concordance audit. It is never
run inside a screen, and it is not the model of record (that is Tier R, ``fast/reduced.py``).

Known limitations of the published model (SPEC 4.2 points 1-5, Appendix B.7; properties of the published parameter
set, not transcription errors):

* **No continuous spiking.** The plateau fraction saturates at 0.33 from 15 mM upwards (slow glycolytic bursts,
  period 226-248 s); continuous activity at high glucose (F05) cannot be reached without re-tuning the published
  electrical and glycolytic constants. Tier R and Tier F disagree in magnitude above about 11 mM.
* **F6P is unbounded above about 13 mM.** Glucokinase flux exceeds the maximal attainable PFK flux, F6P grows
  without limit and the flux identity ``<J_PDH> = 2 J_GK`` fails (0.97 / 0.94 / 0.89 / 0.84 at 15 / 16.7 / 20 /
  25 mM). Electrical activity, Ca and secretion stay bounded, so short high-glucose protocols still run, but Tier F
  is not a steady-state reference above ``num.tierF_G_steady_max`` (13 mM); protocols above it should last at most
  ``num.tierF_step_max_min`` (40 min) and F6P is excluded from the range check there.
* **A window of activity at 4 mM** (two bursts per 30 min) between sub-threshold oscillations at 3-3.5 mM and a
  silent steady state at 4.5-5.5 mM: the plateau fraction is not monotone in glucose. The threshold is therefore
  "the lowest glucose above which PF stays above 0.05 at every higher tested level" (:func:`activity_threshold`).
* **K(ATP) scale and dynamic range**: about 0.21 nS at zero glucose, falling by only a few per cent to threshold;
  ATP/ADP is nearly flat (1.96-2.11) across glucose. Stimulated / basal secretion is only about 2.6.
* **Sustained depolarisation is not bounded in Ca** (measured while building this module, not part of Appendix
  B): with ``K_o = 30 mM`` at 3 mM glucose the published set settles at -19.5 mV, where Ca entry exceeds the
  maximal PMCA rate, so cytosolic Ca rises without limit (0.5 uM within 1 min, tens of uM after 3 min). KCl
  protocols (F22) are meaningful for the first minute at most; :func:`check_ranges` takes an upper Ca bound through
  ``ranges``.

Numerics (SPEC 4.2, B.2): LSODA with ``rtol = 1e-6``, ``atol = 1e-9``, ``max_step = 200 ms``. The integration
drives ``scipy.integrate.LSODA`` step by step - the solver ``solve_ivp(method="LSODA")`` drives, with bitwise the
same steps - so that only the requested part of a trajectory has to be stored and every step can be guarded.
The right-hand side is scalar ``math`` code on Python floats (numpy scalars are several times slower): about
1.7 us per call, 2.5-4 million calls and 15-20 s per 80 simulated minutes of bursting, about 1 s when silent
(one core). Runs are deterministic: the same protocol gives bitwise the same trajectory in any process.
"""
from __future__ import annotations

import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy.integrate import LSODA

from ..params import ParamSet
from ..units import MS_PER_MIN, MS_PER_S, S_PER_MIN
from .protocols import Clamp, Protocol, Segment

__all__ = ["STATE_NAMES", "PARAM_NAMES", "FRONT_END_NAMES", "SECRETION_SETS", "TierFError", "TierFResult",
           "initial_state", "tier_f_constants", "nucleotides", "katp_open_fraction", "iom17_rhs", "algebraic",
           "simulate_tier_f", "summarize", "check_ranges", "dose_response", "activity_threshold"]

#: State order of the model (SPEC 4.2).
STATE_NAMES: tuple[str, ...] = ("V", "n", "c", "c_er", "c_md", "ADP", "F6P", "FBP", "af",
                                "N6", "N5", "N1", "N2", "N3", "N4", "NF", "NR")
_INDEX = {name: i for i, name in enumerate(STATE_NAMES)}

#: Constants of the equations, registered as ``fastF.<name>``.
PARAM_NAMES: tuple[str, ...] = (
    "v_GK", "K_GK", "n_GK", "x_GK", "transport_on",                                         # glucokinase, front end
    "K1", "K2", "K3", "K4", "f_amp", "f_atp", "f_fbp", "f_bt", "f_mt", "k_PFK", "v_PFK",     # PFK
    "v_PDH", "K_CaPDH", "k_cam", "k_F6P",                                                    # lower glycolysis, PDH
    "k_y", "r", "chi", "v_h", "v_hb", "A_tot", "tau_a",                                      # adenine nucleotides
    "g_Ca", "V_Ca", "v_m", "s_m", "g_K", "v_n", "s_n", "tau_n", "g_KCa", "k_d",              # Ca, K, K(Ca)
    "gbar_KATP", "k_tt", "k_dd", "k_td", "f_MgADP", "f_ADP3", "f_ATP4", "o_a", "o_b",        # K(ATP)
    "g_bg", "K_o", "K_in", "RT_F", "C_m",                                                    # background K, V_K
    "alpha", "nu_PMCA", "K_PMCA", "nu_SERCA", "K_SERCA", "p_leak", "v_md", "B_md", "f_ca", "sigma_er",   # Ca
    "k_af", "tau_af", "v_af", "K_p", "r3_bas", "r30", "r20",                                 # resupply, priming
    "k_p1", "k_m1", "r1", "r_m1", "r_m2", "r_m3", "u1", "u2", "u3", "ins_per_granule",       # Chen pools
)

#: Constants of the optional transport front end (R1)-(R2), shared with Tier R, under their registry names.
FRONT_END_NAMES: tuple[str, ...] = ("fast.K_glut", "fast.V_glut", "fast.phi_G6PC2", "fast.phi_ref", "fast.v_HK",
                                    "fast.K_HK", "num.glut_bisect")

#: Named secretion parameter sets (SPEC 4.2): constant -> registry name of its replacement value.
SECRETION_SETS: dict[str, dict[str, str]] = {
    "published": {},
    "gsis": {"r3_bas": "fastF.gsis_r3_bas", "r20": "fastF.gsis_r20"},
}

# constants that divide, take a logarithm or scale time: must be strictly positive
_POSITIVE = frozenset({"K_GK", "n_GK", "K1", "K2", "K3", "K4", "f_amp", "f_atp", "f_fbp", "f_bt", "f_mt", "K_CaPDH",
                       "A_tot", "tau_a", "s_m", "s_n", "tau_n", "k_d", "k_tt", "k_dd", "k_td", "K_o", "K_in",
                       "RT_F", "C_m", "K_PMCA", "K_SERCA", "v_md", "k_af", "tau_af", "K_p", "fast.K_glut",
                       "fast.V_glut", "fast.K_HK"})
# constants that may have either sign (potentials, the basal exponent of ATP production)
_SIGNED = frozenset({"V_Ca", "v_m", "v_n", "r"})
_DERIVED = ("G", "G_i", "J_GK", "V_K")
_NON_VOLTAGE = slice(1, None)


class TierFError(RuntimeError):
    """A Tier F simulation could not be set up or did not finish (bad constants, solver failure, non-finite
    state)."""


# ---------------------------------------------------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------------------------------------------------
def _scalar(pF: ParamSet, name: str) -> float:
    try:
        return pF.scalar(name)
    except ValueError as err:
        raise TierFError(f"Tier F simulates one cell: {err}; pass one row (pF.take([i]))") from None


def initial_state(pF: ParamSet) -> np.ndarray:
    """Initial conditions of the author file, ``(17,)`` in the order of :data:`STATE_NAMES` (``fastF.ic_*``;
    ``c_md(0) = 0.1`` is ``ASSUMED``, the file gives none)."""
    return np.array([_scalar(pF, f"fastF.ic_{name}") for name in STATE_NAMES], dtype=np.float64)


def _key(name: str, known: Mapping[str, float]) -> str:
    """Key of the constants mapping for a short (``g_Ca``) or registry (``fastF.g_Ca``, ``fast.V_glut``) name."""
    key = name[len("fastF."):] if name.startswith("fastF.") else name
    if key not in known or key in _DERIVED:
        raise TierFError(f"{name!r} is not a Tier F constant")
    return key


def _front_end(k: Mapping[str, float], G: float) -> tuple[float, float]:
    """Intracellular glucose and glucokinase flux: ``(G_i, J_GK)``.

    Published model: ``G_i = G`` and ``J_GK = x_GK v_GK hill(G, K_GK, n_GK)``. With ``transport_on`` the front end
    of SPEC 4.1 (R1)-(R2) is evaluated at quasi-steady state: ``G_i`` is the root of the transporter balance,
    found by ``num.glut_bisect`` bisection steps on the inside occupancy ``a = G_i/(K_glut + G_i)`` in
    ``[0, G/(K_glut + G)]`` (the residual is increasing in ``a``), and the bracket of (R2) (G6PC2 futile cycle,
    low-Km hexokinase) replaces the Hill term.
    """
    K_GK, n_GK, scale = k["K_GK"], k["n_GK"], k["x_GK"] * k["v_GK"]

    def hill(g: float) -> float:
        gn = g ** n_GK
        return gn / (gn + K_GK ** n_GK)

    if not k["transport_on"]:
        return G, scale * hill(G)
    K_glut, V_glut = k["fast.K_glut"], k["fast.V_glut"]
    futile = (1.0 - k["fast.phi_G6PC2"]) / (1.0 - k["fast.phi_ref"])

    def bracket(g: float) -> float:
        return futile * hill(g) + k["fast.v_HK"] * g / (k["fast.K_HK"] + g)

    occupancy = G / (K_glut + G)
    lo, hi = 0.0, occupancy
    for _ in range(int(k["num.glut_bisect"])):
        a = 0.5 * (lo + hi)
        if a + k["x_GK"] * bracket(K_glut * a / (1.0 - a)) / V_glut < occupancy:
            lo = a
        else:
            hi = a
    a = 0.5 * (lo + hi)
    G_i = K_glut * a / (1.0 - a)
    return G_i, scale * bracket(G_i)


def tier_f_constants(pF: ParamSet, glucose_mM: float, *, secretion: str = "published",
                     mods: Mapping[str, float] | None = None, clamps: Sequence[Clamp] = ()) -> dict[str, float]:
    """Resolved constants of one cell at one glucose level.

    Order of application: registry values of ``pF`` -> named ``secretion`` set -> ``mods`` (multipliers, keyed by
    the short or registry name of a constant, e.g. ``{"nu_SERCA": 0.5}``) -> ``clamps`` (``set_param`` /
    ``scale_param`` of a protocol segment). The result maps the short name of every ``fastF.`` constant (and the
    registry names of :data:`FRONT_END_NAMES`) to a float and adds the derived entries ``G`` (mM), ``G_i`` (mM),
    ``J_GK`` (uM/ms) and ``V_K`` (mV).
    """
    if secretion not in SECRETION_SETS:
        raise TierFError(f"secretion must be one of {sorted(SECRETION_SETS)}, got {secretion!r}")
    G = float(glucose_mM)
    if not (math.isfinite(G) and G >= 0.0):
        raise TierFError(f"glucose must be non-negative and finite, got {glucose_mM!r} mM")
    k = {name: _scalar(pF, f"fastF.{name}") for name in PARAM_NAMES}
    k.update({name: _scalar(pF, name) for name in FRONT_END_NAMES})
    for name, source in SECRETION_SETS[secretion].items():
        k[name] = _scalar(pF, source)
    for name, factor in (mods or {}).items():
        k[_key(name, k)] *= float(factor)
    for clamp in clamps:
        key = _key(clamp.name, k)
        k[key] = clamp.value if clamp.kind == "set_param" else k[key] * clamp.value
    for name, value in k.items():
        if not math.isfinite(value) or (name in _POSITIVE and value <= 0.0) or (name not in _SIGNED and value < 0.0):
            raise TierFError(f"Tier F constant {name} = {value!r} is outside its admissible range")
    k["G"] = G
    k["G_i"], k["J_GK"] = _front_end(k, G)
    k["V_K"] = k["RT_F"] * math.log(k["K_o"] / k["K_in"])
    return k


# ---------------------------------------------------------------------------------------------------------------------
# algebra (numpy, elementwise): the equations of SPEC 4.2 as written
# ---------------------------------------------------------------------------------------------------------------------
def nucleotides(ADP, k: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """``(ATP, AMP)`` in uM from ADP under the two conservation laws of the file (SPEC 4.2).

    ``ATP = 0.5 (A_tot - ADP + sqrt(max((A_tot - ADP)^2 - 4 ADP^2, 0)))`` and ``AMP = ADP^2 / ATP`` (adenylate
    kinase at equilibrium), so that ``ATP + ADP + AMP = A_tot`` exactly while the radicand is non-negative
    (``ADP <= A_tot / 3``).
    """
    ADP = np.asarray(ADP, dtype=np.float64)
    rest = k["A_tot"] - ADP
    ATP = 0.5 * (rest + np.sqrt(np.maximum(rest * rest - 4.0 * ADP * ADP, 0.0)))
    return ATP, ADP * ADP / ATP


def katp_open_fraction(ADP, k: Mapping[str, float]) -> np.ndarray:
    """Open fraction ``o_inf`` of the K(ATP) channel (SPEC 4.2); the conductance is ``gbar_KATP * o_inf``.

    ``o_inf = [o_a (1 + 2 MgADP/k_dd) + o_b (MgADP/k_dd)^2] / [(1 + MgADP/k_dd)^2 (1 + ADP3/k_td + ATP4/k_tt)]``
    with ``MgADP = f_MgADP ADP``, ``ADP3 = f_ADP3 ADP``, ``ATP4 = f_ATP4 ATP``.
    """
    ADP = np.asarray(ADP, dtype=np.float64)
    ATP, _ = nucleotides(ADP, k)
    x = k["f_MgADP"] * ADP / k["k_dd"]
    return ((k["o_a"] * (1.0 + 2.0 * x) + k["o_b"] * x * x)
            / ((1.0 + x) ** 2 * (1.0 + k["f_ADP3"] * ADP / k["k_td"] + k["f_ATP4"] * ATP / k["k_tt"])))


def algebraic(y, k: Mapping[str, float]) -> dict[str, np.ndarray]:
    """Algebraic quantities of SPEC 4.2 for states ``y`` of shape ``(17,)`` or ``(17, T)``.

    Returns ``ATP, AMP, J_GK, J_PFK, J_PDH, J_prod, J_hyd, o_inf, g_KATP, I_Ca, I_K, I_KCa, I_KATP, I_bg, J_PMCA,
    J_SERCA, J_leak, r3, r2, ISR``. This is the equation set in its printed form (PFK as the sum over the 16
    liganded states); :func:`iom17_rhs` is the same model arranged for speed.
    """
    y = np.asarray(y, dtype=np.float64)
    V, n, c, c_er, _c_md, ADP, F6P, FBP, af = y[:9]
    NR = y[_INDEX["NR"]]
    ATP, AMP = nucleotides(ADP, k)

    # PFK: w(a, b, g, d) over the 16 states; a = AMP, b = FBP, g = F6P, d = ATP bound
    ligand = (AMP / k["K1"], FBP / k["K2"], F6P * F6P / k["K3"], ATP * ATP / k["K4"])
    total = np.zeros_like(ADP)
    partial = np.zeros_like(ADP)      # F6P bound, not the fully active state (1, 1, 1, 0)
    for a in (0, 1):
        for b in (0, 1):
            for g in (0, 1):
                for d in (0, 1):
                    w = (ligand[0] ** a * ligand[1] ** b * ligand[2] ** g * ligand[3] ** d
                         / (k["f_amp"] ** (a * g) * k["f_mt"] ** (a * d) * k["f_fbp"] ** (b * g)
                            * k["f_bt"] ** (b * d) * k["f_atp"] ** (g * d)))
                    total = total + w
                    if (a, b, g, d) == (1, 1, 1, 0):
                        active = w
                    elif g:
                        partial = partial + w
    J_PFK = k["v_PFK"] * (active + k["k_PFK"] * partial) / total

    c_m = k["k_cam"] * c
    J_PDH = k["v_PDH"] * c_m / (c_m + k["K_CaPDH"]) * np.sqrt(np.maximum(FBP, 0.0))
    c2 = c * c
    J_PMCA = k["nu_PMCA"] * c2 / (c2 + k["K_PMCA"] ** 2)
    J_SERCA = k["nu_SERCA"] * c2 / (c2 + k["K_SERCA"] ** 2)
    J_leak = k["p_leak"] * (c_er - c)
    J_prod = k["chi"] * np.exp(k["r"] + k["k_y"] * J_PDH) * ADP
    J_hyd = (k["v_hb"] + k["v_h"] * (J_PMCA + J_SERCA / 2.0)) * ATP

    o_inf = katp_open_fraction(ADP, k)
    m_inf = 1.0 / (1.0 + np.exp((k["v_m"] - V) / k["s_m"]))
    q_inf = c ** 4 / (k["k_d"] ** 4 + c ** 4)
    driving = V - k["V_K"]
    ca_gate = c / (c + k["K_p"])
    return {
        "ATP": ATP, "AMP": AMP,
        "J_GK": np.full_like(ADP, k["J_GK"]), "J_PFK": J_PFK, "J_PDH": J_PDH, "J_prod": J_prod, "J_hyd": J_hyd,
        "o_inf": o_inf, "g_KATP": k["gbar_KATP"] * o_inf,
        "I_Ca": k["g_Ca"] * m_inf * (V - k["V_Ca"]), "I_K": k["g_K"] * n * driving,
        "I_KCa": k["g_KCa"] * q_inf * driving, "I_KATP": k["gbar_KATP"] * o_inf * driving,
        "I_bg": k["g_bg"] * driving,
        "J_PMCA": J_PMCA, "J_SERCA": J_SERCA, "J_leak": J_leak,
        "r3": k["r3_bas"] + k["r30"] * ca_gate * (1.0 + k["v_af"] * af), "r2": k["r20"] * ca_gate,
        "ISR": S_PER_MIN * k["ins_per_granule"] * k["u3"] * NR,
    }


# ---------------------------------------------------------------------------------------------------------------------
# right-hand side (scalar, arranged for speed)
# ---------------------------------------------------------------------------------------------------------------------
def iom17_rhs(k: Mapping[str, float]) -> Callable[[float, Sequence[float]], list[float]]:
    """Right-hand side ``f(t_ms, y) -> dy/dt`` of SPEC 4.2 for the constants ``k`` of :func:`tier_f_constants`.

    ``y`` is a sequence of 17 Python floats in the order of :data:`STATE_NAMES` (pass ``array.tolist()``, not a
    numpy array: numpy scalars make the function several times slower); the result is a list in units per ms.
    The model is autonomous (glucose and clamps are constant within a protocol segment); ``t_ms`` is ignored.

    Equations as in the author file; the adenylate-kinase radicand and FBP (under the square root) are clamped at
    0. The 16 PFK weights are evaluated with precomputed reciprocal constants.
    """
    exp, sqrt = math.exp, math.sqrt
    J_GK, V_K = k["J_GK"], k["V_K"]
    # PFK: reciprocal binding constants and interaction factors of the weights w(a, b, g, d)
    iK1, iK2, iK3, iK4 = 1.0 / k["K1"], 1.0 / k["K2"], 1.0 / k["K3"], 1.0 / k["K4"]
    f_amp, f_atp, f_fbp, f_bt, f_mt = k["f_amp"], k["f_atp"], k["f_fbp"], k["f_bt"], k["f_mt"]
    q0011, q0101, q0110, q0111 = 1.0 / f_atp, 1.0 / f_bt, 1.0 / f_fbp, 1.0 / (f_fbp * f_bt * f_atp)
    q1001, q1010, q1011 = 1.0 / f_mt, 1.0 / f_amp, 1.0 / (f_amp * f_mt * f_atp)
    q1101, q1110, q1111 = 1.0 / (f_mt * f_bt), 1.0 / (f_amp * f_fbp), 1.0 / (f_amp * f_mt * f_fbp * f_bt * f_atp)
    k_PFK, v_PFK = k["k_PFK"], k["v_PFK"]
    v_PDH, K_CaPDH, k_cam, k_F6P = k["v_PDH"], k["K_CaPDH"], k["k_cam"], k["k_F6P"]
    k_y, r_exp, chi, v_h, v_hb, A_tot = k["k_y"], k["r"], k["chi"], k["v_h"], k["v_hb"], k["A_tot"]
    i_tau_a, i_tau_n, i_tau_af, i_C_m = 1.0 / k["tau_a"], 1.0 / k["tau_n"], 1.0 / k["tau_af"], 1.0 / k["C_m"]
    g_Ca, V_Ca, v_m, i_s_m = k["g_Ca"], k["V_Ca"], k["v_m"], 1.0 / k["s_m"]
    g_K, v_n, i_s_n = k["g_K"], k["v_n"], 1.0 / k["s_n"]
    g_KCa, kd4, gbar, g_bg = k["g_KCa"], k["k_d"] ** 4, k["gbar_KATP"], k["g_bg"]
    x_per_ADP = k["f_MgADP"] / k["k_dd"]
    adp3_per_ADP, atp4_per_ATP = k["f_ADP3"] / k["k_td"], k["f_ATP4"] / k["k_tt"]
    o_a, o_b = k["o_a"], k["o_b"]
    alpha, f_ca, sigma_er, B_md, i_v_md = k["alpha"], k["f_ca"], k["sigma_er"], k["B_md"], 1.0 / k["v_md"]
    nu_PMCA, K_PMCA2 = k["nu_PMCA"], k["K_PMCA"] ** 2
    nu_SERCA, K_SERCA2, p_leak = k["nu_SERCA"], k["K_SERCA"] ** 2, k["p_leak"]
    k_af, v_af, K_p, r3_bas, r30, r20 = k["k_af"], k["v_af"], k["K_p"], k["r3_bas"], k["r30"], k["r20"]
    k_p1, k_m1, r1, r_m1, r_m2, r_m3 = k["k_p1"], k["k_m1"], k["r1"], k["r_m1"], k["r_m2"], k["r_m3"]
    u1, u2, u3 = k["u1"], k["u2"], k["u3"]
    ts = 1.0 / MS_PER_S                      # pool rates are per second, time is in ms

    def rhs(t_ms: float, y: Sequence[float]) -> list[float]:
        V, n, c, c_er, c_md, ADP, F6P, FBP, af, N6, N5, N1, N2, N3, N4, NF, NR = y
        # adenine nucleotides: ATP + ADP + AMP = A_tot, AMP ATP = ADP^2
        rest = A_tot - ADP
        rad = rest * rest - 4.0 * ADP * ADP
        ATP = 0.5 * (rest + sqrt(rad)) if rad > 0.0 else 0.5 * rest
        AMP = ADP * ADP / ATP
        # PFK
        a, b, g, d = AMP * iK1, FBP * iK2, F6P * F6P * iK3, ATP * ATP * iK4
        gd, bg, bd, ab = g * d, b * g, b * d, a * b
        w1110 = ab * g * q1110
        partial = (g + gd * q0011 + bg * q0110 + bg * d * q0111 + a * g * q1010 + a * gd * q1011
                   + ab * gd * q1111)
        J_PFK = v_PFK * (w1110 + k_PFK * partial) / (
            1.0 + d + b + bd * q0101 + a + a * d * q1001 + ab + ab * d * q1101 + w1110 + partial)
        # PDH, Ca pumps, ATP production and hydrolysis
        root_FBP = sqrt(FBP) if FBP > 0.0 else 0.0
        c_m = k_cam * c
        J_PDH = v_PDH * c_m / (c_m + K_CaPDH) * root_FBP
        c2 = c * c
        J_PMCA = nu_PMCA * c2 / (c2 + K_PMCA2)
        J_SERCA = nu_SERCA * c2 / (c2 + K_SERCA2)
        J_er = J_SERCA - p_leak * (c_er - c)
        J_prod = chi * exp(r_exp + k_y * J_PDH) * ADP
        J_hyd = (v_hb + v_h * (J_PMCA + 0.5 * J_SERCA)) * ATP
        # membrane currents
        x = x_per_ADP * ADP
        x1 = 1.0 + x
        o_inf = (o_a * (1.0 + 2.0 * x) + o_b * x * x) / (x1 * x1 * (1.0 + adp3_per_ADP * ADP + atp4_per_ATP * ATP))
        c4 = c2 * c2
        I_Ca = g_Ca / (1.0 + exp((v_m - V) * i_s_m)) * (V - V_Ca)
        J_in = -alpha * I_Ca
        I_K_all = (g_K * n + g_KCa * c4 / (kd4 + c4) + gbar * o_inf + g_bg) * (V - V_K)
        # granule pools
        ca_gate = c / (c + K_p)
        r2 = r20 * ca_gate
        kc = k_p1 * c_md
        return [
            -(I_Ca + I_K_all) * i_C_m,
            (1.0 / (1.0 + exp((v_n - V) * i_s_n)) - n) * i_tau_n,
            f_ca * (J_in - J_PMCA - J_er),
            f_ca * sigma_er * J_er,
            f_ca * (J_in * i_v_md - B_md * (c_md - c)),
            (J_hyd - J_prod) * i_tau_a,
            k_F6P * (J_GK - J_PFK),
            J_PFK - 0.5 * J_PDH,
            (root_FBP / (root_FBP + k_af) - af) * i_tau_af,
            ts * (r3_bas + r30 * ca_gate * (1.0 + v_af * af) + r_m2 * N5 - (r_m3 + r2) * N6),
            ts * (r_m1 * N1 - (r1 + r_m2) * N5 + r2 * N6),
            ts * (-(3.0 * kc + r_m1) * N1 + k_m1 * N2 + r1 * N5),
            ts * (3.0 * kc * N1 - (2.0 * kc + k_m1) * N2 + 2.0 * k_m1 * N3),
            ts * (2.0 * kc * N2 - (kc + 2.0 * k_m1) * N3 + 3.0 * k_m1 * N4),
            ts * (kc * N3 - (3.0 * k_m1 + u1) * N4),
            ts * (u1 * N4 - u2 * NF),
            ts * (u2 * NF - u3 * NR),
        ]

    return rhs


# ---------------------------------------------------------------------------------------------------------------------
# integration
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class TierFResult:
    """Trajectory of one Tier F cell on the solver's own time points.

    ``t_ms`` ``(T,)`` and ``y`` ``(17, T)`` hold the recorded part of the run (everything, or the part from
    ``record_from_min`` on); a segment boundary appears twice, once as the end of a segment and once as the start
    of the next. ``constants[i]`` are the resolved constants of segment ``i`` and ``slices[i]`` its index range in
    ``t_ms``. ``y_final`` is the state at the end of the protocol.
    """

    t_ms: np.ndarray
    y: np.ndarray
    names: tuple[str, ...]
    protocol: Protocol
    secretion: str
    constants: tuple[dict[str, float], ...]
    slices: tuple[tuple[int, int], ...]
    y_final: np.ndarray
    V_active: float
    G_steady_max: float
    stats: dict[str, int]
    burst_gap_s: float = 3.0    #: ``num.tierF_burst_gap_s`` of the run (default of :func:`summarize`)

    def __getitem__(self, name: str) -> np.ndarray:
        """Trace ``(T,)`` of one state by name."""
        return self.y[_INDEX[name]]

    @property
    def t_min(self) -> np.ndarray:
        """Recorded times in minutes."""
        return self.t_ms / MS_PER_MIN

    def algebraic(self, start: int = 0, stop: int | None = None) -> dict[str, np.ndarray]:
        """:func:`algebraic` on the recorded points ``start:stop``, each with the constants of its own segment."""
        stop = self.t_ms.size if stop is None else stop
        parts = [algebraic(self.y[:, max(i0, start):min(i1, stop)], k)
                 for k, (i0, i1) in zip(self.constants, self.slices) if max(i0, start) < min(i1, stop)]
        if not parts:
            raise ValueError(f"no recorded points in the index range {start}:{stop}")
        return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


class _Recorder:
    """Growing ``(T, 18)`` buffer of ``(t, y)`` rows."""

    def __init__(self) -> None:
        self._buf = np.empty((4096, len(STATE_NAMES) + 1))
        self.size = 0

    def add(self, t: float, y: np.ndarray) -> None:
        if self.size == self._buf.shape[0]:
            self._buf = np.concatenate([self._buf, np.empty_like(self._buf)])
        row = self._buf[self.size]
        row[0] = t
        row[1:] = y
        self.size += 1

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        data = self._buf[:self.size]
        return np.array(data[:, 0]), np.array(data[:, 1:].T)


def simulate_tier_f(pF: ParamSet, protocol: Protocol, *, secretion: str = "published",
                    mods: Mapping[str, float] | None = None, rtol: float | None = None, atol: float | None = None,
                    max_step_ms: float | None = None, record_from_min: float = 0.0,
                    max_steps: int | None = None) -> TierFResult:
    """Integrate one Tier F cell through ``protocol`` (SPEC 4.2, 8.4).

    ``pF`` is a one-row :class:`ParamSet` (rows that agree in every Tier F constant are accepted). ``secretion``
    selects the named parameter set (``"published"`` or ``"gsis"``); ``mods`` are multipliers on constants for the
    whole run (the audit perturbations; a slow state handed to Tier F: ``chi``, ``nu_SERCA``, ``r30``); clamps of
    the protocol's segments are applied last. Solver settings default to the registry (``num.tierF_rtol`` 1e-6,
    ``num.tierF_atol`` 1e-9, ``num.tierF_max_step_ms`` 200).

    Only points at or after ``record_from_min`` are stored (a bursting cell takes about 20000 steps per simulated
    minute); the final state is always returned. ``max_steps`` bounds the total number of solver steps.

    Guard rails: constants are validated (:func:`tier_f_constants`); a solver failure, a floating-point error in
    the right-hand side, a non-finite state or an exhausted step budget raises :class:`TierFError`. Use
    :func:`check_ranges` on the result for the state invariants.
    """
    rtol = _scalar(pF, "num.tierF_rtol") if rtol is None else float(rtol)
    atol = _scalar(pF, "num.tierF_atol") if atol is None else float(atol)
    max_step = _scalar(pF, "num.tierF_max_step_ms") if max_step_ms is None else float(max_step_ms)
    y = initial_state(pF) if protocol.y0 is None else np.array(protocol.y0, dtype=np.float64)
    if y.shape != (len(STATE_NAMES),) or not np.all(np.isfinite(y)):
        raise TierFError(f"the initial state must be {len(STATE_NAMES)} finite values, got shape {y.shape}")
    record_from_ms = float(record_from_min) * MS_PER_MIN

    recorder = _Recorder()
    constants: list[dict[str, float]] = []
    slices: list[tuple[int, int]] = []
    stats = {"n_steps": 0, "nfev": 0, "njev": 0}
    t_start = 0.0                                           # protocol time at the start of the segment, ms
    for index, segment in enumerate(protocol.segments):
        k = tier_f_constants(pF, segment.glucose_mM, secretion=secretion, mods=mods, clamps=segment.clamps)
        constants.append(k)
        rhs = iom17_rhs(k)
        duration = segment.minutes * MS_PER_MIN
        first = recorder.size
        where = f"segment {index} ({segment.glucose_mM:g} mM) of protocol {protocol.name!r}"
        # each segment is integrated in its own local time, as an autonomous system started at 0
        solver = LSODA(lambda t, state: rhs(t, state.tolist()), 0.0, y, duration, rtol=rtol, atol=atol,
                       max_step=max_step)
        if t_start >= record_from_ms:
            recorder.add(t_start, y)
        message = None
        try:
            while solver.status == "running":
                message = solver.step()
                stats["n_steps"] += 1
                t_now = t_start + solver.t
                if t_now >= record_from_ms:
                    recorder.add(t_now, solver.y)
                if max_steps is not None and stats["n_steps"] > max_steps:
                    raise TierFError(f"step budget of {max_steps} exhausted at t = {t_now / MS_PER_MIN:.3f} min "
                                     f"in {where}")
        except (ArithmeticError, ValueError) as err:
            raise TierFError(f"right-hand side failed in {where}: {err!r}") from err
        if solver.status != "finished":
            raise TierFError(f"LSODA failed at t = {(t_start + solver.t) / MS_PER_MIN:.3f} min in {where}: {message}")
        y = solver.y
        if not np.all(np.isfinite(y)):
            raise TierFError(f"non-finite state at the end of {where}")
        stats["nfev"] += int(solver.nfev)
        stats["njev"] += int(solver.njev)
        slices.append((first, recorder.size))
        t_start += duration

    t_ms, traj = recorder.arrays()
    if not np.all(np.isfinite(traj)):
        raise TierFError(f"non-finite state in protocol {protocol.name!r}")
    return TierFResult(t_ms=t_ms, y=traj, names=STATE_NAMES, protocol=protocol, secretion=secretion,
                       constants=tuple(constants), slices=tuple(slices), y_final=np.array(y),
                       V_active=_scalar(pF, "num.tierF_V_active"),
                       G_steady_max=_scalar(pF, "num.tierF_G_steady_max"), stats=stats,
                       burst_gap_s=_scalar(pF, "num.tierF_burst_gap_s"))


# ---------------------------------------------------------------------------------------------------------------------
# read-outs
# ---------------------------------------------------------------------------------------------------------------------
def _mean(t: np.ndarray, x: np.ndarray) -> float:
    """Time average by the trapezoid rule on the solver's own points."""
    return float(np.trapezoid(x, t) / (t[-1] - t[0]))


def _burst_starts(t: np.ndarray, active: np.ndarray, gap_ms: float) -> tuple[np.ndarray, int]:
    """Indices where a burst starts (activity resumes after a silent gap longer than ``gap_ms``) and the number
    of upward crossings (spikes)."""
    change = np.diff(active.astype(np.int8))
    up, down = np.flatnonzero(change > 0), np.flatnonzero(change < 0)
    nxt = np.searchsorted(up, down, side="right")
    has_next = nxt < up.size
    resume = up[nxt[has_next]]
    return resume[t[resume] - t[down[has_next]] > gap_ms], int(up.size)


def summarize(res: TierFResult, window_min: tuple[float, float], *, whole_periods: bool = False,
              burst_gap_s: float | None = None) -> dict[str, float]:
    """Time averages of a Tier F run over ``window_min = (from, to)`` minutes of protocol time (SPEC 4.2).

    Averages use the trapezoid rule on the solver's own time points inside the window. Keys:

    * ``PF`` plateau fraction = fraction of time with ``V > num.tierF_V_active`` (-50 mV); ``V_mean``, ``V_min``,
      ``V_max`` (mV); ``n_spikes`` (upward crossings of that level);
    * ``c_mean``, ``c_min``, ``c_max``, ``c_er_mean``, ``c_md_mean``, ``c_md_max`` (uM);
    * ``ATP_ADP`` mean ratio; ``g_KATP`` mean K(ATP) conductance (pS);
    * ``J_GK``, ``J_PDH`` mean fluxes (uM/ms) and ``flux_ratio = <J_PDH> / (2 <J_GK>)`` (1 at a steady or periodic
      state, SPEC 4.2); ``F6P_start``, ``F6P_end`` (uM; F6P has no steady state above 13 mM);
    * ``ISR`` mean of ``ISR_F = 60 * 9 * u3 * NR`` (the file's output);
    * ``n_bursts`` bursts starting in the window (activity resuming after a silent gap longer than
      ``burst_gap_s``, default ``num.tierF_burst_gap_s`` of the run), ``period_s`` median interval between burst starts (NaN with fewer than three);
    * ``min_state`` smallest value of any non-voltage state; ``t_from_min``, ``t_to_min`` first and last point used.

    ``whole_periods`` trims the window to an integer number of burst periods (first to last burst start) when it
    holds at least two burst starts; the flux identity is exact only over whole periods.
    """
    t0, t1 = (float(v) * MS_PER_MIN for v in window_min)
    t_all = res.t_ms
    start, stop = int(np.searchsorted(t_all, t0, side="left")), int(np.searchsorted(t_all, t1, side="right"))
    gap_ms = float(res.burst_gap_s if burst_gap_s is None else burst_gap_s) * MS_PER_S
    if whole_periods:
        starts, _ = _burst_starts(t_all[start:stop], res["V"][start:stop] > res.V_active, gap_ms)
        if starts.size >= 2:
            start, stop = start + int(starts[0]), start + int(starts[-1]) + 1
    if stop - start < 2 or not t_all[stop - 1] > t_all[start]:
        raise ValueError(f"window {tuple(window_min)} min holds no recorded time span "
                         f"(recorded: {t_all[0] / MS_PER_MIN:g}..{t_all[-1] / MS_PER_MIN:g} min)")
    t, y = t_all[start:stop], res.y[:, start:stop]
    V, c, c_er, c_md, ADP, F6P = (y[_INDEX[name]] for name in ("V", "c", "c_er", "c_md", "ADP", "F6P"))
    alg = res.algebraic(start, stop)
    active = V > res.V_active
    starts, n_spikes = _burst_starts(t, active, gap_ms)
    period = float(np.median(np.diff(t[starts]))) / MS_PER_S if starts.size > 2 else float("nan")
    J_GK, J_PDH = _mean(t, alg["J_GK"]), _mean(t, alg["J_PDH"])
    return {
        "PF": _mean(t, active.astype(np.float64)),
        "V_mean": _mean(t, V), "V_min": float(V.min()), "V_max": float(V.max()), "n_spikes": float(n_spikes),
        "c_mean": _mean(t, c), "c_min": float(c.min()), "c_max": float(c.max()),
        "c_er_mean": _mean(t, c_er), "c_md_mean": _mean(t, c_md), "c_md_max": float(c_md.max()),
        "ATP_ADP": _mean(t, alg["ATP"] / ADP), "g_KATP": _mean(t, alg["g_KATP"]),
        "J_GK": J_GK, "J_PDH": J_PDH, "flux_ratio": J_PDH / (2.0 * J_GK) if J_GK > 0.0 else float("nan"),
        "F6P_start": float(F6P[0]), "F6P_end": float(F6P[-1]),
        "ISR": _mean(t, alg["ISR"]),
        "n_bursts": float(starts.size), "period_s": period,
        "min_state": float(y[_NON_VOLTAGE].min()),
        "t_from_min": float(t[0] / MS_PER_MIN), "t_to_min": float(t[-1] / MS_PER_MIN),
    }


def check_ranges(res: TierFResult, *, tol: float = 1e-9,
                 ranges: Mapping[str, tuple[float, float]] | None = None) -> list[str]:
    """Violations of the state invariants on the recorded points (empty list = all hold).

    Invariants of the equations: every concentration, pool and gating variable is non-negative (to ``tol``);
    ``n`` and ``af`` are at most 1; ``ADP <= A_tot / 3`` (beyond it the adenylate-kinase radicand is clamped and
    adenine conservation no longer holds); ``V`` stays between the K and Ca reversal potentials (or moves towards
    that interval from where the segment found it). ``ranges`` adds
    caller-supplied ``{state: (lo, hi)}`` windows. Any check on ``F6P`` is skipped in segments above
    ``num.tierF_G_steady_max``, where F6P grows without bound by construction of the published model (SPEC 4.2
    point 3).
    """
    problems: list[str] = []
    for index, (k, (i0, i1)) in enumerate(zip(res.constants, res.slices)):
        if i1 <= i0:
            continue
        limits: dict[str, tuple[float, float]] = {name: (-tol, math.inf) for name in STATE_NAMES[_NON_VOLTAGE]}
        limits["n"] = limits["af"] = (-tol, 1.0 + tol)
        limits["ADP"] = (-tol, k["A_tot"] / 3.0)
        V_first = float(res.y[_INDEX["V"], i0])      # a clamp on K_o or V_Ca can leave V outside at its onset
        limits["V"] = (min(k["V_K"], k["V_Ca"], V_first) - tol, max(k["V_K"], k["V_Ca"], V_first) + tol)
        for name, (lo, hi) in (ranges or {}).items():
            limits[name] = (max(lo, limits[name][0]), min(hi, limits[name][1]))
        if k["G"] > res.G_steady_max:
            del limits["F6P"]
        for name, (lo, hi) in limits.items():
            trace = res.y[_INDEX[name], i0:i1]
            if trace.min() < lo or trace.max() > hi:
                problems.append(f"segment {index} ({k['G']:g} mM): {name} in [{trace.min():.6g}, {trace.max():.6g}]"
                                f" leaves [{lo:.6g}, {hi:.6g}]")
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# glucose dose-response (the protocol of Appendix B)
# ---------------------------------------------------------------------------------------------------------------------
def _level_summary(args: tuple) -> dict[str, float]:
    """One glucose level from the equilibrated state: simulate, average over the final window (worker)."""
    pF, glucose, clamps, y0, level_min, window_min, options = args
    protocol = Protocol((Segment(level_min, glucose, clamps),), name=f"level {glucose:g} mM", y0=y0)
    res = simulate_tier_f(pF, protocol, record_from_min=level_min - window_min, **options)
    out = {"G": float(glucose)}
    out.update(summarize(res, (level_min - window_min, level_min)))
    out["range_violations"] = float(len(check_ranges(res)))
    return out


def dose_response(pF: ParamSet, glucose_mM: Sequence[float], *, secretion: str = "published",
                  mods: Mapping[str, float] | None = None, clamps: Sequence[Clamp] = (),
                  basal_mM: float | None = None, equil_min: float | None = None,
                  level_min: float | None = None, window_min: float | None = None, workers: int = 1,
                  rtol: float | None = None, atol: float | None = None,
                  max_step_ms: float | None = None) -> list[dict[str, float]]:
    """Steady read-outs at each glucose level with the protocol of SPEC 4.2 / Appendix B.

    The cell is equilibrated once for ``equil_min`` (``num.tierF_equil_min``, 60) minutes at ``basal_mM``
    (``num.tierF_G_basal``, 3 mM) from the
    file's initial conditions; every level is then simulated **independently from that equilibrated state** for
    ``level_min`` (``num.tierF_level_min``, 80) minutes and averaged over its last ``window_min``
    (``num.tierF_window_min``, 30) minutes. ``mods`` act throughout, ``clamps`` (drugs) only at the levels.
    Returns one :func:`summarize` dictionary per level, in the order given, with the extra keys ``G`` (mM) and
    ``range_violations`` (number of :func:`check_ranges` findings). Levels are independent, so ``workers > 1``
    runs them in that many processes with identical results.
    """
    equil = _scalar(pF, "num.tierF_equil_min") if equil_min is None else float(equil_min)
    level = _scalar(pF, "num.tierF_level_min") if level_min is None else float(level_min)
    window = _scalar(pF, "num.tierF_window_min") if window_min is None else float(window_min)
    if not 0.0 < window <= level:
        raise ValueError(f"window_min = {window} must lie in (0, level_min = {level}]")
    options = {"secretion": secretion, "mods": dict(mods or {}), "rtol": rtol, "atol": atol,
               "max_step_ms": max_step_ms}
    y0 = None
    if equil > 0.0:
        basal = _scalar(pF, "num.tierF_G_basal") if basal_mM is None else float(basal_mM)
        rest = Protocol((Segment(equil, basal),), name=f"equilibration {basal:g} mM")
        y0 = tuple(simulate_tier_f(pF, rest, record_from_min=equil, **options).y_final.tolist())
    jobs = [(pF, float(g), tuple(clamps), y0, level, window, options) for g in glucose_mM]
    n_proc = min(int(workers), len(jobs), os.cpu_count() or 1)
    if n_proc <= 1:
        return [_level_summary(job) for job in jobs]
    # spawn, as the screen runner does: forking a process that already runs threads (BLAS, a test runner) can
    # deadlock the child; the levels are independent and the jobs are plain picklable tuples
    with ProcessPoolExecutor(max_workers=n_proc, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(_level_summary, jobs))


def activity_threshold(glucose_mM: Sequence[float], PF: Sequence[float], pf_min: float = 0.05) -> float:
    """Tier F threshold metric of F02: the lowest tested glucose above which ``PF > pf_min`` at every higher
    tested level (SPEC 4.2 point 4; the isolated window of activity at 4 mM does not count). NaN if the highest
    level is not active."""
    order = np.argsort(np.asarray(glucose_mM, dtype=np.float64))
    levels = np.asarray(glucose_mM, dtype=np.float64)[order]
    active = np.asarray(PF, dtype=np.float64)[order] > pf_min
    threshold = float("nan")
    for g, on in zip(levels[::-1], active[::-1]):
        if not on:
            break
        threshold = float(g)
    return threshold
