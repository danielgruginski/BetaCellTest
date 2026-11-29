"""Tier R, the reduced fast map (SPEC 4.1): unit tests N09, the regression tables of 4.1 / Appendix B and the
fast-layer behaviour that only needs ``tier_r`` (thresholds, drug clamps, incretin, K(ATP) conductance).

Regression numbers are transcribed from the SPEC (RUN-V, registry defaults without a calibrated overlay); the
constants ``J_th`` and ``K_TJ`` come from their definition in SPEC 4.6 step 1.
"""
from __future__ import annotations

import ast
import math
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, curve_fit

import betacell
from betacell.fast import exocytosis, reduced
from betacell.fast.exocytosis import kfus, release_fraction
from betacell.fast.reduced import (gk_flux, hill, intracellular_glucose, katp_open_fraction, plateau_fraction,
                                   reference_constants, reference_mods, softplus, threshold_open_fraction, tier_r)
from betacell.params import ParamRegistry, ParamSet
from betacell.types import INC, FastMods, FastOut, Reference, load_environments

FIELDS = FastOut._fields


# ---------------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------------
def wild_type_ref(p: ParamSet, K: int = 1) -> Reference:
    """Reference carrying the two Tier R constants of the wild type (SPEC 4.6 step 1)."""
    return Reference.build(p.n, K, **reference_constants(p))


def at(G, p: ParamSet, ref: Reference | None = None, *, inc=0.0, mods: FastMods | None = None, **kw) -> FastOut:
    """Tier R of every row of ``p`` at each glucose level of ``G`` (scalar or 1-D): fields ``(len(G), N, 1)``.

    ``ref`` defaults to the reference of ``p`` itself, which is only right while ``p`` is wild type.
    """
    ref = wild_type_ref(p) if ref is None else ref
    mods = reference_mods(p.n, 1) if mods is None else mods
    G = np.atleast_1d(np.asarray(G, dtype=np.float64)).reshape(-1, 1, 1)
    return tier_r(G, p, mods, inc, ref, **kw)


def one(G: float, p: ParamSet, ref: Reference | None = None, **kw) -> dict[str, float]:
    """Tier R of a one-row set at one glucose level as plain floats."""
    out = at(G, p, ref, **kw)
    return {name: float(getattr(out, name)[0, 0, 0]) for name in FIELDS}


def drug(p: ParamSet, name: str) -> ParamSet:
    """Apply a drug clamp of ``data/environments.toml`` (SPEC 4.5) to a parameter set."""
    clamp = load_environments()["drug"][name]
    if clamp["kind"] == "scale_param":
        return p.scale({clamp["name"]: clamp["value"]})
    assert clamp["kind"] == "set_param"
    return p.replace({clamp["name"]: clamp["value"]})


def threshold(p: ParamSet, ref: Reference, step: float = 0.05) -> float:
    """Lowest glucose (mM, grid 1..30) above which PF > 0.05 at every higher level (tests F02 / F03)."""
    grid = np.arange(1.0, 30.0, step)
    active = at(grid, p, ref).PF[:, 0, 0] > 0.05
    assert active[-1], "never active"
    below = np.flatnonzero(~active)
    return float(grid[below[-1] + 1]) if below.size else float(grid[0])


def printed(value: float, number: float, unit: float) -> bool:
    """True if ``value`` rounds to the printed ``number`` (``unit`` = one unit of its last digit)."""
    return abs(value - number) <= 0.5 * unit * (1.0 + 1e-6)


def sig3_unit(number: float) -> float:
    """Unit of the last digit of a number printed with three significant figures."""
    return 10.0 ** (math.floor(math.log10(abs(number))) - 2)


def random_params(reg: ParamRegistry, n: int, rng: np.random.Generator, *, keep: float = 0.5) -> ParamSet:
    """``n`` rows with every free ``fast.*`` parameter drawn inside its hard bounds (log-uniform where the lower
    bound is positive); each value is left at its default with probability ``keep``."""
    values = {}
    for name in reg.namespace("fast"):
        spec = reg[name]
        if spec.fixed or spec.role == "derived":
            continue
        if spec.lo > 0.0:
            draw = np.exp(rng.uniform(np.log(spec.lo), np.log(spec.hi), n))
        else:
            draw = rng.uniform(spec.lo, spec.hi, n)
        values[name] = np.where(rng.random(n) < keep, spec.default, draw)
    return reg.defaults().replace(values)


def random_mods(n: int, k: int, rng: np.random.Generator) -> FastMods:
    return FastMods(gamma=rng.uniform(-0.12, 0.12, (n, k)), m_ox=rng.uniform(0.2, 1.3, (n, k)),
                    s_ER=rng.uniform(0.3, 1.1, (n, k)), C=rng.uniform(1e-3, 2.0, (n, k)))


# ---------------------------------------------------------------------------------------------------------------------
# regression tables (SPEC 4.1, RUN-V)
# ---------------------------------------------------------------------------------------------------------------------
TABLE_G = (3.0, 5.0, 7.0, 9.0, 11.0, 16.7, 25.0)
#: Full table of SPEC 4.1: quantity -> values at TABLE_G. ``o`` is printed with three significant figures.
#: Values of the validation prototype with the transporter balance (R1) solved to convergence (SPEC 8.4.1). With the
#: prototype's two fixed-point passes eleven entries were one to three units of the last digit higher or lower:
#: human PF(9) 0.831, GF(7) 0.2895, GF(9) 0.6103; mouse o(7) 5.63e-2, o(11) 3.06e-3, amp(11) 6.84, eta(9) 0.7662,
#: GF(7) 0.1556, GF(9) 0.6867, GF(11) 1.4273, GF(16.7) 3.0000.
TABLE = {
    "human": {
        "J": (0.156, 0.301, 0.429, 0.531, 0.611, 0.754, 0.853),
        "o": (0.291, 3.83e-2, 5.14e-3, 1.01e-3, 2.82e-4, 2.84e-5, 5.87e-6),
        "PF": (0.007, 0.225, 0.574, 0.830, 0.956, 0.993, 0.994),
        "c": (0.061, 0.103, 0.169, 0.218, 0.242, 0.249, 0.249),
        "c_er": (134.4, 199.7, 304.0, 380.6, 418.0, 429.1, 429.6),
        "amp": (1.14, 2.74, 5.92, 8.44, 9.89, 11.43, 11.99),
        "eta": (0.5963, 0.7130, 0.8005, 0.8369, 0.8502, 0.8537, 0.8539),
        "GF": (0.0114, 0.0568, 0.2894, 0.6102, 0.8311, 1.0000, 1.0504),
        "Tr": (0.120, 0.422, 0.670, 0.792, 0.852, 0.916, 0.940),
    },
    "mouse": {
        "J": (0.153, 0.298, 0.426, 0.530, 0.612, 0.759, 0.860),
        "o": (0.824, 0.317, 5.64e-2, 1.12e-2, 3.07e-3, 2.90e-4, 5.76e-5),
        "PF": (0.000, 0.003, 0.129, 0.406, 0.628, 0.942, 0.989),
        "c": (0.060, 0.061, 0.084, 0.137, 0.179, 0.239, 0.248),
        "c_er": (132.5, 133.3, 170.9, 253.7, 320.2, 413.9, 427.9),
        "amp": (1.04, 1.61, 3.19, 5.18, 6.83, 9.30, 10.45),
        "eta": (0.5900, 0.5929, 0.6729, 0.7661, 0.8094, 0.8488, 0.8534),
        "GF": (0.0424, 0.0436, 0.1555, 0.6865, 1.4270, 2.9999, 3.5480),
        "Tr": (0.117, 0.414, 0.665, 0.791, 0.853, 0.917, 0.941),
    },
}
TABLE_UNIT = {"J": 1e-3, "PF": 1e-3, "c": 1e-3, "c_er": 0.1, "amp": 0.01, "eta": 1e-4, "GF": 1e-4, "Tr": 1e-3}

#: Behaviour table of SPEC 4.1 (wild-type modifiers, inc = 0).
BEHAVIOUR_G = (3.0, 4.0, 5.0, 7.0, 9.0, 11.0, 15.0, 20.0, 25.0)
BEHAVIOUR = {
    "human": dict(PF=(0.007, 0.062, 0.225, 0.574, 0.830, 0.956, 0.991, 0.994, 0.994), c=(0.061, 0.249),
                  c_er=((134.0, 1.0), (418.0, 1.0)), EC50=8.48, n=4.96, ratio=87.6, incretin=(1.004, 1.711),
                  threshold=3.90),
    "mouse": dict(PF=(0.000, 0.001, 0.003, 0.129, 0.406, 0.628, 0.893, 0.977, 0.989), c=(0.060, 0.239),
                  c_er=((132.5, 0.1), (320.0, 1.0)), EC50=12.16, n=4.85, ratio=70.8, incretin=(1.000, 1.663),
                  threshold=6.35),
}
#: Protocol results of Appendix B.3 / section 9.2 that need only Tier R (human, mouse).
CLAMPS = {
    "human": dict(F20_fold=0.97, F21_PF=0.55, F21_fold=5.5, F21_frac=0.06, F24_pct=2.1, F25_pct=5.9,
                  F28_threshold=6.60, F08_nS=3.33, F09_ratio=0.162),
    "mouse": dict(F20_fold=1.005, F21_PF=0.34, F21_fold=3.6, F21_frac=0.05, F24_pct=2.1, F25_pct=5.4,
                  F28_threshold=9.90, F08_nS=3.93, F09_ratio=0.113),
}


def test_reference_constants_match_spec_4_6(p, profile, runv_reference, printed_close):
    const = reference_constants(p)
    assert set(const) == {"J_th", "K_TJ"}
    for name, value in const.items():
        assert value.shape == (1, 1) and value.dtype == np.float64
        assert printed_close(value[0, 0], *runv_reference[profile][name]), (name, value)
    # definition (SPEC 4.6 step 1): the bare glucokinase Hill term, without transport, v_GK or the futile cycle
    assert const["J_th"][0, 0] == pytest.approx(
        p.scalar("fast.G_thr") ** 1.7 / (8.0 ** 1.7 + p.scalar("fast.G_thr") ** 1.7), rel=1e-14)


def test_full_table_of_spec_4_1(p, profile):
    out = at(TABLE_G, p)
    wrong = []
    for name, numbers in TABLE[profile].items():
        values = getattr(out, name)[:, 0, 0]
        for G, value, number in zip(TABLE_G, values, numbers):
            unit = sig3_unit(number) if name == "o" else TABLE_UNIT[name]
            if not printed(value, number, unit):
                wrong.append((name, G, float(value), number))
    assert not wrong, wrong


def test_behaviour_table_active_fraction_and_calcium(p, profile):
    exp = BEHAVIOUR[profile]
    pf = at(BEHAVIOUR_G, p).PF[:, 0, 0]
    assert all(printed(v, x, 1e-3) for v, x in zip(pf, exp["PF"])), pf
    assert printed(one(3.0, p)["c"], exp["c"][0], 1e-3) and printed(one(16.7, p)["c"], exp["c"][1], 1e-3)
    for G, (number, unit) in zip((3.0, 11.0), exp["c_er"]):
        assert printed(one(G, p)["c_er"], number, unit)
    assert pf[-1] > 0.95                                    # F05: continuous activity at 25 mM
    assert printed(one(8.0, p)["PF"], {"human": 0.717, "mouse": 0.271}[profile], 1e-3)      # B.3, F04


def test_behaviour_table_secretion_dose_response(p, profile):
    exp = BEHAVIOUR[profile]
    grid = np.linspace(1.0, 30.0, 59)
    gf = at(grid, p).GF[:, 0, 0]

    def hill_curve(G, base, top, ec50, n):
        return base + top * G ** n / (ec50 ** n + G ** n)

    (_, _, ec50, n), _ = curve_fit(hill_curve, grid, gf, p0=[0.01, gf[-1], 8.0, 4.0])
    assert printed(ec50, exp["EC50"], 1e-2) and printed(n, exp["n"], 1e-2), (ec50, n)
    g3, g167 = one(3.0, p)["GF"], one(16.7, p)["GF"]
    assert printed(g167 / g3, exp["ratio"], 0.1)
    # fast.isr_scale is the derived constant that sets GF(16.7 mM) to 1 (human) / 3 (mouse) granules/min/cell; it
    # was derived with the two-pass (R1) and is not re-derived (a unit choice): the converged (R1) gives 0.999985
    # and 2.99991 (validation prototype with the converged balance)
    assert g167 == pytest.approx({"human": 0.999985, "mouse": 2.99991}[profile], abs=5e-6)


def test_secretion_dose_response_across_profiles(p_human, p_mouse):
    """F15 / F16 relations between the profiles (Appendix B.3)."""
    human, mouse = one(16.7, p_human)["GF"], one(16.7, p_mouse)["GF"]
    assert human / mouse == pytest.approx(0.333, abs=1e-3)              # maximal rate 0.2-0.6 of mouse
    assert threshold(p_mouse, wild_type_ref(p_mouse)) - threshold(p_human, wild_type_ref(p_human)) >= 1.5


def test_incretin_fold_and_no_effect_at_basal_glucose(p, profile):
    for G, number in zip((3.0, 11.0), BEHAVIOUR[profile]["incretin"]):
        fold = one(G, p, inc=1.0)["GF"] / one(G, p)["GF"]
        assert printed(fold, number, 1e-3), (G, fold)


def test_activity_threshold(p, profile):
    """F02 (mouse 5-8 mM) and F03 (human 3-6 mM): 6.35 and 3.90 mM on a 0.05 mM grid (Appendix B.3)."""
    ref = wild_type_ref(p)
    assert threshold(p, ref) == pytest.approx(BEHAVIOUR[profile]["threshold"], abs=1e-9)
    # F28: a mild K(ATP) gain of function (f_ATP x1.7) moves the threshold up by about 3 mM
    shifted = threshold(p.scale({"fast.f_ATP": 1.7}), ref)
    assert shifted == pytest.approx(CLAMPS[profile]["F28_threshold"], abs=1e-9)


def test_katp_conductance_scale(p, profile):
    """F08 / F09: conductance at 0 mM with gbar = 4 nS, and threshold / maximal conductance."""
    ref = wild_type_ref(p)
    o_zero = one(0.0, p)["o"]
    exp = CLAMPS[profile]
    assert printed(p.scalar("fast.gbar_KATP_nS") * o_zero, exp["F08_nS"], 1e-2)
    assert printed(threshold_open_fraction(p, ref)[0, 0] / o_zero, exp["F09_ratio"], 1e-3)


def test_drug_clamps(p, profile):
    """F20, F21, F24, F25 on Tier R with the clamps of data/environments.toml (SPEC 4.5, Appendix B.3)."""
    ref = wild_type_ref(p)
    exp = CLAMPS[profile]
    basal, stim, s11 = one(3.0, p), one(16.7, p), one(11.0, p)

    diazoxide = one(16.7, drug(p, "diazoxide"), ref)
    assert printed(diazoxide["GF"] / basal["GF"], exp["F20_fold"], 1e-2 if profile == "human" else 1e-3)
    assert diazoxide["GF"] <= 1.2 * basal["GF"] and diazoxide["PF"] < 0.01

    sulfonylurea = one(3.0, drug(p, "sulfonylurea"), ref)
    assert printed(sulfonylurea["PF"], exp["F21_PF"], 1e-2) and sulfonylurea["PF"] > 0.3
    assert printed(sulfonylurea["GF"] / basal["GF"], exp["F21_fold"], 0.1)
    assert printed(sulfonylurea["GF"] / stim["GF"], exp["F21_frac"], 1e-2)

    thapsigargin = one(11.0, drug(p, "thapsigargin"), ref)
    assert printed(100.0 * thapsigargin["c_er"] / s11["c_er"], exp["F24_pct"], 0.1)
    assert thapsigargin["c"] == s11["c"]                                    # cytosolic Ca unchanged

    nifedipine = one(16.7, drug(p, "nifedipine"), ref)
    assert printed(100.0 * nifedipine["GF"] / stim["GF"], exp["F25_pct"], 0.1)


def test_background_k_gain_of_function_caps_the_active_fraction(p_human):
    """SPEC 4.1 / 6.6 (KCNK16): g_Kbg x3.6 caps PF at 0.88, x6 at 0.79; secretion at 11 mM falls 14% / 22%."""
    ref = wild_type_ref(p_human)
    s11 = one(11.0, p_human)["GF"]
    for fold, cap, pf20, loss in ((3.6, 0.88, 0.87, 0.14), (6.0, 0.79, 0.79, 0.22)):
        q = p_human.scale({"fast.g_Kbg": fold})
        x = math.log(1.0 / (fold * 0.002)) / 5.6                            # D <= ln(g_Ca/g_Kbg), over D_sat
        bound = x - softplus(x - 1.0, 0.05)
        assert printed(bound, cap, 1e-2)
        pf = at((20.0, 30.0, 200.0), q, ref).PF[:, 0, 0]
        assert np.all(pf < bound) and pf[-1] == pytest.approx(bound, abs=5e-4)
        assert printed(pf[0], pf20, 1e-2)
        assert printed(1.0 - one(11.0, q, ref)["GF"] / s11, loss, 1e-2)


def test_pf_clamp_exposes_amplification(p, profile):
    """F23: with K(ATP) held open by diazoxide and the active fraction clamped to 0.7, glucose still raises
    secretion (amplifying pathway); the clamp replaces PF downstream and leaves the metabolic stages alone."""
    ref = wild_type_ref(p)
    dz = drug(p, "diazoxide")
    low, high = one(3.0, dz, ref, pf_clamp=0.7), one(16.7, dz, ref, pf_clamp=0.7)
    assert low["PF"] == high["PF"] == 0.7
    assert high["GF"] / low["GF"] > 1.5
    free = one(16.7, dz, ref)
    assert all(high[k] == free[k] for k in ("J", "J_raw", "J_m", "o", "Tr", "amp"))
    assert high["c"] == pytest.approx(0.06 + 0.19 * 0.7, rel=1e-12)


# ---------------------------------------------------------------------------------------------------------------------
# N09: Tier R algebra
# ---------------------------------------------------------------------------------------------------------------------
def test_n09_wild_type_outputs_are_monotone_in_glucose(p):
    grid = np.arange(1.0, 30.0 + 1e-9, 0.5)
    out = at(grid, p)
    for name in ("PF", "GF", "J", "c", "c_er", "Tr", "amp", "eta", "ISR"):
        assert np.all(np.diff(getattr(out, name)[:, 0, 0]) >= 0.0), name
    assert np.all(np.diff(out.o[:, 0, 0]) <= 0.0)
    fine = np.linspace(0.0, 40.0, 4001)
    out = at(fine, p)
    assert np.all(np.diff(out.PF[:, 0, 0]) >= -1e-15) and np.all(np.diff(out.GF[:, 0, 0]) >= -1e-15)


def test_n09_ranges_and_finiteness_over_the_parameter_box(reg, rng):
    n, k = 4000, 3
    p = random_params(reg, n, rng)
    ref = wild_type_ref(reg.defaults()).tile(n)
    mods = random_mods(n, k, rng)
    G = rng.uniform(0.0, 40.0, (2, n, 1))
    with np.errstate(all="raise"):
        out = tier_r(G, p, mods, INC, ref)
    for name in FIELDS:
        value = getattr(out, name)
        assert value.shape == (2, n, k) and value.dtype == np.float64, name
        assert np.all(np.isfinite(value)), name
    assert np.all((out.PF >= 0.0) & (out.PF <= 1.0)) and np.all((out.o >= 0.0) & (out.o <= 1.0))
    assert np.all((out.eta >= 0.0) & (out.eta < 1.0))
    assert np.all(out.J >= 0.0) and np.all(out.J_m >= 0.0) and np.all(out.GF >= 0.0) and np.all(out.amp >= 1.0)
    assert np.all(out.c >= p["fast.c_r"] * (1.0 - 1e-12)) and np.all(out.c_er > out.c)
    assert np.all((out.Tr >= p["fast.T_min"]) & (out.Tr <= 1.0))
    np.testing.assert_array_equal(out.J_raw, out.J * mods.m_ox)
    np.testing.assert_array_equal(out.ISR, out.GF * p["fast.q_ins"] * p["fast.proc"])


def test_n09_no_katp_conductance_gives_glucose_independent_activity(p):
    ref = wild_type_ref(p)
    for gbar, spread in ((0.0, 0.0), (1e-9, 1e-6)):
        pf = at((1.0, 5.0, 20.0), p.replace({"fast.gbar_KATP": gbar}), ref).PF[:, 0, 0]
        assert np.ptp(pf) <= spread
        assert printed(pf[0], 0.9947, 1e-4)                                # Appendix B.3; bounded by g_Kbg
    # without any K conductance the cell is continuously active, without a floating-point warning
    with np.errstate(all="raise"):
        pf = at((1.0, 20.0), p.replace({"fast.gbar_KATP": 0.0, "fast.g_Kbg": 0.0}), ref).PF
    assert np.all(pf == 1.0)


def test_n09_large_f_atp_silences_the_cell(p):
    ref = wild_type_ref(p)
    pf = at((3.0, 11.0, 20.0, 30.0), p.replace({"fast.f_ATP": 100.0}), ref).PF[:, 0, 0]
    assert np.all(pf < 3e-4) and np.all(pf > 0.0)                           # "PF 1e-4" (Appendix B.3)
    # and PF falls monotonically with the ATP half-inhibition fold
    folds = np.geomspace(0.3, 100.0, 40)
    q = p.replace({"fast.f_ATP": folds})
    assert np.all(np.diff(tier_r(11.0, q, reference_mods(40, 1), 0.0, ref.tile(40)).PF[:, 0]) <= 0.0)


def test_n09_no_ca_conductance_gives_no_activity(p):
    with np.errstate(all="raise"):
        out = one(25.0, p.replace({"fast.g_Ca": 0.0}), wild_type_ref(p))
    assert out["PF"] == 0.0 and out["c"] == pytest.approx(0.06)


def chain_matrix(kc: float, p: ParamSet) -> tuple[np.ndarray, np.ndarray]:
    """Ca-sensor chain N1..N4 of the Chen pool model fed by a docked pool N5 = 1 (SPEC 4.2): ``dN/dt = A N + b``."""
    k_m1, r1, r_m1, u1 = (p.scalar(f"fast.{k}") for k in ("k_m1", "r1", "r_m1", "u1"))
    A = np.array([[-(3 * kc + r_m1), k_m1, 0.0, 0.0],
                  [3 * kc, -(2 * kc + k_m1), 2 * k_m1, 0.0],
                  [0.0, 2 * kc, -(kc + 2 * k_m1), 3 * k_m1],
                  [0.0, 0.0, kc, -(3 * k_m1 + u1)]])
    return A, np.array([r1, 0.0, 0.0, 0.0])


def test_n09_kfus_check_values(p_human):
    k = kfus(np.array([0.24, 1.15]), p_human)
    assert k.shape == (1, 2)
    assert printed(k[0, 0], 0.0165, 1e-4) and printed(k[0, 1], 0.441, 1e-3)             # SPEC 4.1
    assert printed(k[0, 0], 0.016459, 1e-6) and printed(k[0, 1], 0.440833, 1e-6)        # Appendix B.3


def test_n09_kfus_equals_the_chain_steady_state(p_human, rng):
    u1 = p_human.scalar("fast.u1")
    c_md = np.concatenate([[0.24, 1.15], rng.uniform(0.05, 3.0, 30)])
    sens = np.concatenate([[1.0, 1.0], np.exp(rng.uniform(np.log(0.05), np.log(3.0), 30))])
    closed = kfus(c_md[:, None], p_human.replace({"fast.ca_sens": sens}))[:, 0]
    for c, s, value in zip(c_md, sens, closed):
        A, b = chain_matrix(20.0 * s * c, p_human)
        steady = np.linalg.solve(A, -b)
        assert value == pytest.approx(u1 * steady[3], rel=1e-8)
    assert np.all(np.diff(kfus(np.linspace(0.0, 3.0, 200), p_human)[0]) > 0.0) and kfus(0.0, p_human)[0, 0] == 0.0


@pytest.mark.parametrize("c_md", [0.24, 1.15])
def test_n09_kfus_equals_the_integrated_chain(p_human, c_md):
    A, b = chain_matrix(20.0 * c_md, p_human)
    sol = solve_ivp(lambda t, y: A @ y + b, (0.0, 60.0), np.zeros(4), method="Radau", jac=lambda t, y: A,
                    rtol=1e-11, atol=1e-16)
    assert sol.success
    assert p_human.scalar("fast.u1") * sol.y[3, -1] == pytest.approx(kfus(c_md, p_human)[0, 0], rel=1e-8)


@pytest.mark.parametrize("c_md, expected", [(0.24, 0.849767), (1.15, 0.856865)])
def test_n09_eta_equals_the_two_pool_steady_state(p_human, c_md, expected):
    r2, r_m2, r_m3 = 0.006 * 0.1, p_human.scalar("fast.r_m2"), p_human.scalar("fast.r_m3")
    k_f = kfus(c_md, p_human)[0, 0]
    eta = release_fraction(r2, k_f, p_human)[0, 0]
    assert printed(eta, expected, 1e-6)                                     # Appendix B.3
    # two slow pools with unit resupply: N6' = 1 + r_m2 N5 - (r_m3 + r2) N6 ; N5' = r2 N6 - (r_m2 + k_f) N5
    M = np.array([[-(r_m3 + r2), r_m2], [r2, -(r_m2 + k_f)]])
    n6, n5 = np.linalg.solve(M, [-1.0, 0.0])
    assert eta == pytest.approx(k_f * n5, rel=1e-10)
    sol = solve_ivp(lambda t, y: M @ y + [1.0, 0.0], (0.0, 2e5), [0.0, 0.0], method="Radau", jac=lambda t, y: M,
                    rtol=1e-11, atol=1e-12)
    assert sol.success and k_f * sol.y[1, -1] == pytest.approx(eta, rel=1e-8)


def test_n09_eta_equals_the_integrated_six_pool_model(p_human):
    """Released fraction against the full Chen pool chain N6, N5, N1..N4 of SPEC 4.2 integrated to steady state
    (no closure used): fusion flux ``u1 N4`` per unit resupply."""
    r_m2, r_m3, r1, r_m1, u1 = (p_human.scalar(f"fast.{k}") for k in ("r_m2", "r_m3", "r1", "r_m1", "u1"))
    for c_md, r2 in ((0.24, 0.006 * 0.0254), (0.6, 0.0008), (1.15, 0.006 * 0.098)):
        A4, _ = chain_matrix(20.0 * c_md, p_human)
        A = np.zeros((6, 6))                                # order N6, N5, N1, N2, N3, N4
        A[0, 0], A[0, 1] = -(r_m3 + r2), r_m2
        A[1, 0], A[1, 1], A[1, 2] = r2, -(r1 + r_m2), r_m1
        A[2:, 2:] = A4
        A[2, 1] = r1
        b = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        sol = solve_ivp(lambda t, y: A @ y + b, (0.0, 3e5), np.zeros(6), method="Radau", jac=lambda t, y: A,
                        rtol=1e-11, atol=1e-16)
        assert sol.success
        eta = release_fraction(r2, kfus(c_md, p_human), p_human)[0, 0]
        assert u1 * sol.y[5, -1] == pytest.approx(eta, rel=1e-7)
        assert u1 * np.linalg.solve(A, -b)[5] == pytest.approx(eta, rel=1e-10)


def test_release_fraction_limits(p_human):
    assert release_fraction(0.0, 0.4, p_human)[0, 0] == 0.0                 # no priming, no release
    assert release_fraction(0.01, 0.0, p_human)[0, 0] == 0.0                # no fusion, no release
    eta = release_fraction(np.geomspace(1e-6, 1.0, 50), 0.44, p_human)[0]
    assert np.all(np.diff(eta) > 0.0) and eta[-1] < 1.0 and eta[-1] > 0.999


# ---------------------------------------------------------------------------------------------------------------------
# stages and where the modifiers enter
# ---------------------------------------------------------------------------------------------------------------------
def test_helper_functions():
    assert hill(-1.0, 2.0, 3.0) == 0.0 and hill(2.0, 2.0, 3.7) == pytest.approx(0.5)
    assert hill(4.0, 2.0, 2.0) == pytest.approx(0.8)
    assert softplus(0.0, 0.35) == pytest.approx(0.35 * math.log(2.0))
    assert softplus(-np.inf, 0.35) == 0.0 and softplus(1e4, 0.05) == pytest.approx(1e4)
    x = np.linspace(-3.0, 3.0, 13)
    np.testing.assert_allclose(softplus(x, 0.5) - softplus(-x, 0.5), x, atol=1e-14)     # sp(x) = x + sp(-x)


def brent_glucose(G: float, row: ParamSet) -> float:
    """Independent solve of the transporter balance of one row (scalar ``math``, ``scipy.optimize.brentq`` on the
    inside occupancy): the root ``G_i`` of ``V_glut [G/(K + G) - G_i/(K + G_i)] = J(G_i)`` with ``J`` of (R2)."""
    s = lambda name: row.scalar(name)
    K, V, n, K_GK, v_HK, K_HK = (s("fast.K_glut"), s("fast.V_glut"), s("fast.n_GK"), s("fast.K_GK"), s("fast.v_HK"),
                                 s("fast.K_HK"))
    scale = s("fast.v_GK") * (1.0 - s("fast.phi_G6PC2")) / (1.0 - s("fast.phi_ref"))
    occupancy = G / (K + G)

    def residual(a: float) -> float:
        x = K * a / (1.0 - a)
        return a + (scale * x ** n / (K_GK ** n + x ** n) + v_HK * x / (K_HK + x)) / V - occupancy

    if G == 0.0:
        return 0.0
    a = brentq(residual, 0.0, occupancy, xtol=1e-300, rtol=8.9e-16, maxiter=500)
    return K * a / (1.0 - a)


def two_pass_glucose(G: float, row: ParamSet) -> float:
    """(R1) as it was before SPEC 8.4.1: two fixed-point passes from ``G_i = G`` (wild-type (R2))."""
    K, V = row.scalar("fast.K_glut"), row.scalar("fast.V_glut")
    G_i = G
    for _ in range(2):
        a = min(max(G / (K + G) - float(hill(G_i, 8.0, 1.7)) / V, 0.0), 0.999)
        G_i = K * a / (1.0 - a)
    return G_i


def test_transport_and_glucokinase_stages(p, profile):
    G = np.array([[1.0, 3.0, 5.0, 8.0, 16.7, 30.0]])
    G_i = intracellular_glucose(G, p)
    J = gk_flux(G_i, p)
    np.testing.assert_array_equal(J, at(G[0], p).J[:, 0, 0][None, :])
    # (R1): transport in balance with phosphorylation, V_glut [G/(K+G) - G_i/(K+G_i)] = J(G_i)
    K_glut, V_glut = p.scalar("fast.K_glut"), p.scalar("fast.V_glut")
    balance = V_glut * (G / (K_glut + G) - G_i / (K_glut + G_i))
    np.testing.assert_allclose(balance, J, rtol=1e-6)
    assert np.all(G_i < G) and np.all(G_i > 0.85 * G)                       # transport far above phosphorylation
    # wild type: J = v_GK hill(G_i); without a transport limit J = hill(G)
    np.testing.assert_allclose(J, hill(G_i, 8.0, 1.7), rtol=1e-15)
    fast = p.replace({"fast.V_glut": 1e12})
    np.testing.assert_allclose(gk_flux(intracellular_glucose(G, fast), fast), hill(G, 8.0, 1.7), rtol=1e-9)
    # futile cycle and disallowed hexokinase
    np.testing.assert_allclose(gk_flux(G, p.replace({"fast.phi_G6PC2": 0.0})), gk_flux(G, p) / 0.88, rtol=1e-15)
    hk = p.replace({"fast.v_HK": 0.15})
    np.testing.assert_allclose(gk_flux(G, hk) - gk_flux(G, p), 0.15 * G / (0.05 + G), rtol=1e-12)
    assert gk_flux(0.0, hk)[0, 0] == 0.0 and intracellular_glucose(0.0, p)[0, 0] == 0.0
    assert gk_flux(-1.0, hk)[0, 0] == 0.0 and intracellular_glucose(-1.0, p)[0, 0] == 0.0
    assert np.isnan(intracellular_glucose(np.nan, p)[0, 0])


#: Glucose levels (mM) of the convergence tests: the solver's range ``num.G_lo .. num.G_hi`` and the table levels.
R1_LEVELS = (0.3, 1.0, 3.0, 5.0, 7.0, 11.0, 16.7, 25.0, 40.0, 80.0)


@pytest.mark.parametrize("fold", [1.4, 1.0, 0.7, 0.5, 0.2, 0.05, 0.01])
def test_r1_is_the_converged_root_for_any_transport_capacity(p, profile, fold):
    """SPEC 8.4.1: (R1) is solved to ``num.glut_tol`` for every ``fast.V_glut``, not only for transport far above
    phosphorylation. ``fold`` covers the catalog (HNF1A x0.7, SLC2A2 x0.5 het / x0.05 hom) and the hard bound."""
    row = p.scale({"fast.V_glut": fold})
    assert row.scalar("fast.V_glut") == 50.0 * fold
    got = intracellular_glucose(np.array([R1_LEVELS]), row)[0]
    exact = np.array([brent_glucose(G, row) for G in R1_LEVELS])
    np.testing.assert_allclose(got, exact, rtol=2.0 * row.scalar("num.glut_tol"))
    two_pass = np.array([two_pass_glucose(G, row) for G in R1_LEVELS])
    excess = two_pass / exact - 1.0                     # the two passes end above the root (too much glucose)
    assert np.all(excess > 0.0)
    if fold == 1.0:                                     # wild type: 7e-5 at most, the size of the SPEC 4.1 updates
        assert 5e-5 < excess.max() < 1e-4
    if fold >= 0.5:                                     # the regime the regression values were produced in
        assert excess.max() < 6e-4
    if fold == 0.05:                                    # SLC2A2_lof hom: 8-50% too much glucose from 5 to 25 mM
        physiological = np.array([5.0 <= G <= 25.0 for G in R1_LEVELS])
        assert excess[physiological].min() > 0.08 and excess.max() > 0.5
        assert np.all(got[physiological] < 0.93 * two_pass[physiological])


def test_r1_converges_over_the_parameter_box_and_on_every_solver_path(reg, rng):
    """Random rows inside the hard bounds (SPEC 4.1 table), glucose over the solver's range: the public map equals
    an independent Brent solve; forcing every element through the bisection fall-back (no Newton steps) and
    through Newton alone (no fall-back needed for the wild type) gives the same root."""
    n = 1500
    p = random_params(reg, n, rng, keep=0.3)
    G = np.exp(rng.uniform(np.log(0.3), np.log(80.0), (n, 1)))
    G[:25] = 0.0
    got = intracellular_glucose(G, p)[:, 0]
    exact = np.array([brent_glucose(float(G[i, 0]), p.take([i])) for i in range(n)])
    tol = p.scalar("num.glut_tol")
    np.testing.assert_allclose(got, exact, rtol=2.0 * tol, atol=0.0)
    assert np.all(got[:25] == 0.0) and np.all(got <= G[:, 0])
    bisect_only = p.replace({"num.glut_newton": 0.0, "num.glut_newton_extra": 0.0})
    np.testing.assert_allclose(intracellular_glucose(G, bisect_only)[:, 0], exact, rtol=1e-12)
    # the hard corner found while choosing the solver: Newton alone cycles here, the bisection settles it
    corner = reg.defaults().replace({"fast.V_glut": 1.0544, "fast.K_glut": 1.2606, "fast.v_GK": 2.4436,
                                     "fast.K_GK": 2.6645, "fast.n_GK": 2.7003})
    assert intracellular_glucose(10.4123, corner)[0, 0] == pytest.approx(brent_glucose(10.4123, corner), rel=2 * tol)
    # the wild type needs neither the extra Newton steps nor the bisection
    wild = reg.defaults()
    newton_only = wild.replace({"num.glut_newton_extra": 0.0, "num.glut_bisect": 0.0})
    levels = np.array([R1_LEVELS])
    np.testing.assert_array_equal(intracellular_glucose(levels, newton_only), intracellular_glucose(levels, wild))


def test_r1_rows_on_different_solver_paths_are_bitwise_independent_of_their_batch(reg, rng):
    """N07 for the transport stage: rows that stop after the first Newton steps, rows that take the extra steps and
    rows that end in the bisection share a batch; each equals its value alone and in another batch."""
    folds = np.array([1.0, 0.7, 0.05, 0.01, 1.0, 0.02, 0.3, 1.4, 0.012, 1.0])
    n = folds.size * 40
    p = reg.defaults().tile(n).replace({"fast.V_glut": 50.0 * np.tile(folds, 40),
                                        "fast.v_GK": rng.uniform(0.5, 3.0, n)})
    ref = wild_type_ref(reg.defaults()).tile(n)
    mods = random_mods(n, 1, rng)
    G = rng.uniform(0.3, 40.0, (2, n, 1))
    full = tier_r(G, p, mods, INC, ref)
    for rows in ([0], [3], [8], [2, 3, 8, 9], list(range(n - 1, -1, -7))):
        part = tier_r(G[:, rows], p.take(rows), FastMods(*(m[rows] for m in mods)), INC, ref.take(rows))
        for name in FIELDS:
            np.testing.assert_array_equal(getattr(part, name), getattr(full, name)[:, rows], err_msg=name)
    G_i = intracellular_glucose(G, p)
    for i in (0, 2, 3, 8):
        np.testing.assert_array_equal(intracellular_glucose(G[:, [i]], p.take([i])), G_i[:, [i]])


def test_r1_monotone_in_glucose_and_capacity(p):
    grid = np.linspace(0.0, 80.0, 1601)[None, :]
    previous = np.zeros(grid.shape[1])
    for fold in (0.01, 0.05, 0.2, 0.5, 1.0, 1.4):
        G_i = intracellular_glucose(grid, p.scale({"fast.V_glut": fold}))[0]
        assert np.all(np.diff(G_i) > 0.0) and np.all(G_i[1:] > previous[1:])       # more capacity, more glucose
        previous = G_i
    assert np.all(previous <= grid[0])


def test_katp_stage(p):
    ref = wild_type_ref(p)
    kappa, J_half = p.scalar("fast.kappa"), p.scalar("fast.J_half")
    J_m = np.array([[0.0, 0.1, 0.25, 0.5, 1.0]])
    np.testing.assert_allclose(katp_open_fraction(J_m, p), 1.0 / (1.0 + np.exp(kappa * (J_m - J_half))), rtol=1e-15)
    assert katp_open_fraction(J_half, p)[0, 0] == 0.5
    # f_ATP shifts the curve by nK ln(f_ATP)/kappa in J
    shift = p.scalar("fast.nK") * math.log(3.2) / kappa
    np.testing.assert_allclose(katp_open_fraction(J_m + shift, p.replace({"fast.f_ATP": 3.2})),
                               katp_open_fraction(J_m, p), rtol=1e-12)
    # the exponent is clipped: no overflow for absurd inputs
    with np.errstate(all="raise"):
        extreme = katp_open_fraction(np.array([[-1e6, 1e6]]), p)
    assert extreme[0, 0] == pytest.approx(1.0) and 0.0 < extreme[0, 1] < 1e-20
    # at the threshold signal the conductance margin D is ln(g_Ca/(gbar + g_Kbg)): just below 0
    o_th = threshold_open_fraction(p, ref)
    assert o_th[0, 0] == pytest.approx(1.0 / (1.0 + math.exp(kappa * (ref.J_th[0, 0] - J_half))), rel=1e-15)
    pf_th = plateau_fraction(o_th, o_th, p)[0, 0]
    x = softplus(math.log(1.0 / 1.002), 0.35) / 5.6
    assert pf_th == pytest.approx(x - softplus(x - 1.0, 0.05), abs=1e-15)
    assert 0.03 < pf_th < 0.05                                              # the "PF > 0.05" threshold sits just above


def test_plateau_fraction_is_the_spec_law(p, rng):
    """(R5) as printed: PF = clip(x - sp(x - 1, w_sat), 0, 1) with x = sp(D, w_th)/D_sat, D = ln(o_th g_Ca/g)."""
    o_th = 0.1
    o = np.exp(rng.uniform(np.log(1e-9), 0.0, (1, 500)))
    g = o + 0.002 * o_th
    x = softplus(np.log(o_th / g), 0.35) / 5.6
    literal = np.clip(x - softplus(x - 1.0, 0.05), 0.0, 1.0)
    np.testing.assert_allclose(plateau_fraction(o, o_th, p), literal, rtol=0.0, atol=5e-16)
    pf = plateau_fraction(np.geomspace(1e-9, 1.0, 400)[None, :], o_th, p)[0]
    assert np.all(np.diff(pf) <= 0.0) and pf[0] > 0.99 and pf[-1] < 1e-3


def test_slow_modifiers_enter_where_spec_says(p):
    ref = wild_type_ref(p)
    base = one(9.0, p)
    mods = lambda **kw: reference_mods(1, 1)._replace(**{k: np.full((1, 1), v) for k, v in kw.items()})
    # m_ox scales the oxidative flux, gamma shifts the metabolic signal (R3)
    out = one(9.0, p, mods=mods(m_ox=0.8, gamma=0.05))
    assert out["J"] == base["J"] and out["J_raw"] == 0.8 * base["J"]
    assert out["J_m"] == pytest.approx(0.8 * base["J"] + 0.05, rel=1e-15)
    floor = one(9.0, p, mods=mods(gamma=-5.0))
    assert floor["J_m"] == 0.0 and floor["Tr"] == p.scalar("fast.T_min") and floor["amp"] == 1.0
    # s_ER, serca and leak scale the store-dependent part of ER Ca only (R6)
    low = one(9.0, p.replace({"fast.serca": 0.6, "fast.leak": 2.0}), ref, mods=mods(s_ER=0.5))
    assert low["c_er"] - low["c"] == pytest.approx(0.15 * (base["c_er"] - base["c"]), rel=1e-12)
    assert all(low[k] == base[k] for k in FIELDS if k != "c_er")
    # the store limits granule supply through avail = (1 + K_C) C/(K_C + C) (R8)
    half = one(9.0, p, mods=mods(C=0.5))
    assert half["GF"] / base["GF"] == pytest.approx(1.3 * 0.5 / 0.8, rel=1e-12)
    assert all(half[k] == base[k] for k in FIELDS if k not in ("GF", "ISR"))
    assert one(9.0, p, mods=mods(C=1e-3))["GF"] < 0.01 * base["GF"]


def test_incretin_and_gi_tone_act_only_on_amplification(p):
    ref = wild_type_ref(p)
    fasting, fed = one(11.0, p), one(11.0, p, inc=1.0)
    assert all(fasting[k] == fed[k] for k in ("J", "J_raw", "J_m", "o", "PF", "c", "c_er", "Tr", "eta"))
    assert fed["amp"] - 1.0 == pytest.approx(1.8 * (fasting["amp"] - 1.0), rel=1e-12)   # camp = 1 + a_inc
    assert fed["GF"] > fasting["GF"] and fed["ISR"] == fed["GF"]
    # Gi tone lowers cAMP down to the floor camp_min
    toned = one(11.0, p.replace({"fast.gi_tone": 0.05}), ref)
    assert toned["amp"] - 1.0 == pytest.approx(0.95 * (fasting["amp"] - 1.0), rel=1e-12)
    floored = one(11.0, p.replace({"fast.gi_tone": 5.0}), ref)
    assert floored["amp"] - 1.0 == pytest.approx(0.3 * (fasting["amp"] - 1.0), rel=1e-12)
    # insulin per granule and processing change bioactive insulin, not the granule flux (R10)
    q = one(11.0, p.replace({"fast.q_ins": 0.9, "fast.proc": 0.3}), ref)
    assert q["GF"] == fasting["GF"] and q["ISR"] == pytest.approx(0.27 * fasting["GF"], rel=1e-15)


def test_threshold_constants_are_not_recomputed_for_a_genotype(p):
    """SPEC 4.1: J_th and K_TJ are reference constants. A glucokinase allele changes the flux but neither the
    threshold conductance nor the translation half-point."""
    ref = wild_type_ref(p)
    gof = p.replace({"fast.K_GK": 0.6 * 8.0})
    lof = p.scale({"fast.v_GK": 0.7})
    for q in (gof, lof):
        np.testing.assert_array_equal(threshold_open_fraction(q, ref), threshold_open_fraction(p, ref))
        out = one(6.0, q, ref)
        T_min, n_TJ = p.scalar("fast.T_min"), p.scalar("fast.n_TJ")
        assert out["Tr"] == pytest.approx(T_min + (1 - T_min) * hill(out["J_m"], ref.K_TJ[0, 0], n_TJ), rel=1e-15)
    assert one(6.0, gof, ref)["PF"] > one(6.0, p)["PF"] > one(6.0, lof, ref)["PF"]
    assert threshold(gof, ref) < threshold(p, ref) < threshold(lof, ref)
    # had the constants followed the mutant, the K_GK allele would have moved the threshold much less
    own = wild_type_ref(gof)
    assert threshold(p, ref) - threshold(gof, ref) > 2.0 * abs(threshold(p, ref) - threshold(gof, own))


#: Sign of d(read-out)/d ln(parameter) for the Tier R side of the audit table of SPEC 4.2.
SIGNS = [
    ("fast.v_GK", "PF", +1), ("fast.K_GK", "PF", -1), ("fast.gbar_KATP", "PF", -1), ("fast.f_ATP", "PF", -1),
    ("fast.g_Ca", "PF", +1), ("fast.g_Kbg", "PF", -1), ("fast.mt", "PF", +1),
    ("fast.g_Ca", "c", +1), ("fast.g_Kv", "c", -1), ("fast.serca", "c_er", +1), ("fast.leak", "c_er", -1),
    ("fast.exo", "GF", +1), ("fast.prime", "GF", +1), ("fast.ca_sens", "GF", +1), ("fast.amp_gain", "GF", +1),
    ("fast.V_glut", "GF", +1), ("fast.phi_G6PC2", "GF", -1), ("fast.q_ins", "ISR", +1), ("fast.proc", "ISR", +1),
]


@pytest.mark.parametrize("name, readout, sign", SIGNS)
def test_direction_of_gene_handles(p, name, readout, sign):
    ref = wild_type_ref(p)
    for G in (7.0, 11.0):
        values = []
        for factor in (0.8, 1.2):
            q = p.scale({name: factor})
            mods = reference_mods(1, 1)
            if name == "fast.mt":                           # m_ox = Mh mt is formed by the engine
                mods = mods._replace(m_ox=np.full((1, 1), factor))
            values.append(one(G, q, ref, mods=mods)[readout])
        assert sign * (values[1] - values[0]) > 0.0, (name, readout, G, values)


def test_exo_scales_supply_and_priming_prime_only_priming(p):
    """(R8)-(R9): the fusion machinery ``fast.exo`` multiplies BOTH the granule supply ``r3`` and the priming rate
    ``r2``; ``fast.prime`` only ``r2``. At equal factors the two give the same released fraction ``eta``, and the
    granule flux of the ``exo`` variant is the factor times that of the ``prime`` variant (a mutation that drops
    ``exo`` from (R8) keeps the sign of the effect and is caught only here)."""
    ref = wild_type_ref(p)
    for G in (3.0, 7.0, 16.7):
        base = one(G, p, ref)
        for factor in (0.5, 0.8, 1.5):
            exo = one(G, p.scale({"fast.exo": factor}), ref)
            prime = one(G, p.scale({"fast.prime": factor}), ref)
            assert exo["eta"] == pytest.approx(prime["eta"], rel=1e-12) and exo["eta"] != base["eta"]
            assert exo["GF"] == pytest.approx(factor * prime["GF"], rel=1e-12)
            assert exo["ISR"] == pytest.approx(factor * prime["ISR"], rel=1e-12)
            for name in ("J", "o", "PF", "c", "c_er", "amp", "Tr"):          # nothing upstream of exocytosis moves
                assert exo[name] == base[name] == prime[name], (name, G, factor)


# ---------------------------------------------------------------------------------------------------------------------
# contract: shapes, purity, batch independence, imports, cost
# ---------------------------------------------------------------------------------------------------------------------
def test_shapes_follow_the_contract(reg, rng):
    n, k = 5, 3
    p = random_params(reg, n, rng)
    shared = reg.defaults().tile(n)                         # every column stored once
    ref = wild_type_ref(reg.defaults(), k).tile(n)
    mods = random_mods(n, k, rng)
    cases = [
        (rng.uniform(3, 20, (2, n, 1)), INC, mods, (2, n, k)),
        (rng.uniform(3, 20, (n, 1)), 0.0, mods, (n, k)),
        (rng.uniform(3, 20, (n, k)), 1.0, mods, (n, k)),
        (7.0, INC, mods, (2, n, k)),
        (7.0, 0.0, reference_mods(n, 1), (n, 1)),
        (7.0, 0.0, FastMods(0.0, 1.0, 1.0, 1.0), (n, 1)),
        (np.array([5.0, 9.0]).reshape(2, 1, 1), INC, reference_mods(n, 1), (2, n, 1)),
    ]
    for q in (p, shared):
        for G, inc, m, shape in cases:
            out = tier_r(G, q, m, inc, ref)
            assert isinstance(out, FastOut)
            for name in FIELDS:
                value = getattr(out, name)
                assert value.shape == shape and value.dtype == np.float64, (name, value.shape, shape)
                assert value.flags.writeable and value.flags.owndata
    # the operating-point axis leads: row j of the (2, N, K) result is the (N, K) result at G_j, inc_j
    G = rng.uniform(3, 20, (2, n, 1))
    both = tier_r(G, p, mods, INC, ref)
    for j in (0, 1):
        single = tier_r(G[j], p, mods, float(j), ref)
        for name in FIELDS:
            np.testing.assert_array_equal(getattr(both, name)[j], getattr(single, name))


def test_tier_r_is_pure(reg, rng):
    n, k = 50, 3
    p = random_params(reg, n, rng)
    ref = wild_type_ref(reg.defaults(), k).tile(n)
    mods = random_mods(n, k, rng)
    G = rng.uniform(1, 30, (2, n, 1))
    before = (G.copy(), [m.copy() for m in mods], p.to_matrix().copy(), ref.J_th.copy(), ref.K_TJ.copy())
    first = tier_r(G, p, mods, INC, ref)
    second = tier_r(G, p, mods, INC, ref)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
        assert not np.shares_memory(a, b)
    np.testing.assert_array_equal(G, before[0])
    for m, m0 in zip(mods, before[1]):
        np.testing.assert_array_equal(m, m0)
    np.testing.assert_array_equal(p.to_matrix(), before[2])
    np.testing.assert_array_equal(ref.J_th, before[3])
    np.testing.assert_array_equal(ref.K_TJ, before[4])


def test_batch_independence_is_bitwise(reg, rng):
    """A row's Tier R output is bitwise identical alone, in a batch of 7 and in a batch of 2000 (cf. N07)."""
    n, k = 2000, 3
    p = random_params(reg, n, rng)
    ref = wild_type_ref(reg.defaults(), k).tile(n)
    mods = random_mods(n, k, rng)
    G = rng.uniform(0.5, 35.0, (2, n, 1))
    full = tier_r(G, p, mods, INC, ref)
    seven = np.arange(100, 107)
    part = tier_r(G[:, seven], p.take(seven), FastMods(*(m[seven] for m in mods)), INC, ref.take(seven))
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(part, name), getattr(full, name)[:, seven], err_msg=name)
    for i in (0, 103, 1999):
        row = [i]
        alone = tier_r(G[:, row], p.take(row), FastMods(*(m[row] for m in mods)), INC, ref.take(row))
        for name in FIELDS:
            np.testing.assert_array_equal(getattr(alone, name), getattr(full, name)[:, row], err_msg=name)


def test_shared_columns_give_the_same_bits_as_per_row_columns(reg, rng):
    """Columns stored once for all rows take a scalar fast path inside tier_r; the values must not change."""
    n = 300
    shared = reg.defaults().tile(n)
    per_row = shared.replace({name: np.full(n, reg[name].default) for name in reg.namespace("fast")}
                             | {"num.exp_clip": np.full(n, reg["num.exp_clip"].default)})
    assert shared["fast.kappa"].strides[0] == 0 and per_row["fast.kappa"].strides[0] != 0
    ref = wild_type_ref(reg.defaults(), 3).tile(n)
    mods = random_mods(n, 3, rng)
    G = rng.uniform(0.5, 35.0, (2, n, 1))
    for a, b in zip(tier_r(G, shared, mods, INC, ref), tier_r(G, per_row, mods, INC, ref)):
        np.testing.assert_array_equal(a, b)


def test_public_api_and_import_rules():
    assert betacell.tier_r is tier_r and betacell.kfus is kfus and betacell.release_fraction is release_fraction
    allowed = {"betacell.params", "betacell.types", "betacell.units", "betacell.fast.exocytosis"}
    third_party = {"numpy", "numpy.typing", "typing", "__future__"}
    for module in (reduced, exocytosis):
        package = module.__package__
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = package.rsplit(".", node.level - 1)[0] if node.level else ""
                names = [".".join(x for x in (base, node.module) if x)]
            else:
                continue
            for name in names:
                assert name in allowed | third_party, f"{module.__name__} imports {name}"


def test_cost_per_evaluation_is_vectorised(reg_human, rng):
    """SPEC 4.1 quotes 0.15-0.17 us per (row, operating point) in batches of 8000; guard against a loop over rows
    with a bound an order of magnitude above that (the machine may be busy)."""
    n = 4000
    p = reg_human.defaults().tile(n).replace({"fast.v_GK": rng.uniform(0.5, 1.0, n)})
    ref = wild_type_ref(reg_human.defaults()).tile(n)
    mods = reference_mods(n, 1)
    G = rng.uniform(3.0, 20.0, (2, n, 1))
    best = math.inf
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(5):
            tier_r(G, p, mods, INC, ref)
        best = min(best, (time.perf_counter() - start) / 5)
    assert best / (2 * n) * 1e6 < 2.0
