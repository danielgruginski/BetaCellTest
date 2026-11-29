"""Tier F (SPEC 4.2): IOM 1.7 + Chen 2008 pools - transcription, algebra, protocols, numerics, regression.

Test N10 = K(ATP) open-fraction table + regression table of 4.2 + flux identity + adenine conservation.
F01 = no activity at basal glucose. The default (fast) tests cover the silent rows of the regression table (3, 4.5
and 5 mM, each with the protocol of SPEC 4.2) and short runs; the rows that burst or take long (3.5, 4, 5.5-25 mM)
are marked ``slow``. Together they are the whole table, 3 to 25 mM.
"""
from __future__ import annotations

import math
import os
import pickle

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from betacell.fast import iom17, protocols
from betacell.fast.iom17 import (PARAM_NAMES, STATE_NAMES, TierFError, activity_threshold, algebraic, check_ranges,
                                 dose_response, initial_state, iom17_rhs, katp_open_fraction, nucleotides,
                                 simulate_tier_f, summarize, tier_f_constants)
from betacell.fast.protocols import (Clamp, Protocol, Segment, constant, drug_clamp, staircase, step, with_drug)
from betacell.fast.reduced import intracellular_glucose
from betacell.params import param_names_in_source
from betacell.units import MS_PER_MIN

# ---------------------------------------------------------------------------------------------------------------------
# reference data
# ---------------------------------------------------------------------------------------------------------------------
#: Parameter table of SPEC 4.2 (values of the author file).
SPEC_TABLE = dict(
    v_GK=0.0070, K_GK=8.0, n_GK=1.7, K1=30.0, K2=1.0, K3=50000.0, K4=1000.0,
    f_amp=0.02, f_atp=20.0, f_fbp=0.2, f_bt=20.0, f_mt=20.0, k_PFK=0.040, v_PFK=0.0075,
    v_PDH=0.0125, K_CaPDH=200.0, k_cam=400.0, k_y=25.0, r=0.75, v_h=5.0, v_hb=1.0, A_tot=3000.0, tau_a=300000.0,
    g_Ca=1000.0, V_Ca=25.0, v_m=-20.0, s_m=12.0, g_K=2700.0, v_n=-16.0, s_n=5.0, tau_n=20.0,
    g_KCa=500.0, k_d=0.5, gbar_KATP=26000.0, k_tt=1.0, k_dd=17.0, k_td=26.0, K_o=5.0, alpha=4.5e-6,
    nu_PMCA=0.04, K_PMCA=0.1, nu_SERCA=0.35, K_SERCA=0.2, p_leak=0.0002, v_md=0.0055, B_md=10.0,
    f_ca=0.01, sigma_er=31.0, C_m=5300.0, k_af=10.0, tau_af=50000.0, v_af=8.0,
    K_p=2.3, r3_bas=0.075, r30=1.205, r20=0.015, k_p1=20.0, k_m1=100.0, r1=0.6, r_m1=1.0,
    r_m2=0.001, r_m3=0.0001, u1=2000.0, u2=3.0, u3=0.02,
)
#: Neutral defaults of the additions and the equation constants the SPEC prints inside the formulas.
SPEC_NEUTRAL = dict(x_GK=1.0, chi=1.0, g_bg=0.0, transport_on=0.0, f_MgADP=0.165, f_ADP3=0.135, f_ATP4=0.05,
                    o_a=0.08, o_b=0.89, RT_F=23.537, K_in=120.0, k_F6P=0.3, ins_per_granule=9.0)
SPEC_IC = dict(V=-60.0, n=0.0, c=0.1, c_er=185.0, c_md=0.1, ADP=780.0, F6P=60.0, FBP=40.0, af=0.0,
               N6=218.017777, N5=24.539936, N1=14.71376, N2=0.612519, N3=0.0084499, N4=5.098857e-6,
               NF=0.003399, NR=0.50988575)

#: Regression table of SPEC 4.2 (RUN-V; published set, 80 min per level from the 3 mM state, last 30 min):
#: G -> PF, mean c, c_er, mean c_md, ATP/ADP, <J_PDH>/(2 J_GK), ISR_F, burst period (s). None = not in the table.
#: The 3 mM row is the stated protocol too (60 min equilibration, then 80 min at 3 mM, last 30 min; prototype
#: tierF.py "level 3.0 80": c_md 0.2386, ATP/ADP 2.006, ISR 54.906). The flux ratio of that row is not a regression
#: value: the sub-threshold oscillation is not stationary over the window (1.04 here, 0.99-1.07 in longer runs).
RUNV_TABLE = {
    3.0: (0.000, 0.058, 134, 0.239, 2.01, None, 54.9, None),
    3.5: (0.000, 0.059, 138, 0.244, 2.03, 0.98, 58.0, None),
    4.0: (0.079, 0.069, 189, 0.306, 2.00, 0.97, 68.6, None),
    4.5: (0.000, 0.059, 142, 0.249, 2.07, 1.000, 64.6, None),
    5.0: (0.000, 0.060, 146, 0.255, 2.10, 1.000, 67.3, None),
    5.5: (0.000, 0.061, 151, 0.261, 2.11, 1.000, 69.9, None),
    6.0: (0.188, 0.091, 303, 0.405, 1.96, 1.02, 89.2, 247),
    7.0: (0.223, 0.097, 337, 0.438, 1.97, 1.02, 97.6, 231),
    8.0: (0.248, 0.099, 347, 0.460, 2.00, 0.99, 104.5, 243),
    9.0: (0.235, 0.101, 361, 0.453, 2.01, 1.00, 108.0, 248),
    10.0: (0.278, 0.107, 387, 0.489, 2.02, 1.00, 115.4, 244),
    11.0: (0.298, 0.113, 423, 0.507, 2.01, 1.00, 121.4, 238),
    13.0: (0.312, 0.117, 444, 0.523, 2.03, 1.00, 126.7, 230),
    15.0: (0.330, 0.121, 465, 0.539, 2.03, 0.97, 131.2, None),
    16.7: (0.332, 0.122, 470, 0.541, 2.03, 0.94, 132.1, 226),
    20.0: (0.333, 0.122, 472, 0.542, 2.03, 0.89, 132.6, None),
    25.0: (0.333, 0.122, 473, 0.543, 2.03, 0.84, 132.8, None),
}
#: Tolerances stated in SPEC 4.2 for PF, mean Ca, ER Ca, ATP/ADP and period; the others are this file's choice
#: (microdomain Ca: last printed digit +-10; flux ratio: half of the 2% of N10 plus rounding; ISR: 1.5%).
TOL = dict(PF=0.02, c_mean=0.003, c_er_mean=10.0, c_md_mean=0.010, ATP_ADP=0.01, flux_ratio=0.015, period_s=15.0)
ISR_RTOL = 0.015
#: A table entry printed with d decimals is only known to half a unit of its last digit.
ROUNDING = dict(PF=0.0005, c_mean=0.0005, c_er_mean=0.5, c_md_mean=0.0005, ATP_ADP=0.005, flux_ratio=0.005,
                period_s=0.5)


def assert_table_row(row: dict[str, float]) -> None:
    """One summary against the regression table of SPEC 4.2 with its tolerances."""
    PF, c, c_er, c_md, ratio, flux, isr, period = RUNV_TABLE[row["G"]]
    expected = dict(PF=PF, c_mean=c, c_er_mean=c_er, c_md_mean=c_md, ATP_ADP=ratio)
    if flux is not None:
        expected["flux_ratio"] = flux
    if period is not None:
        expected["period_s"] = period
    for key, value in expected.items():
        assert abs(row[key] - value) <= TOL[key] + ROUNDING[key], (row["G"], key, row[key], value)
    assert row["ISR"] == pytest.approx(isr, rel=ISR_RTOL), (row["G"], "ISR", row["ISR"], isr)
    assert row["min_state"] > 0.0 and row["range_violations"] == 0.0, row["G"]


# ---------------------------------------------------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def pF(reg_mouse):
    """One-row mouse ParamSet (Tier F acceptance tests are mouse-profile tests; the constants are species-free)."""
    return reg_mouse.defaults()


@pytest.fixture(scope="module")
def k11(pF):
    return tier_f_constants(pF, 11.0)


@pytest.fixture(scope="module")
def equil(pF):
    """The equilibration run of SPEC 4.2: 60 min at 3 mM from the file's initial conditions, last 30 min recorded.
    It is NOT the 3 mM row of the regression table (that is 80 more minutes at 3 mM, fixture ``silent_rows``)."""
    return simulate_tier_f(pF, constant(3.0, pF.scalar("num.tierF_equil_min")), record_from_min=30.0)


@pytest.fixture(scope="module")
def y_eq(equil):
    return tuple(equil.y_final.tolist())


def same_summary(a: dict[str, float], b: dict[str, float]) -> bool:
    """Bitwise equality of two summaries (NaN equals NaN)."""
    return a.keys() == b.keys() and all(a[key] == b[key] or (math.isnan(a[key]) and math.isnan(b[key])) for key in a)


def random_states(n: int, seed: int = 0) -> np.ndarray:
    """States scattered around the physiological range, ``(n, 17)``."""
    rng = np.random.default_rng(seed)
    y = np.array([SPEC_IC[name] for name in STATE_NAMES]) * rng.uniform(0.3, 1.25, (n, len(STATE_NAMES)))
    y[:, 0] = rng.uniform(-75.0, -15.0, n)
    y[:, 1] = rng.uniform(0.0, 1.0, n)
    y[:, 8] = rng.uniform(0.0, 1.0, n)
    return y


def author_file_rhs(y, G: float) -> list[float]:
    """The vector field of "IOM 1.7 + Chen secretion", typed in from the author's XPP file with the file's own
    variable names and numbers (an independent transcription; ``cmd(0)`` is the only value the file lacks)."""
    v, n, c, cer, cmd, adp, f6p, fbp, af, N6, N5, N1, N2, N3, N4, NF, NR = y
    exp, sqrt, log = math.exp, math.sqrt, math.log
    vgk, kgk, ngk = 0.0070, 8.0, 1.7
    Jgk = vgk * G ** ngk / (G ** ngk + kgk ** ngk)
    k1, k2, k3, k4 = 30.000, 1.000, 50000, 1000.000
    famp, fatp, ffbp, fbt, fmt = 0.0200, 20.00, 0.200, 20.00, 20.00
    atot = 3000
    atp = 0.5 * (atot - adp + sqrt(adp * atot) * sqrt(-2 + atot / adp - 3 * adp / atot))
    amp = adp ** 2 / atp
    weight2 = atp ** 2 / k4
    weight3 = f6p ** 2 / k3
    weight4 = (f6p * atp) ** 2 / (fatp * k3 * k4)
    weight5 = fbp / k2
    weight6 = (fbp * atp ** 2) / (k2 * k4 * fbt)
    weight7 = (fbp * f6p ** 2) / (k2 * k3 * ffbp)
    weight8 = (fbp * f6p ** 2 * atp ** 2) / (k2 * k3 * k4 * ffbp * fbt * fatp)
    weight9 = amp / k1
    weight10 = (amp * atp ** 2) / (k1 * k4 * fmt)
    weight11 = (amp * f6p ** 2) / (k1 * k3 * famp)
    weight12 = (amp * f6p ** 2 * atp ** 2) / (k1 * k3 * k4 * famp * fmt * fatp)
    weight13 = (amp * fbp) / (k1 * k2)
    weight14 = (amp * fbp * atp ** 2) / (k1 * k2 * k4 * fbt * fmt)
    weight15 = (amp * fbp * f6p ** 2) / (k1 * k2 * k3 * ffbp * famp)
    weight16 = (amp * fbp * f6p ** 2 * atp ** 2) / (k1 * k2 * k3 * k4 * ffbp * famp * fbt * fmt * fatp)
    topa16 = weight3 + weight4 + weight7 + weight8 + weight11 + weight12 + weight16
    topb = weight15
    bottom16 = (1 + weight2 + weight3 + weight4 + weight5 + weight6 + weight7 + weight8 + weight9 + weight10
                + weight11 + weight12 + weight13 + weight14 + weight15 + weight16)
    kpfk, vpfk = 0.040, 0.00750
    Jpfk = vpfk * (topb + kpfk * topa16) / bottom16
    Jgapdh = sqrt(fbp)
    vpdh, kCaPDH, kcam = 0.01250, 200.0, 400.00
    cam = kcam * c
    Jpdh = vpdh * cam / (cam + kCaPDH) * Jgapdh
    ky, kkm, r = 25.0, 0.0, 0.750
    Jprod = exp((r + ky * Jpdh) * (1 - kkm * c)) * adp
    nupmca, kpmca, nuserca, kserca, pleak = 0.04, 0.1, 0.35, 0.2, 0.00020
    jpmca = nupmca * c ** 2 / (c ** 2 + kpmca ** 2)
    Jserca = nuserca * c ** 2 / (c ** 2 + kserca ** 2)
    vhyd, vhydbas = 5.000, 1
    Jhyd = (vhydbas + vhyd * (jpmca + Jserca / 2)) * atp
    vca, ko = 25, 5.0
    vk = 23.5370 * log(ko / 120)
    gca, vm, sm = 1000, -20, 12
    ica = gca / (1 + exp((vm - v) / sm)) * (v - vca)
    gk, vn, sn, taun = 2700.000, -16, 5, 20
    ninf = 1 / (1 + exp((vn - v) / sn))
    ik = gk * n * (v - vk)
    gkca, kd, nkca = 500, 0.5, 4
    ikca = gkca * c ** nkca / (kd ** nkca + c ** nkca) * (v - vk)
    gkatpbar, ktt, kdd, ktd = 26000.00, 1.00, 17, 26
    mgadp, adp3m, atp4m = 0.165 * adp, 0.135 * adp, 0.05 * atp
    katpo = ((0.08 * (1 + 2 * mgadp / kdd) + 0.89 * (mgadp / kdd) ** 2)
             / ((1 + mgadp / kdd) ** 2 * (1 + adp3m / ktd + atp4m / ktt)))
    ikatp = gkatpbar * katpo * (v - vk)
    alpha = 4.5e-6
    Jin = -alpha * ica
    Jleak = pleak * (cer - c)
    Jmem = Jin - jpmca
    Jer = Jserca - Jleak
    vmd, B = 0.0055, 10
    taua, fca, sigmaer, Cm = 300000, 0.01, 31, 5300
    kaf, tauaf, vaf = 10, 50000, 8
    Kp, bas_r3, r30, r20 = 2.3, 0.075, 1.205, 0.015
    r3 = bas_r3 + r30 * c / (c + Kp) * (1 + vaf * af)
    r2 = r20 * c / (c + Kp)
    ts, kp1, km1, r1, rm1, rm2, rm3, u1, u2, u3 = 0.001, 20, 100, 0.6, 1, 0.001, 0.0001, 2000, 3, 0.02
    return [
        -(ica + ik + ikca + ikatp) / Cm,
        (ninf - n) / taun,
        fca * (Jmem - Jer),
        fca * sigmaer * Jer,
        fca * (Jin / vmd - B * (cmd - c)),
        (Jhyd - Jprod) / taua,
        0.3 * (Jgk - Jpfk),
        Jpfk - 0.5 * Jpdh,
        (Jgapdh / (Jgapdh + kaf) - af) / tauaf,
        ts * (r3 + rm2 * N5 - (rm3 + r2) * N6),
        ts * (rm1 * N1 - (r1 + rm2) * N5 + r2 * N6),
        ts * (-(3 * kp1 * cmd + rm1) * N1 + km1 * N2 + r1 * N5),
        ts * (3 * kp1 * cmd * N1 - (2 * kp1 * cmd + km1) * N2 + 2 * km1 * N3),
        ts * (2 * kp1 * cmd * N2 - (kp1 * cmd + 2 * km1) * N3 + 3 * km1 * N4),
        ts * (kp1 * cmd * N3 - (3 * km1 + u1) * N4),
        ts * (u1 * N4 - u2 * NF),
        ts * (u2 * NF - u3 * NR),
    ]


# ---------------------------------------------------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------------------------------------------------
def test_constants_are_the_author_file_values_in_both_profiles(reg_human, reg_mouse):
    for reg in (reg_human, reg_mouse):
        k = tier_f_constants(reg.defaults(), 3.0)
        for name, value in {**SPEC_TABLE, **SPEC_NEUTRAL}.items():
            assert k[name] == value, name
        assert set(PARAM_NAMES) == set(SPEC_TABLE) | set(SPEC_NEUTRAL)
        assert all(f"fastF.{name}" in reg for name in PARAM_NAMES)


def test_initial_conditions_and_state_order(pF):
    assert STATE_NAMES == tuple(SPEC_IC) and len(STATE_NAMES) == 17
    y0 = initial_state(pF)
    assert y0.dtype == np.float64 and y0.tolist() == list(SPEC_IC.values())


def test_derived_constants(pF, k11):
    assert k11["V_K"] == pytest.approx(-74.8, abs=0.005)                     # SPEC 4.2: V_K = -74.8 mV
    assert k11["V_K"] == 23.537 * math.log(5.0 / 120.0)
    assert k11["G"] == 11.0 and k11["G_i"] == 11.0                           # no transport by default
    assert k11["J_GK"] == pytest.approx(0.0070 * 11.0 ** 1.7 / (11.0 ** 1.7 + 8.0 ** 1.7), rel=1e-15)
    assert tier_f_constants(pF, 0.0)["J_GK"] == 0.0


def test_module_reads_only_registered_names(reg_mouse):
    for module in (iom17, protocols):
        with open(module.__file__, encoding="utf-8") as handle:
            names = param_names_in_source(handle.read())
        assert all(name in reg_mouse for name in names), sorted(n for n in names if n not in reg_mouse)
    assert all(name in reg_mouse for name in iom17.FRONT_END_NAMES)
    assert all(source in reg_mouse for sources in iom17.SECRETION_SETS.values() for source in sources.values())


def test_secretion_sets_mods_and_clamps(pF):
    gsis = tier_f_constants(pF, 3.0, secretion="gsis")
    assert gsis["r3_bas"] == 0.0 and gsis["r20"] == 0.006                    # Chen 2008 original values
    assert gsis["r30"] == 1.205
    k = tier_f_constants(pF, 3.0, mods={"nu_SERCA": 0.5, "fastF.p_leak": 2.0, "r20": 1.2},
                         clamps=(Clamp("scale_param", "fastF.p_leak", 3.0), Clamp("set_param", "fastF.K_o", 30.0)))
    assert k["nu_SERCA"] == 0.175 and k["p_leak"] == pytest.approx(0.0012) and k["r20"] == pytest.approx(0.018)
    assert k["V_K"] == pytest.approx(23.537 * math.log(0.25))               # KCl 30 mM moves V_K to -32.6 mV
    # the mods of the audit (SPEC 4.2) all address constants
    audit = ("gbar_KATP", "k_tt", "g_Ca", "g_K", "nu_SERCA", "p_leak", "r20", "r30", "k_p1", "chi", "x_GK", "v_GK",
             "K_GK")
    up = tier_f_constants(pF, 7.0, mods={name: 1.2 for name in audit})
    base = tier_f_constants(pF, 7.0)
    assert all(up[name] == pytest.approx(1.2 * base[name]) for name in audit)


@pytest.mark.parametrize("kwargs, message", [
    (dict(secretion="fancy"), "secretion"),
    (dict(mods={"no_such": 2.0}), "not a Tier F constant"),
    (dict(mods={"V_K": 2.0}), "not a Tier F constant"),
    (dict(mods={"g_Ca": -1.0}), "admissible"),
    (dict(clamps=(Clamp("set_param", "fastF.K_o", 0.0),)), "admissible"),
    (dict(clamps=(Clamp("set_param", "slow.K_P", 1.0),)), "not a Tier F constant"),
])
def test_constants_reject_bad_input(pF, kwargs, message):
    with pytest.raises(TierFError, match=message):
        tier_f_constants(pF, 3.0, **kwargs)


def test_constants_need_one_cell(pF):
    two = pF.replace({"fastF.g_Ca": [1000.0, 900.0]})
    with pytest.raises(TierFError, match="one cell"):
        tier_f_constants(two, 3.0)
    assert tier_f_constants(pF.tile(3), 3.0) == tier_f_constants(pF, 3.0)    # equal rows are one cell
    with pytest.raises(TierFError, match="glucose"):
        tier_f_constants(pF, -1.0)


# ---------------------------------------------------------------------------------------------------------------------
# additions (SPEC 4.2: all neutral by default)
# ---------------------------------------------------------------------------------------------------------------------
def test_transport_front_end(pF):
    G = 11.0
    on = pF.replace({"fastF.transport_on": 1.0})
    k = tier_f_constants(on, G)
    hill = lambda g: g ** 1.7 / (g ** 1.7 + 8.0 ** 1.7)
    K_glut, V_glut = pF.scalar("fast.K_glut"), pF.scalar("fast.V_glut")
    # (R1): the root of the transporter balance V_glut [G/(K + G) - G_i/(K + G_i)] = hill(G_i) (SPEC 8.4.1)
    G_i = brentq(lambda g: V_glut * (G / (K_glut + G) - g / (K_glut + g)) - hill(g), 0.0, G, xtol=1e-14, rtol=1e-14)
    assert k["G_i"] == pytest.approx(G_i, rel=1e-12) and 0.9 * G < k["G_i"] < G
    assert k["J_GK"] == pytest.approx(0.0070 * hill(G_i), rel=1e-12)        # phi_G6PC2 = phi_ref, v_HK = 0
    # the same balance as Tier R: both tiers see the same intracellular glucose, also for a slow transporter
    for V in (V_glut, 5.0, 2.5):
        row = on.replace({"fast.V_glut": V})
        assert tier_f_constants(row, G)["G_i"] == pytest.approx(
            float(intracellular_glucose(G, row)[0, 0]), rel=2.0 * pF.scalar("num.glut_tol"))
    # G6PC2 knockout removes the futile cycle; a low-Km hexokinase adds flux at low glucose
    ko = tier_f_constants(on.replace({"fast.phi_G6PC2": 0.0}), G)
    assert 1.12 < ko["J_GK"] / k["J_GK"] < 1.0 / (1.0 - 0.12)                 # a little less: G_i falls with flux
    hk = tier_f_constants(on.replace({"fast.v_HK": 0.2}), 1.0)
    assert hk["J_GK"] > 5.0 * tier_f_constants(on, 1.0)["J_GK"]
    # slow transport limits intracellular glucose
    slow = tier_f_constants(on.replace({"fast.V_glut": 5.0}), G)
    assert slow["G_i"] < 0.8 * G and slow["J_GK"] < 0.9 * k["J_GK"]
    assert tier_f_constants(on, 0.0)["J_GK"] == 0.0


def test_additions_enter_where_the_spec_says(pF, k11):
    y = random_states(1, seed=3)[0]
    base = np.array(iom17_rhs(k11)(0.0, y.tolist()))
    V, ADP = y[0], y[5]
    # g_bg: I_bg = g_bg (V - V_K) in the voltage equation only
    bg = np.array(iom17_rhs(tier_f_constants(pF.replace({"fastF.g_bg": 10.0}), 11.0))(0.0, y.tolist()))
    assert bg[0] - base[0] == pytest.approx(-10.0 * (V - k11["V_K"]) / 5300.0, rel=1e-9)
    assert np.array_equal(bg[1:], base[1:])
    # chi multiplies ATP production in the ADP equation only
    chi = np.array(iom17_rhs(tier_f_constants(pF.replace({"fastF.chi": 0.8}), 11.0))(0.0, y.tolist()))
    J_prod = float(algebraic(y, k11)["J_prod"])
    assert chi[5] - base[5] == pytest.approx(0.2 * J_prod / 300000.0, rel=1e-9)
    assert np.array_equal(np.delete(chi, 5), np.delete(base, 5)) and ADP > 0.0
    # x_GK multiplies the glucokinase flux in the F6P equation only
    gk = np.array(iom17_rhs(tier_f_constants(pF.replace({"fastF.x_GK": 0.5}), 11.0))(0.0, y.tolist()))
    assert gk[6] - base[6] == pytest.approx(-0.3 * 0.5 * k11["J_GK"], rel=1e-9)
    assert np.array_equal(np.delete(gk, 6), np.delete(base, 6))


# ---------------------------------------------------------------------------------------------------------------------
# algebra: N10 (K(ATP) table, adenine conservation) and the transcription of the vector field
# ---------------------------------------------------------------------------------------------------------------------
def test_n10_katp_open_fraction_table(pF, k11):
    ADP = np.array([600.0, 700.0, 800.0, 900.0, 1000.0])
    g = 19700.0 * katp_open_fraction(ADP, k11)                               # gbar = 19700 pS (SPEC 9.1 N10)
    assert np.allclose(g, [113.7, 127.1, 144.0, 169.3, 261.4], atol=0.05)    # Appendix B.3
    assert np.round(g).tolist() == [114.0, 127.0, 144.0, 169.0, 261.0]
    # the published conductance scale that makes F08F an expected failure: about 0.2 nS at the resting ADP
    assert 26000.0 * float(katp_open_fraction(780.0, k11)) == pytest.approx(185.0, abs=5.0)
    # diazoxide (k_tt x10) opens the channel; the open fraction is a fraction
    diazoxide = tier_f_constants(pF, 11.0, clamps=(drug_clamp("diazoxide"),))
    grid = np.linspace(1.0, 1000.0, 400)
    assert np.all(katp_open_fraction(grid, diazoxide) > katp_open_fraction(grid, k11))
    assert np.all((katp_open_fraction(grid, k11) > 0.0) & (katp_open_fraction(grid, diazoxide) < 1.0))


def test_n10_adenine_conservation_is_exact(k11):
    ADP = np.linspace(0.5, 1000.0, 2001)                                     # radicand >= 0 up to A_tot / 3
    ATP, AMP = nucleotides(ADP, k11)
    assert np.max(np.abs(ATP + ADP + AMP - 3000.0)) < 1e-9
    assert np.allclose(AMP * ATP, ADP * ADP, rtol=1e-14)                     # adenylate kinase at equilibrium
    assert np.all(ATP >= ADP) and np.all(np.diff(ATP / ADP) < 0.0)
    # beyond A_tot / 3 the radicand is clamped at 0 as written (finite, no NaN)
    ATP_hi, AMP_hi = nucleotides(np.array([1000.0, 1200.0]), k11)
    assert ATP_hi.tolist() == [1000.0, 900.0] and np.all(np.isfinite(AMP_hi))
    # and on a simulated point the three pools add up to A_tot
    alg = algebraic(np.array([SPEC_IC[name] for name in STATE_NAMES]), k11)
    assert float(alg["ATP"] + alg["AMP"]) + 780.0 == pytest.approx(3000.0, abs=1e-9)


@pytest.mark.parametrize("G", [3.0, 11.0, 25.0])
def test_rhs_equals_the_author_file(pF, G):
    rhs = iom17_rhs(tier_f_constants(pF, G))
    for y in random_states(300, seed=int(G)):
        ours = np.array(rhs(0.0, y.tolist()))
        theirs = np.array(author_file_rhs(y.tolist(), G))
        assert np.allclose(ours, theirs, rtol=1e-10, atol=1e-16), np.max(np.abs(ours - theirs))
    y0 = [SPEC_IC[name] for name in STATE_NAMES]
    assert np.allclose(rhs(0.0, y0), author_file_rhs(y0, G), rtol=1e-12, atol=0.0)
    assert all(type(v) is float for v in rhs(0.0, y0))


def test_rhs_equals_the_printed_equations(pF):
    """The speed-arranged right-hand side against SPEC 4.2 assembled from ``algebraic`` (16 PFK weights)."""
    k = tier_f_constants(pF.replace({"fastF.g_bg": 7.0, "fastF.chi": 0.9, "fastF.transport_on": 1.0}), 9.0,
                         secretion="gsis", mods={"k_tt": 3.0})
    rhs = iom17_rhs(k)
    Y = random_states(200, seed=11).T
    a = algebraic(Y, k)
    V, n, c, c_er, c_md, ADP, F6P, FBP, af, N6, N5, N1, N2, N3, N4, NF, NR = Y
    root = np.sqrt(FBP)
    kc, ts = k["k_p1"] * c_md, 0.001
    printed = np.array([
        -(a["I_Ca"] + a["I_K"] + a["I_KCa"] + a["I_KATP"] + a["I_bg"]) / k["C_m"],
        (1.0 / (1.0 + np.exp((k["v_n"] - V) / k["s_n"])) - n) / k["tau_n"],
        k["f_ca"] * (-k["alpha"] * a["I_Ca"] - a["J_PMCA"] - a["J_SERCA"] + a["J_leak"]),
        k["f_ca"] * k["sigma_er"] * (a["J_SERCA"] - a["J_leak"]),
        k["f_ca"] * (-k["alpha"] * a["I_Ca"] / k["v_md"] - k["B_md"] * (c_md - c)),
        (a["J_hyd"] - a["J_prod"]) / k["tau_a"],
        0.3 * (a["J_GK"] - a["J_PFK"]),
        a["J_PFK"] - 0.5 * a["J_PDH"],
        (root / (root + k["k_af"]) - af) / k["tau_af"],
        ts * (a["r3"] + k["r_m2"] * N5 - (k["r_m3"] + a["r2"]) * N6),
        ts * (k["r_m1"] * N1 - (k["r1"] + k["r_m2"]) * N5 + a["r2"] * N6),
        ts * (-(3 * kc + k["r_m1"]) * N1 + k["k_m1"] * N2 + k["r1"] * N5),
        ts * (3 * kc * N1 - (2 * kc + k["k_m1"]) * N2 + 2 * k["k_m1"] * N3),
        ts * (2 * kc * N2 - (kc + 2 * k["k_m1"]) * N3 + 3 * k["k_m1"] * N4),
        ts * (kc * N3 - (3 * k["k_m1"] + k["u1"]) * N4),
        ts * (k["u1"] * N4 - k["u2"] * NF),
        ts * (k["u2"] * NF - k["u3"] * NR),
    ])
    fast = np.array([rhs(0.0, y.tolist()) for y in Y.T]).T
    assert np.allclose(fast, printed, rtol=1e-10, atol=1e-16)
    assert np.allclose(a["ISR"], 60.0 * 9.0 * 0.02 * NR, rtol=1e-15)        # ISR_F = 60 * 9 * u3 * NR


def test_rhs_clamps_fbp_and_the_radicand_at_zero(k11):
    rhs = iom17_rhs(k11)
    y = [SPEC_IC[name] for name in STATE_NAMES]
    y[7] = -1e-6                                                             # FBP slightly negative: sqrt(max(FBP, 0))
    out = rhs(0.0, y)
    assert all(math.isfinite(v) for v in out)
    assert out[8] == pytest.approx(-y[8] / 50000.0)
    y = [SPEC_IC[name] for name in STATE_NAMES]
    y[5] = 1100.0                                                            # ADP above A_tot / 3: radicand < 0
    assert all(math.isfinite(v) for v in rhs(0.0, y))


# ---------------------------------------------------------------------------------------------------------------------
# protocols
# ---------------------------------------------------------------------------------------------------------------------
def test_protocol_builders_use_the_registry_durations(pF):
    s = step(3.0, 11.0, pF)
    assert [(seg.minutes, seg.glucose_mM) for seg in s.segments] == [(60.0, 3.0), (80.0, 11.0)]
    assert s.total_min == 140.0 and s.boundaries_min == (0.0, 60.0, 140.0)
    assert s.window() == (60.0, 140.0) and s.window(-1, 30.0) == (110.0, 140.0) and s.window(0, 30.0) == (30.0, 60.0)
    assert s.windows(30.0) == ((30.0, 60.0), (110.0, 140.0))
    assert s.glucose_at(0.0) == 3.0 and s.glucose_at(60.0) == 11.0 and s.glucose_at(140.0) == 11.0
    # above 13 mM a step is limited to 40 min (F6P runaway, SPEC 4.2 point 3) unless asked otherwise
    assert step(3.0, 16.7, pF).segments[1].minutes == 40.0
    assert step(3.0, 16.7, pF, post_min=80.0).segments[1].minutes == 80.0
    assert step(3.0, 13.0, pF, pre_min=10.0).boundaries_min == (0.0, 10.0, 90.0)

    st = staircase(range(3, 14), pF)                                         # audit staircase of SPEC 7.8
    assert len(st.segments) == 12 and st.total_min == 60.0 + 11 * 80.0
    assert [seg.glucose_mM for seg in st.segments] == [3.0] + [float(g) for g in range(3, 14)]
    assert st.window(-1, pF.scalar("num.tierF_window_min")) == (910.0, 940.0)
    with pytest.raises(ValueError, match="no steady state above 13 mM"):
        staircase([11.0, 16.7], pF)
    assert staircase([11.0, 16.7], pF, allow_unsteady=True, equil_min=0.0, level_min=5.0).boundaries_min == (0, 5, 10)

    c = constant(1.0, 30.0)
    assert c.total_min == 30.0 and c.y0 is None and c.with_y0(range(17)).y0 == tuple(float(i) for i in range(17))
    assert c.then(10.0, 11.0).boundaries_min == (0.0, 30.0, 40.0)
    assert pickle.loads(pickle.dumps(st)) == st


def test_protocol_validation():
    with pytest.raises(ValueError, match="at least one segment"):
        Protocol(())
    for bad in (dict(minutes=0.0, glucose_mM=3.0), dict(minutes=-1.0, glucose_mM=3.0),
                dict(minutes=1.0, glucose_mM=-0.1), dict(minutes=math.inf, glucose_mM=3.0),
                dict(minutes=1.0, glucose_mM=math.nan)):
        with pytest.raises(ValueError):
            Segment(**bad)
    with pytest.raises(TypeError):
        Segment(1.0, 3.0, clamps=(("set_param", "fastF.K_o", 30.0),))
    with pytest.raises(ValueError, match="finite"):
        Protocol((Segment(1.0, 3.0),), y0=(math.nan,) * 17)
    with pytest.raises(ValueError, match="kind"):
        Clamp("remove_cells", "fastF.K_o", 1.0)
    with pytest.raises(ValueError, match="registry name"):
        Clamp("set_param", "K_o", 1.0)
    with pytest.raises(ValueError):
        constant(3.0, 10.0).window(0, 11.0)
    with pytest.raises(ValueError):
        constant(3.0, 10.0).glucose_at(11.0)


def test_with_clamp_splits_segments(pF):
    base = step(3.0, 11.0, pF)
    clamp = Clamp("scale_param", "fastF.g_Ca", 0.1)
    whole = base.with_clamp(clamp)
    assert whole.boundaries_min == base.boundaries_min and all(seg.clamps == (clamp,) for seg in whole.segments)
    late = base.with_clamp(clamp, from_min=60.0)
    assert late.boundaries_min == base.boundaries_min
    assert [seg.clamps for seg in late.segments] == [(), (clamp,)]
    pulse = base.with_clamp(clamp, from_min=70.0, to_min=100.0)
    assert pulse.boundaries_min == (0.0, 60.0, 70.0, 100.0, 140.0)
    assert [seg.clamps for seg in pulse.segments] == [(), (), (clamp,), ()]
    assert [seg.glucose_mM for seg in pulse.segments] == [3.0, 11.0, 11.0, 11.0]
    second = pulse.with_clamp(Clamp("set_param", "fastF.K_o", 30.0), from_min=30.0, to_min=80.0)
    assert second.boundaries_min == (0.0, 30.0, 60.0, 70.0, 80.0, 100.0, 140.0)
    assert [len(seg.clamps) for seg in second.segments] == [0, 1, 1, 2, 1, 0]
    assert second.total_min == base.total_min
    for window in ((-1.0, 10.0), (50.0, 50.0), (10.0, 150.0)):
        with pytest.raises(ValueError):
            base.with_clamp(clamp, from_min=window[0], to_min=window[1])


def test_drug_clamps_are_the_tier_f_twins_of_spec_4_5(pF):
    expected = {"sulfonylurea": ("scale_param", "fastF.gbar_KATP", 0.02),
                "diazoxide": ("scale_param", "fastF.k_tt", 10.0),
                "nifedipine": ("scale_param", "fastF.g_Ca", 0.1),
                "thapsigargin": ("scale_param", "fastF.nu_SERCA", 0.02),
                "kcl": ("set_param", "fastF.K_o", 30.0)}
    for drug, (kind, name, value) in expected.items():
        assert drug_clamp(drug) == Clamp(kind, name, value)
        tier_f_constants(pF, 3.0, clamps=(drug_clamp(drug),))                # every twin addresses a constant
    with pytest.raises(ValueError, match="no Tier F clamp"):
        drug_clamp("glp1")
    with pytest.raises(ValueError, match="unknown drug"):
        drug_clamp("aspirin")
    treated = with_drug(step(3.0, 16.7, pF), "nifedipine", from_min=60.0)
    assert [seg.clamps for seg in treated.segments] == [(), (drug_clamp("nifedipine"),)]


# ---------------------------------------------------------------------------------------------------------------------
# integration
# ---------------------------------------------------------------------------------------------------------------------
def test_integration_is_solve_ivp_lsoda_step_for_step(pF, k11):
    """SPEC 4.2 numerics: solve_ivp(method="LSODA", rtol=1e-6, atol=1e-9, max_step=200) on its own time points."""
    res = simulate_tier_f(pF, constant(11.0, 0.5))
    rhs = iom17_rhs(k11)
    sol = solve_ivp(lambda t, y: rhs(t, y.tolist()), (0.0, 0.5 * MS_PER_MIN), initial_state(pF), method="LSODA",
                    rtol=1e-6, atol=1e-9, max_step=200.0)
    assert sol.success and np.array_equal(res.t_ms, sol.t) and np.array_equal(res.y, sol.y)
    assert res.stats["nfev"] == sol.nfev and res.stats["n_steps"] == sol.t.size - 1
    assert all(type(v) is int for v in res.stats.values()) and res.stats["njev"] > 0
    assert pickle.loads(pickle.dumps(res)).y.shape == res.y.shape
    assert res.names == STATE_NAMES and res.y.dtype == np.float64 and res.y.shape == (17, res.t_ms.size)
    assert np.array_equal(res["c_er"], res.y[3]) and np.array_equal(res.y_final, res.y[:, -1])
    assert res.t_min[-1] == 0.5
    # explicit solver settings override the registry defaults
    loose = simulate_tier_f(pF, constant(11.0, 0.5), rtol=1e-4, atol=1e-7, max_step_ms=1e6)
    assert loose.stats["n_steps"] < res.stats["n_steps"]
    slow_states = [STATE_NAMES.index(name) for name in ("c_er", "ADP", "F6P", "N6")]
    assert np.allclose(loose.y_final[slow_states], res.y_final[slow_states], rtol=1e-3)


def test_segments_recording_and_restart(pF, y_eq):
    """A protocol in pieces equals the protocol in one go; recording a part does not change the run."""
    two = Protocol((Segment(4.0, 3.0), Segment(6.0, 5.0)), y0=y_eq)
    full = simulate_tier_f(pF, two)
    (a0, a1), (b0, b1) = full.slices
    assert a0 == 0 and a1 == b0 and b1 == full.t_ms.size
    assert full.t_ms[a1 - 1] == full.t_ms[b0] == 4.0 * MS_PER_MIN            # the boundary is stored twice
    assert np.array_equal(full.y[:, a1 - 1], full.y[:, b0]) and np.all(np.diff(full.t_ms) >= 0.0)
    assert [k["G"] for k in full.constants] == [3.0, 5.0]
    first = simulate_tier_f(pF, Protocol((Segment(4.0, 3.0),), y0=y_eq))
    second = simulate_tier_f(pF, Protocol((Segment(6.0, 5.0),), y0=tuple(first.y_final)))
    assert np.array_equal(second.y_final, full.y_final)
    assert np.array_equal(second.y, full.y[:, b0:]) and np.allclose(second.t_ms + 4.0 * MS_PER_MIN, full.t_ms[b0:])
    tail = simulate_tier_f(pF, two, record_from_min=7.0)
    assert np.array_equal(tail.y_final, full.y_final) and tail.slices[0] == (0, 0)
    keep = full.t_ms >= 7.0 * MS_PER_MIN
    assert np.array_equal(tail.t_ms, full.t_ms[keep]) and np.array_equal(tail.y, full.y[:, keep])
    assert same_summary(summarize(tail, (7.0, 10.0)), summarize(full, (7.0, 10.0)))
    with pytest.raises(ValueError, match="no recorded time span"):
        summarize(tail, (0.0, 5.0))
    alg = full.algebraic()
    assert alg["J_GK"][0] == full.constants[0]["J_GK"] and alg["J_GK"][-1] == full.constants[1]["J_GK"]
    assert all(v.shape == full.t_ms.shape for v in alg.values())


def test_guard_rails(pF, y_eq):
    with pytest.raises(TierFError, match="17 finite values"):
        simulate_tier_f(pF, constant(3.0, 1.0).with_y0((0.0,) * 5))
    with pytest.raises(TierFError, match="step budget"):
        simulate_tier_f(pF, constant(3.0, 5.0), max_steps=50)
    no_atp = list(y_eq)
    no_atp[5] = 3000.0                                                       # ADP = A_tot: no ATP left, AMP = ADP^2 / 0
    with pytest.raises(TierFError, match="right-hand side failed"):
        simulate_tier_f(pF, constant(3.0, 1.0).with_y0(no_atp))
    with pytest.raises(TierFError, match="secretion"):
        simulate_tier_f(pF, constant(3.0, 1.0), secretion="none")
    with pytest.raises(TierFError, match="admissible"):
        simulate_tier_f(pF, constant(3.0, 1.0), mods={"C_m": 0.0})


def test_check_ranges(pF, y_eq):
    res = simulate_tier_f(pF, Protocol((Segment(1.0, 11.0), Segment(1.0, 16.7)), y0=y_eq))
    assert check_ranges(res) == []
    found = check_ranges(res, ranges={"c": (0.0, 0.01), "F6P": (0.0, 1.0)})
    assert sum("c in" in line for line in found) == 2
    # F6P is excluded from range checks above 13 mM (SPEC 4.2 point 3), not below
    assert [line for line in found if "F6P" in line] == [line for line in found if "11 mM" in line and "F6P" in line]
    assert len([line for line in found if "F6P" in line]) == 1
    bad = list(y_eq)
    bad[5] = 1050.0                                                          # ADP above A_tot / 3
    assert any("ADP" in line for line in check_ranges(simulate_tier_f(pF, constant(3.0, 0.01).with_y0(bad))))


# ---------------------------------------------------------------------------------------------------------------------
# F01 and the silent rows of the regression table (N10)
# ---------------------------------------------------------------------------------------------------------------------
def test_f01_no_activity_at_basal_glucose(pF, equil):
    """F01 (mouse): 30 min at 1-3 mM -> mean V in -75..-62 mV, no spikes. Appendix B.3: -64.0 mV, -65.2..-61.6."""
    s = summarize(equil, (30.0, 60.0))
    assert -75.0 <= s["V_mean"] <= -62.0 and s["n_spikes"] == 0.0 and s["PF"] == 0.0 and s["n_bursts"] == 0.0
    assert s["V_mean"] == pytest.approx(-64.0, abs=0.1)
    assert s["V_min"] == pytest.approx(-65.2, abs=0.1) and s["V_max"] == pytest.approx(-61.6, abs=0.1)
    assert s["t_from_min"] == pytest.approx(30.0, abs=0.01) and s["t_to_min"] == 60.0
    low = summarize(simulate_tier_f(pF, constant(1.0, 60.0), record_from_min=30.0), (30.0, 60.0))
    assert -75.0 <= low["V_mean"] <= -62.0 and low["n_spikes"] == 0.0 and low["V_max"] < -55.0
    assert check_ranges(equil) == []


def test_n10_regression_row_3mM_with_the_stated_protocol(equil, silent_rows):
    """Row 3 mM of the table of SPEC 4.2 with the protocol the SPEC states for every row: equilibrate 60 min at
    3 mM, then 80 min at the level, average the last 30 min. Sub-threshold oscillation, no activity."""
    row = silent_rows[3.0]
    assert_table_row(row)
    assert row["t_to_min"] == 80.0 and row["t_from_min"] == pytest.approx(50.0, abs=0.01)
    assert row["PF"] == 0.0 and row["n_spikes"] == 0.0 and math.isnan(row["period_s"])
    assert row["V_min"] == pytest.approx(-65.2, abs=0.1) and row["V_max"] == pytest.approx(-61.6, abs=0.1)
    assert row["c_min"] == pytest.approx(0.055, abs=0.001) and row["c_max"] == pytest.approx(0.061, abs=0.001)
    assert row["ISR"] == pytest.approx(54.9, abs=0.1)                        # prototype, same protocol: 54.906
    assert row["min_state"] > 0.0                                            # smallest state is the N4 pool, about 4e-5
    assert row["g_KATP"] == pytest.approx(210.0, abs=15.0)                   # 0.21 nS (SPEC decision 1)
    # not stationary: F6P still moves over the window and <J_PDH> = 2 J_GK does not close (SPEC 4.2: no entry)
    assert abs(row["F6P_end"] - row["F6P_start"]) > 5.0 and 0.02 < abs(row["flux_ratio"] - 1.0) < 0.10
    # the number printed before SPEC 8.4.1 (ISR 50.3) was the 30-60 min window of the equilibration run: the
    # granule pools are still filling there (the file's initial pools are not the 3 mM steady state)
    early = summarize(equil, (30.0, 60.0))
    assert early["ISR"] == pytest.approx(50.3, abs=0.1) and row["ISR"] > 1.08 * early["ISR"]
    assert abs(early["c_mean"] - row["c_mean"]) < 5e-4 and abs(early["c_er_mean"] - row["c_er_mean"]) < 1.0


@pytest.fixture(scope="module")
def silent_rows(pF):
    """The silent levels 3 mM (sub-threshold oscillation), 4.5 and 5 mM (steady) with the protocol of SPEC 4.2
    (one process)."""
    return {row["G"]: row for row in dose_response(pF, [3.0, 4.5, 5.0])}


def test_n10_regression_rows_and_flux_identity_at_silent_levels(silent_rows):
    for G, V_steady in ((4.5, -63.4), (5.0, -63.0)):
        row = silent_rows[G]
        assert_table_row(row)
        assert row["flux_ratio"] == pytest.approx(1.0, abs=1e-6)             # <J_PDH> = 2 J_GK at a steady state
        assert row["V_mean"] == pytest.approx(V_steady, abs=0.05) and row["V_max"] - row["V_min"] < 1e-3
        assert row["n_spikes"] == 0.0 and math.isnan(row["period_s"])
        assert row["F6P_end"] == pytest.approx(row["F6P_start"], rel=1e-6)
        assert row["t_to_min"] == 80.0 and row["t_from_min"] == pytest.approx(50.0, abs=0.01)


def test_dose_response_is_independent_of_worker_count(pF, silent_rows):
    rows = dose_response(pF, [5.0, 4.5], workers=2)
    assert [row["G"] for row in rows] == [5.0, 4.5]
    assert same_summary(rows[0], silent_rows[5.0]) and same_summary(rows[1], silent_rows[4.5])
    with pytest.raises(ValueError, match="window_min"):
        dose_response(pF, [5.0], level_min=10.0, window_min=20.0)


def test_summarize_bursts_spikes_and_whole_periods(pF, k11):
    """Burst bookkeeping on a synthetic voltage trace: 40 s bursts of 1 Hz spikes every 100 s."""
    t = np.arange(0.0, 400e3, 50.0)
    phase = t % 100e3
    V = np.where((phase >= 20e3) & (phase < 60e3) & ((phase % 1e3) < 500.0), -30.0, -65.0)
    y = np.tile(np.array([SPEC_IC[name] for name in STATE_NAMES])[:, None], (1, t.size))
    y[0] = V
    res = iom17.TierFResult(t_ms=t, y=y, names=STATE_NAMES, protocol=constant(11.0, 400e3 / MS_PER_MIN),
                            secretion="published", constants=(k11,), slices=((0, t.size),), y_final=y[:, -1],
                            V_active=pF.scalar("num.tierF_V_active"), G_steady_max=13.0, stats={})
    s = summarize(res, (0.0, 400e3 / MS_PER_MIN))
    # a burst is counted when activity resumes after a silent gap > 3 s inside the window: cycles 2, 3 and 4
    assert s["n_bursts"] == 3.0 and s["n_spikes"] == 160.0 and s["period_s"] == pytest.approx(100.0)
    assert s["PF"] == pytest.approx(0.2, abs=1e-3) and s["V_max"] == -30.0 and s["V_min"] == -65.0
    whole = summarize(res, (0.0, 400e3 / MS_PER_MIN), whole_periods=True)       # first to last burst start
    assert whole["t_from_min"] == pytest.approx(120e3 / MS_PER_MIN, abs=1e-3)
    assert whole["t_to_min"] == pytest.approx(320e3 / MS_PER_MIN, abs=1e-3)
    assert whole["PF"] == pytest.approx(0.2, abs=1e-3)
    # the 60 s of silence between bursts are no gap for a longer gap setting
    assert summarize(res, (0.0, 400e3 / MS_PER_MIN), burst_gap_s=70.0)["n_bursts"] == 0.0


def test_activity_threshold_ignores_the_window_at_4mM():
    G = sorted(RUNV_TABLE)
    PF = [RUNV_TABLE[g][0] for g in G]
    assert activity_threshold(G, PF) == 6.0                                  # F02 (F): 6 mM, not 4 mM
    assert activity_threshold(G[::-1], PF[::-1]) == 6.0
    assert activity_threshold(G, PF, pf_min=0.3) == 13.0
    assert math.isnan(activity_threshold([3.0, 5.0], [0.2, 0.0]))


# ---------------------------------------------------------------------------------------------------------------------
# drug clamps on the model (short runs; the acceptance windows F20-F25 belong to the validation unit)
# ---------------------------------------------------------------------------------------------------------------------
def test_kcl_and_thapsigargin_clamps_act_on_the_cell(pF, y_eq, equil):
    basal = summarize(equil, (30.0, 60.0))
    kcl = simulate_tier_f(pF, with_drug(constant(3.0, 3.0), "kcl").with_y0(y_eq))
    s = summarize(kcl, (2.0, 3.0))
    assert kcl.constants[0]["V_K"] == pytest.approx(-32.63, abs=0.01)
    # depolarised and Ca up. The published set settles at -19.5 mV, above the F22 window (-45..-25 mV), and its
    # cytosolic Ca keeps rising because Ca entry at that potential exceeds the maximal PMCA rate (module docstring)
    assert s["V_mean"] == pytest.approx(-19.5, abs=0.5) and s["V_max"] - s["V_min"] < 0.1
    assert s["c_mean"] > 2.0 * basal["c_mean"] and s["ISR"] > 2.0 * basal["ISR"]
    assert check_ranges(kcl) == []                                           # V moves into (V_K, V_Ca) from below
    assert any("c in" in line for line in check_ranges(kcl, ranges={"c": (0.0, 5.0)}))
    tg = simulate_tier_f(pF, with_drug(constant(3.0, 5.0), "thapsigargin").with_y0(y_eq))
    assert tg.y_final[3] < 0.2 * basal["c_er_mean"]                          # F24: ER Ca below 20% of control
    assert tg.y_final[2] > 0.0 and check_ranges(tg) == []


def test_gsis_set_lowers_basal_secretion(pF):
    published = simulate_tier_f(pF, constant(3.0, 40.0), record_from_min=30.0)
    gsis = simulate_tier_f(pF, constant(3.0, 40.0), secretion="gsis", record_from_min=30.0)
    assert gsis.secretion == "gsis" and gsis.constants[0]["r3_bas"] == 0.0
    assert summarize(gsis, (30.0, 40.0))["ISR"] < 0.8 * summarize(published, (30.0, 40.0))["ISR"]


# ---------------------------------------------------------------------------------------------------------------------
# slow: the bursting rows of the regression table (Appendix B; about 4 CPU-minutes)
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def table_rows(pF):
    levels = [g for g in sorted(RUNV_TABLE) if g not in (3.0, 4.5, 5.0)]         # those are in ``silent_rows``
    rows = dose_response(pF, levels, workers=min(4, os.cpu_count() or 1))
    return {row["G"]: row for row in rows}


@pytest.mark.slow
def test_n10_regression_table_3_to_25mM(table_rows, silent_rows):
    """Every row of the regression table of SPEC 4.2, 3 to 25 mM, each with the stated protocol."""
    rows = {**table_rows, **silent_rows}
    assert sorted(rows) == sorted(RUNV_TABLE) and min(rows) == 3.0 and max(rows) == 25.0
    for row in rows.values():
        assert_table_row(row)
    G = sorted(rows)
    PF = [rows[g]["PF"] for g in G]
    # 1. slow bursts from 6 mM: period about 4 min, spikes peaking near -21 mV, Ca between 0.07 and 0.19 uM
    for g in (6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 13.0, 16.7):
        assert 120.0 <= rows[g]["period_s"] <= 420.0                         # F06 slow mode: 2-7 min
        assert rows[g]["V_max"] == pytest.approx(-20.9, abs=0.2) and rows[g]["V_min"] == pytest.approx(-66.5, abs=1.0)
        assert 0.06 < rows[g]["c_min"] < rows[g]["c_max"] < 0.20
    # 2. no continuous activity: PF saturates at 0.33 (F05 fails in Tier F by construction of the published model)
    assert max(PF) < 0.36 and rows[25.0]["PF"] - rows[15.0]["PF"] < 0.01
    # 3. F6P has no steady state above 13 mM: it keeps rising and the flux identity fails
    for g in (15.0, 16.7, 20.0, 25.0):
        assert rows[g]["F6P_end"] > rows[g]["F6P_start"] > 300.0 and rows[g]["flux_ratio"] < 0.985
    assert rows[25.0]["flux_ratio"] < rows[20.0]["flux_ratio"] < rows[16.7]["flux_ratio"] < rows[15.0]["flux_ratio"]
    # 4. window of activity at 4 mM (two bursts per 30 min), silence at 4.5-5.5 mM, threshold 6 mM (F02, Tier F)
    assert rows[4.0]["n_bursts"] == 2.0 and rows[5.5]["PF"] == 0.0 and rows[3.5]["PF"] == 0.0
    assert activity_threshold(G, PF) == 6.0
    # 5. stimulated / basal secretion 2.41 against the 3 mM row (54.9); ATP/ADP nearly flat
    assert rows[16.7]["ISR"] / rows[3.0]["ISR"] == pytest.approx(2.41, abs=0.03)
    assert all(1.94 <= rows[g]["ATP_ADP"] <= 2.13 for g in G)


@pytest.mark.slow
def test_n10_flux_identity_at_bursting_levels(table_rows):
    """<J_PDH> = 2 J_GK within 2% at 9, 10, 11, 13 mM (N10); measured within 0.3% over the fixed 30-min window."""
    for g in (9.0, 10.0, 11.0, 13.0):
        assert abs(table_rows[g]["flux_ratio"] - 1.0) < 0.02, (g, table_rows[g]["flux_ratio"])
    for g in (6.0, 7.0, 8.0):                                                # window effect: up to 2.3% (6-7 bursts)
        assert abs(table_rows[g]["flux_ratio"] - 1.0) < 0.035, (g, table_rows[g]["flux_ratio"])


@pytest.mark.slow
def test_flux_identity_over_whole_periods_and_staircase_window(pF, y_eq):
    """Averaging over an integer number of bursts removes the window effect at 7 mM (SPEC 4.2)."""
    protocol = Protocol((Segment(80.0, 7.0),), y0=y_eq)
    res = simulate_tier_f(pF, protocol, record_from_min=40.0)
    fixed = summarize(res, protocol.window(-1, 30.0))
    full = summarize(res, (40.0, 80.0))
    whole = summarize(res, (40.0, 80.0), whole_periods=True)
    assert abs(whole["flux_ratio"] - 1.0) < 0.01 and abs(whole["flux_ratio"] - 1.0) <= abs(fixed["flux_ratio"] - 1.0)
    assert whole["t_to_min"] - whole["t_from_min"] == pytest.approx(
        (full["n_bursts"] - 1.0) * full["period_s"] / 60.0, rel=0.05)
    assert check_ranges(res) == []
