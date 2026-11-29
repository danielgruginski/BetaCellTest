"""Engine tests (build unit U8): reference normalisation, kernel, simulate, margins, evaluate.

SPEC test ids covered here: N02 (fixed point), N03 (step-size convergence), N04 (explicit-gamma instability),
N07 (batch independence, per-row solver fall-back), plus the regression values of Appendix B.4 (human K = 1 and
K = 3, mouse K = 1) with the tolerances stated there: glucose and insulin 1%; cell number, ``Id``, store 0.02;
margins 0.05; event times 0.1 y (human) / 0.5 week (mouse); reference constants to the printed digits.

Genotypes come from the REAL gene catalog through ``genes.compose.compose``.

Cost: the default tests share two 40-year batches (K = 1 and K = 3); everything that needs the full ladder with
bisection, the explicit 0.5-day reference run or a batch of 2000 evaluations is marked ``slow``.
"""
from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest

from betacell.config import config_from_mapping
from betacell.engine import margins as margins_module
from betacell.engine.evaluate import EngineEvaluator, evaluate
from betacell.engine.kernel import check_invariants, init_state, step
from betacell.engine.margins import critical_margins, ladder_margins, scenario_environment
from betacell.engine.reference import calibrate_reference, wild_type_rows
from betacell.engine.simulate import record_times, simulate
from betacell.genes.catalog import load_catalog
from betacell.genes.compose import compose
from betacell.genes.genotype import parse_genotype
from betacell.organism.environment import drug_event, env_at, load_scenario
from betacell.params import ParamSet
from betacell.screen.runner import CatalogBackend, ScreenError, run_screen
from betacell.screen.store import RunStore
from betacell.types import (EVAL_FLAG_KEYS, EVAL_STD_KEYS, OUTCOME_CLASSES, Event, EvalResult, SlowState)

WEEK_Y = 7.0 / 365.0

# genotype strings of the catalog (SPEC 6.6) used below
GCK_HET = "GCK:GCK_lof/+"
KATP_STRONG = "KCNJ11:KCNJ11_gof_strong/+"
KATP_MILD = "KCNJ11:KCNJ11_gof_mild/+"
NRF2_RED = "NFE2L2:NFE2L2_red/+"
PAIR = "KCNJ11:KCNJ11_gof_mild/+ | NFE2L2:NFE2L2_red/+"
INS_MIS = "INS:INS_misfold/+"
INS_MIS_CHOP = "INS:INS_misfold/+ | DDIT3:DDIT3_null/DDIT3_null"
PERK_HOM = "EIF2AK3:EIF2AK3_lof/EIF2AK3_lof"
GLUT_HET = "SLC2A2:SLC2A2_lof/+"                 # fast.V_glut x0.5
GLUT_HOM = "SLC2A2:SLC2A2_lof/SLC2A2_lof"        # fast.V_glut x0.05: transport no longer far above phosphorylation
WFS1_HOM = "WFS1:WFS1_lof/WFS1_lof"
ZNT8_HET = "SLC30A8:SLC30A8_lof/+"
SU = "+SU"                                      # suffix: sulfonylurea clamp (drug table) on top of the genotype

LADDER_S = (1.0, 1.41, 2.0, 2.83, 4.0, 5.66, 8.0, 11.3, 16.0)       # the S_target values of Appendix B.4
PANEL_RECORDS = ("G_fast", "I_fast", "B", "C", "Bp", "Id", "h", "rho", "gamma", "s_ER", "X", "Mh")


# ---------------------------------------------------------------------------------------------------------------------
# helpers and shared runs
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def human(reg_human):
    """Human wild type at the SPEC defaults, the catalog, and the references for K = 1 and K = 3."""
    p = reg_human.defaults()
    return SimpleNamespace(reg=reg_human, p=p, cat=load_catalog(registry=reg_human),
                           ref={K: calibrate_reference(p, K) for K in (1, 3)})


def genotype_rows(h, genotypes, base: ParamSet | None = None) -> ParamSet:
    """Composed parameter rows of genotype strings (``"wt"`` = reference; suffix ``+SU`` = sulfonylurea clamp)."""
    base = h.p if base is None else base
    plain = [g.removesuffix(SU) for g in genotypes]
    p, report = compose(base, [parse_genotype(g) for g in plain], h.cat)
    assert not report.flags["clipped"].any()
    if p.n != len(plain):
        p = p.tile(len(plain))
    drug = drug_event("sulfonylurea")
    factor = np.array([drug.value if g.endswith(SU) else 1.0 for g in genotypes])
    return p.scale({drug.name: factor})


def run_panel(h, K: int, rows):
    """One 40-year batch: ``rows`` = (label, genotype, S_target). Records every 73 days (0.2 y)."""
    p = genotype_rows(h, [g for _, g, _ in rows])
    env = load_scenario("REF", "human", len(rows), registry=h.reg).with_changes(
        S_target=np.array([s for _, _, s in rows]))
    tr = simulate(p, env, ref=h.ref[K], record=PANEL_RECORDS, record_every_d=73.0)
    index = {label: i for i, (label, _, _) in enumerate(rows)}
    assert len(index) == len(rows)
    return SimpleNamespace(tr=tr, index=index, t=tr.t_years, h0=h.p.scalar("slow.h0"))


def at(panel, label: str, name: str, t_years: float) -> float:
    """Record ``name`` of row ``label`` at time ``t_years`` (linear interpolation between records)."""
    return float(np.interp(t_years, panel.t, panel.tr.records[name][:, panel.index[label]]))


def events(panel, label: str) -> tuple[float, float]:
    i = panel.index[label]
    return float(panel.tr.t_dx7[i]), float(panel.tr.t_dx11[i])


def bracket(label: str, genotype: str, margin: float) -> list[tuple[str, str, float]]:
    """Two ladder points 0.047 below and above a printed margin: no event at the lower, event at the upper one
    is the statement "the margin agrees within 0.05"."""
    return [(f"{label}-", genotype, 2.0 ** (margin - 0.047)), (f"{label}+", genotype, 2.0 ** (margin + 0.047))]


@pytest.fixture(scope="module")
def panel_k1(human):
    rows = [(f"wt@{s:g}", "wt", s) for s in LADDER_S]
    rows += bracket("wt_M", "wt", 2.234)
    rows += [(g, g, 1.0) for g in (GCK_HET, KATP_STRONG, KATP_STRONG + SU, INS_MIS, INS_MIS_CHOP, PERK_HOM, WFS1_HOM,
                                   ZNT8_HET)]
    rows += [("GCK@STD", GCK_HET, 2.0)]
    rows += bracket("znt8_M11", ZNT8_HET, 2.359) + bracket("mild_M11", KATP_MILD, 1.953)
    rows += bracket("nrf2_M11", NRF2_RED, 1.984) + bracket("pair_M11", PAIR, 1.016)
    # the transport lesion (SPEC 8.4.1 item 5): S = 1, the lowest ladder level, STD, and the margin brackets
    rows += [(GLUT_HET, GLUT_HET, 1.0), (GLUT_HOM, GLUT_HOM, 1.0), ("glut_hom@0.5", GLUT_HOM, 0.5),
             ("glut_hom@STD", GLUT_HOM, 2.0)]
    rows += bracket("glut_het_M11", GLUT_HET, 2.297) + bracket("glut_hom_M11", GLUT_HOM, 3.484)
    return run_panel(human, 1, rows)


@pytest.fixture(scope="module")
def panel_k3(human):
    rows = [(f"wt@{s:g}", "wt", s) for s in LADDER_S]
    rows += bracket("wt_M", "wt", 2.172)
    rows += [(g, g, 1.0) for g in (GCK_HET, KATP_STRONG, INS_MIS, INS_MIS_CHOP, PERK_HOM, WFS1_HOM)]
    return run_panel(human, 3, rows)


def short(p: ParamSet, years: float) -> ParamSet:
    """``p`` with a short horizon (a run-level override that the ladders honour)."""
    return p.replace({"num.horizon_y": years})


def assert_same_result(a: EvalResult, b: EvalResult) -> None:
    """Bitwise equality of two EvalResults (NaN = NaN)."""
    for name in ("M7", "c7", "M11", "c11", "nonmonotone"):
        np.testing.assert_array_equal(getattr(a.margin, name), getattr(b.margin, name), err_msg=name)
    np.testing.assert_array_equal(a.M_imm, b.M_imm)
    np.testing.assert_array_equal(a.c_imm, b.c_imm)
    assert set(a.std) == set(b.std) and set(a.flags) == set(b.flags)
    for key in a.std:
        np.testing.assert_array_equal(a.std[key], b.std[key], err_msg=key)
    for key in a.flags:
        np.testing.assert_array_equal(a.flags[key], b.flags[key], err_msg=key)


# ---------------------------------------------------------------------------------------------------------------------
# reference normalisation (SPEC 4.6)
# ---------------------------------------------------------------------------------------------------------------------
def test_reference_constants_match_spec_4_6(p, profile, runv_reference, printed_close):
    """Regression values of SPEC 4.6 (RUN-V), "to the printed digits, last digit +-1", K = 3."""
    ref = calibrate_reference(p, 3)
    for name, (printed, digit) in runv_reference[profile].items():
        value = float(getattr(ref, name)[0, 0])
        assert printed_close(value, printed, digit), (name, value, printed)
    assert ref.K == 3 and ref.rho_norm.shape == (1, 3) and ref.wt is p
    np.testing.assert_allclose(ref.w.sum(), 1.0)
    np.testing.assert_allclose(ref.ROS_ref, 1.0)
    # rho_norm balances replication against the reference hazard of each class (S10: rho = h at reference)
    assert ref.rho_norm[0, 1] == pytest.approx(1.0, abs=1e-3)
    assert ref.rho_norm[0, 0] > ref.rho_norm[0, 1] > ref.rho_norm[0, 2] > 0.0


def test_reference_rows_are_independent_and_follow_their_member(reg_human):
    """One Reference row per member; a member's constants do not depend on the other rows of the call."""
    p = reg_human.defaults()
    members = p.replace({"org.G_fast_ref": [5.0, 5.3, 4.7], "fast.kappa": [16.0, 18.0, 14.0]})
    ref = calibrate_reference(members, 1)
    alone = calibrate_reference(members.take([1]), 1)
    for name in ref.ROW_FIELDS + ("rho_norm",):
        np.testing.assert_array_equal(getattr(ref, name)[1], getattr(alone, name)[0], err_msg=name)
    assert ref.I_ref[1, 0] < ref.I_ref[0, 0] < ref.I_ref[2, 0]        # a higher set-point needs less insulin
    np.testing.assert_array_equal(calibrate_reference(p, 1).kappa_I, ref.kappa_I[:1])
    with pytest.raises(ValueError, match="K must be"):
        calibrate_reference(p, 0)


def test_wild_type_rows_copy_environment_and_numerics_only(human):
    rows = genotype_rows(human, ["wt", GCK_HET]).replace({"env.E": [0.0, 0.25], "num.horizon_y": 3.0})
    wt = wild_type_rows(rows, human.ref[1])
    assert wt.n == 2 and wt.scalar("fast.v_GK") == 1.0 and wt.scalar("num.horizon_y") == 3.0
    np.testing.assert_array_equal(wt["env.E"][:, 0], [0.0, 0.25])
    # out-of-cell and start-value GENE HANDLES are genotype, not environment: the wild type keeps its own
    # (SPEC 5.1 "the same member's wild-type run"; an INSR-like or developmental allele must not move its control)
    handles = {"env.S_mult": 2.0, "env.E_add": 0.4, "env.FFA_add": 0.3, "init.B0": 0.5, "org.G_ren": 7.0}
    wt2 = wild_type_rows(rows.replace(handles), human.ref[1])
    for name in handles:
        assert wt2.scalar(name) == human.p.scalar(name), name
    bare = human.ref[1].take([0])
    object.__setattr__(bare, "wt", None)
    with pytest.raises(ValueError, match="wild-type rows"):
        wild_type_rows(rows, bare)


# ---------------------------------------------------------------------------------------------------------------------
# N02: the wild type is a fixed point
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("K", [1, 3])
def test_n02_fixed_point_human_40_years(K, panel_k1, panel_k3):
    """N02: every state within 1e-4 of reference after 40 y at 5-day steps (measured: exactly at reference)."""
    panel = panel_k1 if K == 1 else panel_k3
    i = panel.index["wt@1"]
    st: SlowState = panel.tr.final
    for name in ("C", "Bp", "s_ER", "X", "Mh", "Id"):
        assert np.abs(getattr(st, name)[i] - 1.0).max() < 1e-4, name
    assert np.abs(st.gamma[i]).max() < 1e-4
    assert st.B[i].sum() == pytest.approx(1.0, abs=1e-4)
    assert st.age[i] == pytest.approx(60.0)
    assert at(panel, "wt@1", "G_fast", 40.0) == pytest.approx(5.000, abs=1e-4)          # O01
    assert at(panel, "wt@1", "I_fast", 40.0) == pytest.approx(6.793, rel=1e-3)
    assert st.A1c[i] == pytest.approx(4.86, abs=0.01)
    assert not panel.tr.flags["invalid"].any()
    # bookkeeping of the exact number update (N11) holds for every row and class of the batch
    w = np.array([1.0]) if K == 1 else np.array([1 / 6, 2 / 3, 1 / 6])
    B0 = w[None, :] * np.where(np.arange(st.n) == panel.index[PERK_HOM], 0.2, 1.0)[:, None]
    np.testing.assert_allclose(st.B, B0 + st.births - st.D_cum, rtol=0, atol=1e-10)


@pytest.fixture(scope="module")
def mouse_panel(reg_mouse):
    """Mouse profile, K = 1, 0.5-day steps, 1 year, weekly records: rows of the Appendix B.4 mouse table."""
    p = reg_mouse.defaults()
    ref = calibrate_reference(p, 1)
    rows = p.replace({"fast.v_GK": [1.0, 0.7, 1.0, 1.0], "slow.m_frac": [0.0, 0.0, 0.25, 0.0],
                      "init.B0": [1.0, 1.0, 1.0, 0.1]})
    tr = simulate(rows, load_scenario("M-REF", "mouse", 4, registry=reg_mouse), ref=ref,
                  record=("G_fast", "B"), record_every_d=7.0)
    return SimpleNamespace(tr=tr, ref=ref)


def test_n02_fixed_point_mouse_1_year(mouse_panel):
    """N02, mouse: 1 year at 0.5-day steps."""
    st = mouse_panel.tr.final
    for name in ("C", "Bp", "s_ER", "X", "Mh", "Id"):
        assert abs(getattr(st, name)[0, 0] - 1.0) < 1e-4, name
    assert abs(st.gamma[0, 0]) < 1e-4 and st.B[0, 0] == pytest.approx(1.0, abs=1e-4)
    np.testing.assert_allclose(mouse_panel.tr.records["G_fast"][:, 0], 6.0, atol=1e-4)
    assert np.isnan(mouse_panel.tr.t_dx7[0]) and np.isnan(mouse_panel.tr.t_dx11[0])


def test_mouse_regression_values(mouse_panel):
    """Appendix B.4, mouse table: glucose at day 0.5 and weeks 3, 7, 11, 25, 51; cell number; event weeks."""
    tr = mouse_panel.tr
    assert tr.t_years[0] == pytest.approx(0.5 / 365.0) and tr.t_years[3] == pytest.approx(3 * WEEK_Y)
    weeks = [0, 3, 7, 11, 25, 51]
    G, B = tr.records["G_fast"], tr.records["B"]
    np.testing.assert_allclose(G[weeks, 1], [7.41, 7.68, 7.68, 7.67, 7.65, 7.60], rtol=0.01)        # v_GK x0.7
    np.testing.assert_allclose(G[weeks, 2], [6.00, 6.61, 10.18, 12.83, 14.49, 14.51], rtol=0.015)   # Akita-like
    np.testing.assert_allclose(G[weeks, 3], [8.09, 9.08, 6.87, 6.54, 6.13, 6.02], rtol=0.015)       # 90% removed
    np.testing.assert_allclose(B[[11, 51], 1], [1.00, 1.02], atol=0.02)
    np.testing.assert_allclose(B[[11, 51], 2], [0.18, 0.00], atol=0.02)
    np.testing.assert_allclose(B[[11, 51], 3], [0.62, 0.97], atol=0.02)
    assert np.isnan(tr.t_dx7[1]) and np.isnan(tr.t_dx11[1])
    assert tr.t_dx7[2] / WEEK_Y == pytest.approx(5.6, abs=0.5) and tr.t_dx11[2] / WEEK_Y == pytest.approx(14.1, abs=0.5)
    assert tr.t_dx7[3] / WEEK_Y == pytest.approx(0.9, abs=0.5) and np.isnan(tr.t_dx11[3])


# ---------------------------------------------------------------------------------------------------------------------
# Appendix B.4: wild type on the demand ladder, human
# ---------------------------------------------------------------------------------------------------------------------
def ladder_values(panel, name: str, n: int = len(LADDER_S)) -> np.ndarray:
    return np.array([at(panel, f"wt@{s:g}", name, 40.0) for s in LADDER_S[:n]])


def ladder_events(panel) -> tuple[np.ndarray, np.ndarray]:
    both = np.array([events(panel, f"wt@{s:g}") for s in LADDER_S])
    return both[:, 0], both[:, 1]


def test_compensation_ladder_k1(panel_k1):
    """Wild type at S_target 1 .. 16 after 40 y (K = 1): compensation up to S = 4, failure from S = 5.66."""
    np.testing.assert_allclose(ladder_values(panel_k1, "G_fast"),
                               [5.000, 5.090, 5.167, 5.239, 5.343, 14.51, 14.51, 14.51, 14.51], rtol=0.01)
    np.testing.assert_allclose(ladder_values(panel_k1, "I_fast", 5), [6.793, 9.379, 13.07, 18.19, 25.12], rtol=0.01)
    np.testing.assert_allclose(ladder_values(panel_k1, "I_fast")[5:], 0.0, atol=0.05)
    np.testing.assert_allclose(ladder_values(panel_k1, "B"),
                               [1.000, 1.106, 1.307, 1.593, 1.898, 0.0, 0.0, 0.0, 0.0], atol=0.02)
    np.testing.assert_allclose(ladder_values(panel_k1, "C"),
                               [1.000, 0.878, 0.756, 0.639, 0.491, 0.063, 0.063, 0.063, 0.063], atol=0.02)
    np.testing.assert_allclose(ladder_values(panel_k1, "Bp"),
                               [1.000, 1.021, 1.037, 1.051, 1.070, 1.268, 1.268, 1.268, 1.268], atol=0.02)
    t7, t11 = ladder_events(panel_k1)
    assert np.isnan(t7[:5]).all() and np.isnan(t11[:5]).all()
    np.testing.assert_allclose(t7[5:], [9.12, 7.53, 6.43, 5.59], atol=0.1)
    np.testing.assert_allclose(t11[5:], [11.49, 9.08, 7.82, 6.86], atol=0.1)
    # O02: insulin rises almost in proportion to the demand (slope 0.945 of ln I against ln S)
    slope = np.polyfit(np.log(LADDER_S[:5]), np.log(ladder_values(panel_k1, "I_fast", 5)), 1)[0]
    assert slope == pytest.approx(0.945, abs=0.01)


def test_compensation_ladder_k3(panel_k3):
    """The same ladder with K = 3 classes: a tolerant class survives the failure (cell number 0.02 at S = 5.66)."""
    np.testing.assert_allclose(ladder_values(panel_k3, "G_fast", 6), [5.000, 5.090, 5.167, 5.240, 5.354, 14.41],
                               rtol=0.01)
    np.testing.assert_allclose(ladder_values(panel_k3, "B", 6), [1.000, 1.106, 1.306, 1.590, 1.869, 0.021], atol=0.02)
    t7, t11 = ladder_events(panel_k3)
    assert np.isnan(t7[:5]).all() and np.isnan(t11[:5]).all()
    np.testing.assert_allclose(t7[5:], [9.07, 7.49, 6.38, 5.56], atol=0.1)
    np.testing.assert_allclose(t11[5:], [10.99, 8.88, 7.64, 6.73], atol=0.1)
    # hazard at 40 y on the failed S = 5.66 run: 3.3x baseline with K = 3 (13x with one class)
    assert at(panel_k3, "wt@5.66", "h", 40.0) / panel_k3.h0 == pytest.approx(3.27, rel=0.05)


@pytest.mark.parametrize("K, margin", [(1, 2.234), (3, 2.172)])
def test_wild_type_margin_brackets(K, margin, panel_k1, panel_k3):
    """O03: M7 = M11 = 2.23 (K = 1) and 2.17 (K = 3) within 0.05: both events occur 0.047 above the printed
    margin and neither 0.047 below it."""
    panel = panel_k1 if K == 1 else panel_k3
    assert np.isnan(events(panel, "wt_M-")).all()
    assert not np.isnan(events(panel, "wt_M+")).any()


def test_course_at_s_5_66(panel_k1):
    """Appendix B.4, course at S_target = 5.66 (K = 1), years relative to dx7 at 9.12 y."""
    t7, t11 = events(panel_k1, "wt@5.66")
    assert t7 == pytest.approx(9.12, abs=0.1) and t11 == pytest.approx(11.49, abs=0.1)
    offsets = [-5, -3, -1, 0, 1, 3, 5, 10, 15]
    course = lambda name, label="wt@5.66": np.array([at(panel_k1, label, name, t7 + off) for off in offsets])
    # around the crossing glucose changes by 2 mM per year: 2.5% there, 1% elsewhere
    tol = np.array([0.01, 0.01, 0.01, 0.025, 0.025, 0.01, 0.01, 0.01, 0.01])
    expected = np.array([5.29, 5.55, 6.19, 6.98, 9.25, 11.68, 13.18, 14.40, 14.50])
    assert (np.abs(course("G_fast") / expected - 1.0) <= tol).all(), course("G_fast")
    np.testing.assert_allclose(course("I_fast"), [12.9, 17.3, 21.4, 21.9, 17.4, 8.5, 3.5, 0.3, 0.0], rtol=0.03,
                               atol=0.15)
    np.testing.assert_allclose(course("B"), [1.03, 1.07, 1.13, 1.14, 1.08, 0.65, 0.29, 0.02, 0.00], atol=0.02)
    np.testing.assert_allclose(course("B", "wt@4"), [1.02, 1.05, 1.10, 1.13, 1.15, 1.20, 1.26, 1.39, 1.53], atol=0.02)
    np.testing.assert_allclose(course("Id"), [1.00, 1.00, 0.99, 0.94, 0.71, 0.55, 0.51, 0.49, 0.48], atol=0.03)
    np.testing.assert_allclose(course("C"), [0.57, 0.30, 0.15, 0.11, 0.08, 0.07, 0.06, 0.06, 0.06], atol=0.02)
    np.testing.assert_allclose(course("h") / panel_k1.h0, [1.0, 1.0, 1.1, 1.6, 4.6, 8.7, 11.2, 13.0, 13.1],
                               rtol=0.06, atol=0.25)
    np.testing.assert_allclose(course("rho") / panel_k1.h0, [1.34, 1.53, 1.61, 1.62, 1.62, 1.60, 1.57, 1.53, 1.49],
                               atol=0.02)


# ---------------------------------------------------------------------------------------------------------------------
# Appendix B.4: genotype panel through the real catalog, human
# ---------------------------------------------------------------------------------------------------------------------
def test_genotype_panel_k1(panel_k1):
    """Single-genotype panel at S = 1 (K = 1): glucose and insulin at 1 y, state at 40 y, event times."""
    P = panel_k1
    Y1 = 370.0 / 365.0          # the "1 y" column of Appendix B.4 is the record of the step ending at day 370
    # GCK het: a stable, non-progressive set-point shift (G01)
    assert at(P, GCK_HET, "G_fast", Y1) == pytest.approx(6.82, rel=0.01)
    assert at(P, GCK_HET, "G_fast", 40.0) == pytest.approx(6.82, rel=0.01)
    assert at(P, GCK_HET, "I_fast", Y1) == pytest.approx(4.66, rel=0.01)
    assert at(P, GCK_HET, "B", 40.0) == pytest.approx(1.00, abs=0.02)
    assert at(P, GCK_HET, "C", 40.0) == pytest.approx(1.11, abs=0.02)
    assert np.isnan(events(P, GCK_HET)).all()
    # at STD the set-point crosses the diagnostic threshold without decompensation
    t7, t11 = events(P, "GCK@STD")
    assert t7 == pytest.approx(7.07, abs=0.1) and np.isnan(t11)
    assert at(P, "GCK@STD", "G_fast", 40.0) == pytest.approx(7.08, rel=0.01)
    assert at(P, "GCK@STD", "B", 40.0) == pytest.approx(1.08, abs=0.02)
    # KCNJ11 strong gain of function: hyperglycaemic from t = 0, then loss of all cells (G05)
    assert at(P, KATP_STRONG, "G_fast", Y1) == pytest.approx(10.75, rel=0.01)
    assert at(P, KATP_STRONG, "I_fast", Y1) == pytest.approx(2.12, rel=0.02)
    assert at(P, KATP_STRONG, "B", 40.0) == pytest.approx(0.0, abs=0.02)
    assert at(P, KATP_STRONG, "Id", 40.0) == pytest.approx(0.48, abs=0.02)
    assert events(P, KATP_STRONG) == pytest.approx((0.0, 2.18), abs=0.1)
    # ... rescued by the sulfonylurea clamp (G06)
    assert at(P, KATP_STRONG + SU, "G_fast", Y1) == pytest.approx(4.76, rel=0.01)
    assert at(P, KATP_STRONG + SU, "I_fast", Y1) == pytest.approx(7.2, rel=0.02)
    assert np.isnan(events(P, KATP_STRONG + SU)).all()
    # dominant INS misfolding, alone and with CHOP loss (G11; CHOP loss delays dx11 0.48 -> 1.30 y)
    assert at(P, INS_MIS, "G_fast", Y1) == pytest.approx(14.26, rel=0.01)
    assert events(P, INS_MIS) == pytest.approx((0.32, 0.48), abs=0.1)
    assert at(P, INS_MIS, "C", 40.0) == pytest.approx(0.01, abs=0.02)
    assert at(P, INS_MIS_CHOP, "G_fast", Y1) == pytest.approx(10.29, rel=0.01)    # falling by 4% per week here
    assert at(P, INS_MIS_CHOP, "I_fast", Y1) == pytest.approx(2.43, rel=0.03)
    assert events(P, INS_MIS_CHOP) == pytest.approx((0.42, 1.30), abs=0.1)
    # EIF2AK3 hom (PERK x0.02 with the developmental start value B0 x0.2)
    assert at(P, PERK_HOM, "G_fast", Y1) == pytest.approx(6.46, rel=0.01)
    assert at(P, PERK_HOM, "I_fast", Y1) == pytest.approx(4.98, rel=0.01)
    assert events(P, PERK_HOM) == pytest.approx((2.63, 7.00), abs=0.1)
    assert at(P, PERK_HOM, "Id", 40.0) == pytest.approx(0.45, abs=0.02)
    # WFS1 hom (G13): late diabetes
    assert at(P, WFS1_HOM, "G_fast", Y1) == pytest.approx(5.06, rel=0.01)
    assert at(P, WFS1_HOM, "I_fast", Y1) == pytest.approx(6.70, rel=0.01)
    assert events(P, WFS1_HOM) == pytest.approx((14.45, 14.82), abs=0.1)
    assert at(P, WFS1_HOM, "Id", 40.0) == pytest.approx(0.47, abs=0.02)
    # SLC30A8 loss of function het: slightly lower glucose, no event
    assert at(P, ZNT8_HET, "G_fast", Y1) == pytest.approx(4.98, rel=0.01)
    assert at(P, ZNT8_HET, "I_fast", Y1) == pytest.approx(6.82, rel=0.01)
    assert at(P, ZNT8_HET, "C", 40.0) == pytest.approx(1.04, abs=0.02)


def test_genotype_panel_k3(panel_k3):
    """Event times of the panel at S = 1 with K = 3 classes (Appendix B.4, K3 columns)."""
    P = panel_k3
    assert at(P, GCK_HET, "G_fast", 40.0) == pytest.approx(6.82, rel=0.01)
    assert np.isnan(events(P, GCK_HET)).all()
    assert events(P, KATP_STRONG) == pytest.approx((0.0, 1.78), abs=0.1)
    assert events(P, INS_MIS) == pytest.approx((0.30, 0.47), abs=0.1)
    assert events(P, INS_MIS_CHOP) == pytest.approx((0.42, 1.18), abs=0.1)
    assert events(P, PERK_HOM) == pytest.approx((2.40, 6.18), abs=0.1)
    assert events(P, WFS1_HOM) == pytest.approx((13.27, 13.78), abs=0.1)


@pytest.mark.parametrize("label", ["znt8_M11", "mild_M11", "nrf2_M11", "pair_M11"])
def test_margin_brackets_of_the_panel(label, panel_k1):
    """M11 within 0.05 of Appendix B: SLC30A8 het 2.36 (+0.13 against the wild type), KCNJ11 mild 1.95,
    NFE2L2 reduced 1.98 and their pair 1.02 (additive expectation 1.70: the synergy example of B.5)."""
    assert np.isnan(events(panel_k1, f"{label}-")[1])
    assert not np.isnan(events(panel_k1, f"{label}+")[1])


def test_transport_lesion_with_the_converged_r1(panel_k1):
    """SLC2A2 loss of function after SPEC 8.4.1 item 5 ((R1) solved to convergence). Expected values: the
    validation prototype with its two passes replaced by a bisection on the transporter balance. The carrier
    (``V_glut`` x0.5) is unchanged by the fix (5.116 -> 5.117 mM); the homozygote (x0.05) was understated by the
    two passes (6.44 mM, M7 1.58, M11 2.86) and is a regulated set-point lesion: above 7 mM from t = 0 at every
    ladder level (M7 censored low), no cell loss, M11 3.48 above the wild type."""
    P = panel_k1
    assert at(P, GLUT_HET, "G_fast", 1.0) == pytest.approx(5.117, abs=0.002)
    assert at(P, GLUT_HET, "I_fast", 1.0) == pytest.approx(6.61, rel=0.01)
    assert at(P, GLUT_HET, "B", 40.0) == pytest.approx(1.00, abs=0.02) and np.isnan(events(P, GLUT_HET)).all()
    assert at(P, GLUT_HOM, "G_fast", 1.0) == pytest.approx(7.668, rel=0.002)        # two passes: 6.442
    assert at(P, GLUT_HOM, "G_fast", 40.0) == pytest.approx(7.666, rel=0.002)       # stable, not progressive
    assert at(P, GLUT_HOM, "I_fast", 1.0) == pytest.approx(4.01, rel=0.01)          # two passes: 5.00
    assert at(P, GLUT_HOM, "B", 40.0) == pytest.approx(1.00, abs=0.02) and at(P, GLUT_HOM, "Id", 40.0) > 0.99
    assert at(P, GLUT_HOM, "C", 40.0) == pytest.approx(1.13, abs=0.02)
    # dx7 from t = 0 at S = 1, at STD and at the lowest ladder level (2^-1): M7 is censored at the lower bracket
    for label in (GLUT_HOM, "glut_hom@0.5", "glut_hom@STD"):
        t_dx7, t_dx11 = events(P, label)
        assert t_dx7 == 0.0 and np.isnan(t_dx11), label
    assert at(P, "glut_hom@0.5", "G_fast", 40.0) == pytest.approx(7.29, rel=0.01)
    assert at(P, "glut_hom@STD", "G_fast", 40.0) == pytest.approx(8.00, rel=0.01)   # two passes: 6.68, no event
    assert at(P, "glut_hom@STD", "B", 40.0) == pytest.approx(1.025, abs=0.02)       # the wild type expands to 1.31
    # M11 within 0.05: carrier 2.30 (unchanged), homozygote 3.48 (two passes: 2.86); the slow panel has M7 too
    assert np.isnan(events(P, "glut_het_M11-")[1]) and not np.isnan(events(P, "glut_het_M11+")[1])
    assert np.isnan(events(P, "glut_hom_M11-")[1]) and not np.isnan(events(P, "glut_hom_M11+")[1])
    assert events(P, "glut_hom_M11+")[1] == pytest.approx(9.9, abs=0.15)             # prototype: 9.90 y


def test_n06_solver_fallbacks_are_rare_on_the_panel(panel_k1, panel_k3):
    """N06 (engine part): bisection fall-backs are below 0.1% of the organism solves on the genotype panel, and
    confined to rows that start far from the reference glucose (measured: about 0.01%, all in the first steps)."""
    for panel in (panel_k1, panel_k3):
        fallbacks = panel.tr.flags["n_fallback"]
        solves = fallbacks.size * 2920 * 2 * 2          # rows x steps x (solve, gamma + eps solve) x operating points
        assert fallbacks.sum() / solves < 1e-3
        assert fallbacks[panel.index["wt@1"]] == 0 and fallbacks.max() <= 8


def test_hours_mode_runs_on_the_engine_reference(human):
    """The engine wires the layers for hours mode too: ``simulate_hours(p, ref, fast_fn=tier_r)`` with the
    Reference of ``calibrate_reference``. Start state at 5.5 mM (SPEC 4.3.6, RUN-V): ``Bp`` 1.068, ``s_ER``
    0.978, ``X`` 1.116, ``Mh`` 0.966, ``C`` 0.748, ``gamma`` +0.047; a 24 h control culture stays there."""
    from betacell.fast.reduced import tier_r
    from betacell.slow.hours import equilibrate_hours, simulate_hours

    ref = human.ref[1]
    start = equilibrate_hours(human.p, ref, tier_r, glucose_mM=5.5)
    for name, value in (("Bp", 1.068), ("s_ER", 0.978), ("X", 1.116), ("Mh", 0.966), ("C", 0.748), ("gamma", 0.047)):
        assert getattr(start.slow, name)[0, 0] == pytest.approx(value, abs=2e-3), name
    tr = simulate_hours(human.p, ref, tier_r, glucose_mM=5.5, hours=24.0, st0=start)
    assert tr.final.C[0, 0] == pytest.approx(0.748, abs=2e-3) and tr.final.B[0, 0] == pytest.approx(1.0, abs=1e-3)


# ---------------------------------------------------------------------------------------------------------------------
# kernel step: API, implicit updates, clamps, events, invariants
# ---------------------------------------------------------------------------------------------------------------------
def test_init_state_and_single_step(human):
    p, ref = genotype_rows(human, ["wt", PERK_HOM]), human.ref[3]
    st = init_state(p, ref, 3)
    st.validate()
    np.testing.assert_allclose(st.B.sum(axis=1), [1.0, 0.2])
    np.testing.assert_array_equal(st.B[0], ref.w)
    assert np.isnan(st.A1c).all() and (st.age == 20.0).all()
    with pytest.raises(ValueError, match="calibrated for K"):
        init_state(p, ref, 1)
    env_now = env_at(load_scenario("REF", "human", 2, registry=human.reg), 0.0, p)
    out = step(p, ref, st, env_now, 5.0)
    assert out.G.shape == out.I.shape == (2, 2) and out.fast.PF.shape == (2, 2, 3)
    assert out.alg.h.shape == (2, 3) and out.Sec11.shape == (2,) and out.n_fallback.shape == (2,)
    st.validate()
    assert out.G[0, 0] == pytest.approx(5.0, abs=1e-9) and out.G[1, 0] == pytest.approx(5.38, abs=0.01)
    assert out.Sec11[0] == pytest.approx(1.0, abs=1e-9) and out.Sec11[1] < 0.25
    assert st.A1c[0] == pytest.approx(4.86, abs=0.01) and st.age[0] == pytest.approx(20.0 + 5.0 / 365.0)
    assert check_invariants(st, out, p).all()
    with pytest.raises(ValueError, match="unknown clamps"):
        step(p, ref, st, env_now, 5.0, clamps=("mass",))
    with pytest.raises(ValueError, match="dt must be positive"):
        step(p, ref, st, env_now, 0.0)


def test_gamma_step_is_the_linearly_implicit_update_of_spec_4_7(human):
    """SPEC 4.7 step 3, recomputed here from the public pieces (Tier R, the organism solve):
    ``slope = min((gam_inf(gamma + eps) - gam_inf(gamma))/eps, 0)``, ``a = 1 - exp(-dt/tau_g)``,
    ``gamma <- clip(gamma + a (gam_inf - gamma)/(1 - a slope), +-gam_max)``. Any other weight on the slope (an
    explicit update, half the slope) gives a different ``gamma`` after one 5-day step from a non-reference state."""
    from betacell.fast.reduced import tier_r
    from betacell.organism.glucose import glucose_supply, initial_glucose, make_insulin_fn, solve_glucose
    from betacell.types import FastMods

    p = human.p.replace({"fast.v_GK": [0.93, 1.0, 1.06], "fast.f_ATP": [1.0, 1.2, 1.0]})
    ref, dt = human.ref[3], 5.0
    st = init_state(p, ref, 3)
    st.gamma = st.gamma + np.array([[0.01], [-0.02], [0.0]])            # away from the reference state
    start = st.copy()
    env_now = env_at(load_scenario("REF", "human", 3, registry=human.reg), 0.0, p)
    w_fed, eps = p.scalar("org.w_fed"), p.scalar("num.gamma_eps")

    def target(gamma, G_init):
        mods = FastMods(gamma=gamma, m_ox=start.Mh * p["fast.mt"], s_ER=start.s_ER, C=start.C)
        fn = make_insulin_fn(lambda G, inc: tier_r(G, p, mods, inc, ref), start.B, start.Id, ref.kappa_I, p)
        sol = solve_glucose(fn, p, env_now.S, glucose_supply(p), G_init)
        J_raw_bar = (1.0 - w_fed) * sol.aux.J_raw[0] + w_fed * sol.aux.J_raw[1]
        return p["slow.gam_max"] * np.tanh((J_raw_bar - ref.J_set) / p["slow.J_w"]), sol.G

    gam_inf, G = target(start.gamma, initial_glucose(p, ref.G_fed_ref))
    gam_inf_eps, _ = target(start.gamma + eps, G)
    slope = np.minimum((gam_inf_eps - gam_inf) / eps, 0.0)
    a = 1.0 - np.exp(-dt / p["slow.tau_g"])
    want = np.clip(start.gamma + a * (gam_inf - start.gamma) / (1.0 - a * slope), -p["slow.gam_max"], p["slow.gam_max"])
    step(p, ref, st, env_now, dt)
    np.testing.assert_allclose(st.gamma, want, rtol=0, atol=1e-13)
    assert (np.abs(want) < p["slow.gam_max"]).all() and (slope < -0.3).all()        # unclipped, implicit term at work
    explicit = start.gamma + a * (gam_inf - start.gamma)
    half = start.gamma + a * (gam_inf - start.gamma) / (1.0 - 0.5 * a * slope)
    assert np.abs(explicit - want).min() > 5e-3 and np.abs(half - want).min() > 1e-3


def test_n04_explicit_gamma_is_unstable_at_5_day_steps(human):
    """N04: with the explicit gamma update the reference individual oscillates (3.9-6.3 mM at 5-day steps,
    4.5-5.5 mM at 2-day steps) and the fixed-point test fails; the implicit step holds it. Guards against
    silently removing step 3 of SPEC 4.7.

    The reference is a fixed point of this kernel to the last bit, so the instability needs a seed: the run
    starts with one part in 1e9 more cells.
    """
    env = load_scenario("REF", "human", registry=human.reg)
    seeded = human.p.replace({"init.B0": 1.0 + 1e-9})
    explicit = seeded.replace({"num.implicit_gamma": 0.0})
    run = lambda p, dt, years=2.0: simulate(p, env, ref=human.ref[1], years=years, dt=dt, record=("G_fast",),
                                            record_every_d=dt).records["G_fast"][-int(180 / dt):, 0]
    G5 = run(explicit, 5.0)
    assert G5.min() == pytest.approx(3.91, abs=0.05) and G5.max() == pytest.approx(6.28, abs=0.05)
    G2 = run(explicit, 2.0)
    assert G2.min() == pytest.approx(4.49, abs=0.05) and G2.max() == pytest.approx(5.54, abs=0.05)
    assert np.abs(run(explicit, 0.5, 0.75) - 5.0).max() < 1e-6      # the explicit update is fine at half-day steps
    assert np.abs(run(seeded, 5.0) - 5.0).max() < 1e-6              # the kernel as specified
    assert np.abs(run(human.p.replace({"num.implicit_gamma": 0.0}), 5.0) - 5.0).max() == 0.0   # unseeded: exact


def test_n03_event_times_converge_with_step_size(human):
    """N03 (short form; the full test against the explicit 0.5-day run is the slow test below): on the demand
    ladder the event times at 5-day and 2.5-day steps agree within 0.06 y (dx7) and 0.10 y (dx11)."""
    env = load_scenario("REF", "human", 2, registry=human.reg).with_changes(S_target=np.array([11.3, 16.0]))
    runs = {dt: simulate(human.p, env, ref=human.ref[1], years=7.4, dt=dt) for dt in (5.0, 2.5)}
    assert not np.isnan(runs[5.0].t_dx11[1])
    assert np.abs(runs[5.0].t_dx7 - runs[2.5].t_dx7).max() < 0.06
    assert abs(runs[5.0].t_dx11[1] - runs[2.5].t_dx11[1]) < 0.10
    np.testing.assert_allclose(runs[5.0].t_dx7, [6.43, 5.59], atol=0.1)


def test_explicit_store_update_is_unstable_after_decompensation(human):
    """SPEC 4.7 step 4: at 5-day steps the explicit store update flips between the floor and about 0.25 once
    the workload is high; the linearly implicit update does not."""
    env = load_scenario("REF", "human", registry=human.reg).with_changes(S_target=np.array([16.0]))
    run = lambda p: simulate(p, env, ref=human.ref[1], years=7.5, record=("C",), record_every_d=5.0).records["C"][:, 0]
    C_implicit, C_explicit = run(human.p), run(human.p.replace({"num.implicit_store": 0.0}))
    late = slice(-40, None)
    assert np.abs(np.diff(C_implicit[late])).max() < 0.01
    assert C_explicit[late].min() == pytest.approx(1e-3) and np.abs(np.diff(C_explicit[late])).max() > 0.1


def test_counterfactual_clamps(human):
    """SPEC 7.7 clamps on a fast-failing genotype (INS misfolding at STD, 2 years)."""
    p = genotype_rows(human, [INS_MIS])
    ref = human.ref[1]
    env = load_scenario("STD", "human", registry=human.reg)
    record = ("h", "Id", "C", "gamma_k", "D_cum")
    run = lambda **kw: simulate(p, env, ref=ref, years=2.0, record=record, record_every_d=5.0, **kw)
    free = run()
    assert free.records["h"].max() > 5 * human.p.scalar("slow.h0") and free.records["Id"].min() < 0.7
    hazard = run(clamps=("hazard",))
    np.testing.assert_allclose(hazard.records["h"], human.p.scalar("slow.h0"), rtol=1e-12)
    assert hazard.records["D_cum"][-1, 0] < free.records["D_cum"][-1, 0]
    identity = run(clamps=("identity",))
    np.testing.assert_array_equal(identity.records["Id"], 1.0)
    store = run(clamps=("store",))
    np.testing.assert_array_equal(store.records["C"], 1.0)
    # gamma clamp: the genotype's gamma is the path of its (unclamped) wild type in the same environment
    wild = simulate(human.p, env, ref=ref, years=2.0, record=("gamma_k",), record_every_d=5.0)
    gamma = run(clamps=("gamma",))
    np.testing.assert_array_equal(gamma.records["gamma_k"], wild.records["gamma_k"])
    assert np.abs(free.records["gamma_k"] - wild.records["gamma_k"]).max() > 0.05
    with pytest.raises(ValueError, match="unknown clamps"):
        run(clamps=("everything",))


def test_events_cell_removal_and_drug_clamp(human):
    """Events of SPEC 4.5: ``remove_cells`` at t = 0 equals a start value ``init.B0``; removal fractions give the
    glucose of Appendix B.4 ("other human runs"); a sulfonylurea clamp from year 1 rescues KCNJ11 strong."""
    ref = human.ref[1]
    base = load_scenario("REF", "human", registry=human.reg)
    removal = Event(t_years=0.0, kind="remove_cells", value=0.5)
    record = ("G_fast", "B")
    by_event = simulate(human.p, base.with_changes(events=(removal,)), ref=ref, years=1.0, record=record,
                        record_every_d=5.0)
    by_start = simulate(human.p.replace({"init.B0": [0.5, 0.2]}), base, ref=ref, years=1.0, record=record,
                        record_every_d=5.0)
    np.testing.assert_array_equal(by_event.records["G_fast"][:, 0], by_start.records["G_fast"][:, 0])
    G = by_start.records["G_fast"]                      # record k ends at day 5 (k + 1): "1 month" is day 35
    assert G[6, 0] == pytest.approx(5.19, rel=0.01) and G[-1, 0] == pytest.approx(5.30, rel=0.01)   # 50% removed
    assert G[6, 1] == pytest.approx(5.78, rel=0.01) and G[-1, 1] == pytest.approx(9.54, rel=0.015)  # 80% removed
    # event at year 1: before it the run equals the run without events, afterwards cells are halved
    late = simulate(human.p, base.with_changes(events=(Event(t_years=1.0, kind="remove_cells", value=0.5),)),
                    ref=ref, years=2.0, record=record)
    assert late.records["B"][1, 0] == pytest.approx(1.0, abs=1e-6)          # record at 1 y: end of the last step before
    assert late.records["B"][-1, 0] == pytest.approx(0.51, abs=0.02)
    assert late.records["G_fast"][-1, 0] == pytest.approx(5.30, rel=0.01)
    # drug clamp as a scale_param event
    strong = genotype_rows(human, [KATP_STRONG])
    drug = simulate(strong, base.with_changes(events=(drug_event("sulfonylurea", 1.0),)), ref=ref, years=2.0,
                    record=record)
    assert drug.records["G_fast"][1, 0] == pytest.approx(10.75, rel=0.01)
    assert drug.records["G_fast"][-1, 0] < 5.6


def test_dx7_also_fires_on_the_hba1c_estimate(human):
    """SPEC 5.2: ``dx7`` = fasting glucose >= ``org.G_dx7`` OR HbA1c estimate >= ``org.A1c_dx``, sustained. GCK het
    at S = 1 fasts at 6.8 mM (below 7.0) with an HbA1c estimate of 6.1%: no event at the diagnostic 6.5%, an
    event when the HbA1c threshold alone is lowered to 6.0% - from day 40, when the estimate (time constant 40 d)
    has followed the adapting glucose above 6.0% (the kernel passes the HbA1c state to the event counter)."""
    rows = genotype_rows(human, [GCK_HET, GCK_HET]).replace({"org.A1c_dx": [6.5, 6.0]})
    tr = simulate(rows, load_scenario("REF", "human", 2, registry=human.reg), ref=human.ref[1], years=1.0,
                  record=("G_fast", "A1c"))
    assert tr.records["G_fast"].max() < 7.0
    np.testing.assert_allclose(tr.records["A1c"][-1], 6.08, atol=0.02)
    assert np.isnan(tr.t_dx7[0]) and tr.t_dx7[1] == pytest.approx(40.0 / 365.0, abs=0.03)
    assert np.isnan(tr.t_dx11).all()


def test_invariants_flag_only_the_broken_row(human):
    """SPEC 7.7: a violated invariant marks the trajectory invalid; the other rows of the batch are untouched."""
    env = load_scenario("STD", "human", registry=human.reg)
    good = simulate(human.p, env, ref=human.ref[1], years=0.5, record=("G_fast",))
    # no Ca conductance and no K conductance: the conductance margin of (R5) is 0/0
    rows = human.p.replace({"fast.g_Ca": [1.0, 0.0], "fast.gbar_KATP": [1.0, 0.0], "fast.g_Kbg": [1.0 * 0.002, 0.0]})
    with np.errstate(all="ignore"):
        both = simulate(rows, env, ref=human.ref[1], years=0.5, record=("G_fast",))
    np.testing.assert_array_equal(both.flags["invalid"], [False, True])
    np.testing.assert_array_equal(both.records["G_fast"][:, 0], good.records["G_fast"][:, 0])
    assert np.isfinite(both.records["G_fast"]).all()            # glucose itself stays finite and inside the bracket


def test_simulate_arguments_and_records(human):
    env = load_scenario("STD", "human", registry=human.reg)
    tr = simulate(human.p, env, ref=human.ref[3], years=2.0, record=("B", "B_k", "h_k", "PF_fast", "S", "age"))
    np.testing.assert_allclose(tr.t_years, [5.0 / 365.0, 1.0, 2.0])
    np.testing.assert_allclose(tr.t_years, record_times(2.0, 5.0, 365.0))
    assert tr.records["B"].shape == (3, 1) and tr.records["B_k"].shape == (3, 1, 3)
    np.testing.assert_allclose(tr.records["B_k"].sum(axis=2), tr.records["B"])
    # a record holds the state after its step with the environment and glucose of the step (which starts dt earlier)
    assert tr.records["S"][-1, 0] == pytest.approx(2.0 ** (725.0 / 3650.0)) and tr.records["age"][-1, 0] == pytest.approx(22.0)
    with pytest.raises(ValueError, match="unknown record"):
        simulate(human.p, env, ref=human.ref[3], years=1.0, record=("glucose",))
    with pytest.raises(ValueError, match="calibrated for K"):
        simulate(human.p, env, ref=human.ref[3], years=1.0, K=1)
    with pytest.raises(ValueError, match="rows"):
        simulate(human.p.tile(2), load_scenario("STD", "human", 3, registry=human.reg), ref=human.ref[3], years=1.0)
    # one parameter row against an environment of several rows, and a one-row reference for many rows
    many = simulate(human.p, load_scenario("STD", "human", 3, registry=human.reg), ref=human.ref[3], years=1.0)
    assert many.final.n == 3 and np.ptp(many.final.C[:, 1]) == 0.0


# ---------------------------------------------------------------------------------------------------------------------
# N07: batch independence and per-row solver fall-back
# ---------------------------------------------------------------------------------------------------------------------
def crowd(h, n: int, seed: int = 7) -> ParamSet:
    """``n`` different rows: random multipliers on a few gene handles (some far from the wild type)."""
    gen = np.random.default_rng(seed)
    names = ("fast.v_GK", "fast.f_ATP", "fast.gbar_KATP", "slow.f_mis", "slow.aox", "slow.rep", "fast.serca")
    return h.p.replace({name: h.p.scalar(name) * np.exp(gen.normal(0.0, 0.5, n)) for name in names})


def simulate_in_batch(h, target: ParamSet, n_other: int, position: int, K: int):
    """Simulate ``target`` (one row) at STD for 1.5 years inside a batch of ``n_other`` other rows."""
    others = crowd(h, n_other) if n_other else None
    rows = target if others is None else ParamSet.concat([others.take(slice(0, position)), target,
                                                          others.take(slice(position, None))])
    S = np.full(rows.n, 2.0)
    if n_other:
        S = np.exp(np.random.default_rng(3).uniform(0.0, 2.5, rows.n))
        S[position] = 2.0
    env = load_scenario("STD", "human", rows.n, registry=h.reg).with_changes(S_target=S)
    tr = simulate(rows, env, ref=h.ref[K], years=1.5, record=("G_fast", "Sec11", "B_k"), record_every_d=30.0)
    return tr, (position if n_other else 0)


@pytest.mark.parametrize("genotype, K", [(INS_MIS, 1), (KATP_STRONG, 3)])
def test_n07_simulate_is_bitwise_batch_independent(genotype, K, human):
    """N07 at the trajectory level: a row alone, in a batch of 7 and in a batch of 2000 gives identical bits,
    although the batches contain rows that take the bisection fall-back on other steps than the row itself."""
    target = genotype_rows(human, [genotype])
    alone, _ = simulate_in_batch(human, target, 0, 0, K)
    for n_other, position in ((6, 3), (1999, 1234)):
        batch, i = simulate_in_batch(human, target, n_other, position, K)
        for name in SlowState.CLASS_FIELDS + SlowState.ROW_FIELDS:
            np.testing.assert_array_equal(getattr(batch.final, name)[i], getattr(alone.final, name)[0], err_msg=name)
        for name, values in alone.records.items():
            np.testing.assert_array_equal(batch.records[name][:, i], values[:, 0], err_msg=name)
        np.testing.assert_array_equal(batch.t_dx7[i], alone.t_dx7[0])
        np.testing.assert_array_equal(batch.t_dx11[i], alone.t_dx11[0])
        assert batch.flags["n_fallback"][i] == alone.flags["n_fallback"][0]
        assert not batch.flags["invalid"][i]
        if n_other > 100:       # the fall-back is per row: some rows needed it, many did not
            fallbacks = batch.flags["n_fallback"]
            assert (fallbacks > 0).any() and (fallbacks == 0).any()
    assert not np.isnan(alone.t_dx7[0])


def evaluation_rows(h, years: float) -> ParamSet:
    """Seven rows that cover every branch of an evaluation: wild type, censored low and high, open brackets."""
    return short(genotype_rows(h, ["wt", INS_MIS, PERK_HOM, KATP_STRONG, GCK_HET, WFS1_HOM, PAIR]), years)


def test_n07_evaluate_is_bitwise_batch_independent(human):
    """N07: a row's EvalResult is bitwise identical alone, in a batch of 7 and in a larger batch (here 60 rows,
    1.5-year horizon; the batch of 2000 is the slow test below)."""
    seven = evaluation_rows(human, 1.5)
    ref = human.ref[1]
    immune = np.array([True, False, True, False, False, True, False])
    res7 = evaluate(seven, ref, immune=immune)
    assert (res7.margin.c7 == 0).any() and (res7.margin.c11 == -1).any() and (res7.margin.c11 == 1).any()
    assert_same_result(evaluate(seven.take([2]), ref, immune=immune[2]), res7.take([2]))
    big = ParamSet.concat([short(crowd(human, 53), 1.5), seven])
    res60 = evaluate(big, ref, immune=np.concatenate([np.zeros(53, dtype=bool), immune]))
    assert_same_result(res60.take(slice(53, None)), res7)


def test_bisection_tree_equals_sequential_search(human, monkeypatch):
    """The one-batch bisection tree used for small jobs gives bitwise the result of the round-by-round search,
    flags included."""
    rows = short(genotype_rows(human, [PERK_HOM, KATP_STRONG, "wt"]), 1.5)
    tree = ladder_margins(rows, human.ref[1], "DEM")
    monkeypatch.setattr(margins_module, "BLOCK_ROWS", 0)        # no tree: every round is its own batch
    sequential = ladder_margins(rows, human.ref[1], "DEM")
    assert (tree.censor["dx7"] == 0).any()
    for event in ("dx7", "dx11"):
        np.testing.assert_array_equal(tree.margin[event], sequential.margin[event])
        np.testing.assert_array_equal(tree.censor[event], sequential.censor[event])
    np.testing.assert_array_equal(tree.n_fallback, sequential.n_fallback)
    np.testing.assert_array_equal(tree.invalid, sequential.invalid)


# ---------------------------------------------------------------------------------------------------------------------
# margins and evaluate: contract (short horizon)
# ---------------------------------------------------------------------------------------------------------------------
def test_critical_margins_contract(human):
    """Margin fields, censoring at both ends of the ladder and the resolution of the bisection."""
    rows = short(genotype_rows(human, ["wt", INS_MIS, PERK_HOM]), 2.0)
    m = critical_margins(rows, human.ref[1])
    assert m.M7.shape == m.M11.shape == (3,) and m.c7.dtype == np.int8 and m.nonmonotone.dtype == bool
    assert (m.c7[0], m.c11[0], m.M7[0], m.M11[0]) == (1, 1, 4.5, 4.5)              # nothing fails in 2 years
    assert (m.c7[1], m.c11[1], m.M7[1], m.M11[1]) == (-1, -1, -1.0, -1.0)          # fails at every level
    assert m.c7[2] == 0 and -1.0 < m.M7[2] < 4.5
    assert (m.M7[2] * 32.0) % 1.0 == 0.5                    # midpoint of a bracket of width 0.5 / 2^4
    assert not m.nonmonotone.any()
    coarse = critical_margins(rows, human.ref[1], rounds=0)
    assert abs(coarse.M7[2] - m.M7[2]) <= 0.25 and (coarse.M7[2] * 4.0) % 2.0 == 1.0
    with pytest.raises(ValueError, match="not defined for profile"):
        critical_margins(human.p, human.ref[1], scenario="M-REF")
    with pytest.raises(ValueError, match="no ladder"):
        critical_margins(human.p, human.ref[1], scenario="STD")


def test_first_failure_brackets_censoring_and_the_nonmonotone_flag():
    """SPEC 5.3 steps 2 and the monotonicity check, on a hand-made ladder: the first failing level gives the
    bracket; failing at the lowest level / at none censors the margin; a NON-failing level above a failing one
    sets ``nonmonotone`` (and only then)."""
    levels = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    failed = np.array([[False, False, True, True, True],        # first failure at level 0.0: bracket (-0.5, 0.0)
                       [True, True, True, True, True],          # fails everywhere: censored low
                       [False, False, False, False, False],     # never fails: censored high
                       [False, True, False, True, True],        # fails at -0.5, not at 0.0: non-monotone
                       [True, False, False, False, False],      # censored low AND non-monotone
                       [False, False, False, False, True]])     # first failure at the top level
    lo, hi, censor, nonmonotone = margins_module._first_failure(failed, levels)
    np.testing.assert_array_equal(censor, [0, -1, 1, 0, -1, 0])
    np.testing.assert_array_equal(nonmonotone, [False, False, False, True, True, False])
    np.testing.assert_array_equal(lo[[0, 3, 5]], [-0.5, -1.0, 0.5])
    np.testing.assert_array_equal(hi[[0, 3, 5]], [0.0, -0.5, 1.0])
    assert censor.dtype == np.int8 and nonmonotone.dtype == bool


def test_bisected_margin_brackets_the_event(human):
    """SPEC 5.3 steps 3-4: the reported margin is the midpoint of a bracket of width 0.5 / 2^rounds whose lower
    end has no event and whose upper end has one. Checked by simulating both ends directly (5-year horizon), for
    both events, so that a bisection that keeps the wrong half cannot pass."""
    rows = short(genotype_rows(human, ["wt", PERK_HOM, WFS1_HOM]), 5.0)
    ref = human.ref[1]
    m = critical_margins(rows, ref)
    half = 0.5 / 2 ** 4 / 2.0                              # half width of the final bracket
    checked = 0
    for name, margin, censor in (("t_dx7", m.M7, m.c7), ("t_dx11", m.M11, m.c11)):
        for i in np.flatnonzero(censor == 0):
            env = load_scenario("DEM", "human", 2, registry=human.reg).with_changes(
                S_target=2.0 ** np.array([margin[i] - half, margin[i] + half]))
            tr = simulate(rows.take([i]), env, ref=ref, years=5.0)
            t = getattr(tr, name)
            assert np.isnan(t[0]) and not np.isnan(t[1]), (name, i, margin[i], t)
            checked += 1
    assert checked >= 3                                    # open brackets exist for both events
    # more rounds refine inside the coarser bracket, fewer rounds contain the finer one
    coarse = critical_margins(rows, ref, rounds=1)
    open_both = (m.c7 == 0) & (coarse.c7 == 0)
    assert open_both.any() and (np.abs(coarse.M7[open_both] - m.M7[open_both]) < 0.125).all()


def test_sec11_is_evaluated_at_the_state_after_the_step(human):
    """SPEC 4.7 step 5: ``Sec11 = SUM_k B_k Id_k ISR_k(11 mM, inc = 0) / Sec11_ref`` with the NEW slow state
    (one Tier R call after the updates), not with the modifiers the organism solve of the step used."""
    from betacell.fast.reduced import tier_r
    from betacell.organism.readouts import secretory_capacity
    from betacell.types import FastMods

    p, ref = genotype_rows(human, [INS_MIS, KATP_STRONG, "wt"]), human.ref[3]
    st = init_state(p, ref, 3)
    env_now = env_at(load_scenario("REF", "human", 3, registry=human.reg), 0.0, p)
    G = None
    for _ in range(6):                                     # a month: store, gamma and SERCA are moving
        old = st.copy()
        out = step(p, ref, st, env_now, 5.0, G)
        G = out.G
    mods = lambda s: FastMods(gamma=s.gamma, m_ox=s.Mh * p["fast.mt"], s_ER=s.s_ER, C=s.C)
    at_new = secretory_capacity(st.B, st.Id, tier_r(11.0, p, mods(st), 0.0, ref).ISR, ref.Sec11_ref)
    at_old = secretory_capacity(st.B, st.Id, tier_r(11.0, p, mods(old), 0.0, ref).ISR, ref.Sec11_ref)
    np.testing.assert_allclose(out.Sec11, at_new, rtol=1e-13)
    assert np.abs(at_old[:2] / at_new[:2] - 1.0).min() > 1e-3          # the two differ for the moving genotypes
    assert out.Sec11[2] == pytest.approx(1.0, abs=1e-12)               # the reference individual stays at 1


def test_environment_parameters_of_a_row_reach_the_ladder(human):
    """Environment pseudo-loci are parameter rows: ``env.ffa_mode`` 2 turns the demand ladder into scenario OB,
    ``env.E`` adds an immune pressure; rows of different lipid modes share one call."""
    rows = short(human.p, 8.0).replace({"env.ffa_mode": [0.0, 2.0, 0.0], "env.E": [0.0, 0.0, 0.125]})
    assert scenario_environment("DEM", rows.take([1])).ffa_mode == "obesity"
    np.testing.assert_array_equal(scenario_environment("DEM", rows.take([0, 2])).E, [0.0, 0.125])
    mixed = ladder_margins(rows, human.ref[1], "DEM", rounds=0)
    ob = ladder_margins(short(human.p, 8.0), human.ref[1], "OB", rounds=0)
    np.testing.assert_array_equal(mixed.margin["dx11"][1], ob.margin["dx11"][0])
    np.testing.assert_array_equal(mixed.t_event["dx7"][1], ob.t_event["dx7"][0])
    assert (mixed.censor["dx11"] == 0).all()
    assert mixed.margin["dx11"][1] < mixed.margin["dx11"][0]            # lipid load costs margin
    assert mixed.margin["dx11"][2] < mixed.margin["dx11"][0]            # so does immune pressure


def test_evaluate_contract(human):
    """Keys, shapes and the meaning of the STD outcomes on a 2-year horizon."""
    rows = short(genotype_rows(human, ["wt", INS_MIS, "GCK:GCK_gof/+", GCK_HET]), 2.0)
    res = evaluate(rows, human.ref[1], immune=np.array([True, True, False, False]))
    assert res.n == 4 and tuple(res.std) == EVAL_STD_KEYS and tuple(res.flags) == EVAL_FLAG_KEYS
    for key in EVAL_STD_KEYS + EVAL_FLAG_KEYS:
        assert (res.std | res.flags)[key].shape == (4,), key
    assert set(res.std["class"]) <= set(OUTCOME_CLASSES)
    # the wild type against itself: no loss relative to the wild type; its own dedifferentiation is negligible
    for key in ("lnF", "L_death_30", "L_death_60", "L_func_45"):
        assert res.std[key][0] == 0.0, key
    assert 0.0 <= res.std["L_dediff_60"][0] < 1e-4
    assert res.std["class"][0] == "normal" and np.isnan(res.std["t_dx7"][0])
    assert res.std["G_fast_1y"][0] == pytest.approx(5.023, rel=0.01)       # STD at 1 y: S = 2^0.1
    # F_end is the functional mass itself (SPEC 7.6 floors it for eps_F); lnF is its log ratio to the wild type
    F = res.std["F_end"]
    assert F[0] == pytest.approx(1.0, abs=0.03) and np.all(F >= 0.0) and F[1] < 0.5 * F[0]     # 2 y at STD
    np.testing.assert_allclose(res.std["lnF"], np.log(np.maximum(F, 1e-9) / F[0]), rtol=0, atol=1e-12)
    # INS misfolding: dx7 0.30 y and dx11 0.47 y at STD (Appendix B.4), death-dominated
    assert res.std["t_dx7"][1] == pytest.approx(0.30, abs=0.1) and res.std["t_dx11"][1] == pytest.approx(0.47, abs=0.1)
    assert res.std["class"][1] == "cell_loss" and res.std["L_death_60"][1] > 0.9 and res.std["lnF"][1] < -3.0
    assert (res.margin.c11[1], res.c_imm[1], res.M_imm[1]) == (-1, -1, -6.0)
    # GCK gain of function: hypoglycaemia, never counted as protection
    assert res.std["hypo"][2] and res.std["class"][2] == "hyperinsulinism" and res.std["G_fast_1y"][2] < 3.5
    assert not res.std["hypo"][[0, 1, 3]].any()
    # the immune ladder runs only where asked
    assert np.isfinite(res.M_imm[:2]).all() and np.isnan(res.M_imm[2:]).all() and (res.c_imm[2:] == 0).all()
    assert not res.flags["invalid"].any() and not res.flags["clipped"].any()
    assert res.flags["n_fallback"].dtype.kind == "i" and (res.flags["n_fallback"] >= 0).all()
    frame = res.to_frame(["wt", "ins", "gof", "gck"])
    assert list(frame.columns[:7]) == ["genotype_id", "M7", "c7", "M11", "c11", "M_imm", "c_imm"]
    # one reference row for all rows, or one per row: the same result
    assert_same_result(evaluate(rows, human.ref[1].take([0, 0, 0, 0]), immune=np.array([True, True, False, False])), res)
    with pytest.raises(ValueError, match="calibrated for K"):
        evaluate(rows, human.ref[1], K=3)


def test_hypo_is_read_at_one_year_not_at_the_horizon(human):
    """SPEC 5.2: ``hypo`` = fasting glucose below 3.5 mM AT 1 YEAR. A GCK gain of function on a biallelic WFS1
    loss is hypoglycaemic at 1 y (3.4 mM) and at the renal cap after the cells are lost: the flag stays set, and
    the class follows the first matching rule of 5.4 (``dx11`` at STD with cell loss)."""
    rows = short(genotype_rows(human, ["GCK:GCK_gof/+ | " + WFS1_HOM, "wt"]), 6.0)
    res = evaluate(rows, human.ref[1])
    assert res.std["G_fast_1y"][0] == pytest.approx(3.42, abs=0.05) and res.std["G_fast_end"][0] > 14.0
    assert res.std["hypo"][0] and not res.std["hypo"][1]
    assert not np.isnan(res.std["t_dx11"][0]) and res.std["class"][0] == "cell_loss"


def test_engine_evaluator_is_an_injectable_picklable_evaluator(human):
    import pickle

    evaluator = EngineEvaluator(short(human.p, 2.0), K=1)
    rows = short(genotype_rows(human, ["wt", INS_MIS]), 2.0)
    res = evaluator(rows, immune=False)
    clone = pickle.loads(pickle.dumps(EngineEvaluator(short(human.p, 2.0), K=1)))
    assert clone.fingerprint == evaluator.fingerprint
    assert_same_result(clone(rows), res)
    assert res.margin.c11[1] == -1 and np.isnan(res.M_imm).all()
    with pytest.raises(ValueError, match="one member"):
        EngineEvaluator(human.p.tile(2))


def test_screen_runner_with_the_real_engine_and_catalog(tmp_path):
    """The engine as the kernel of ``screen/runner.py`` with real catalog genotypes (3 loci + controls, nominal
    singles and pairs, 3-year horizon): margins come from ``evaluate``; sham and decoy controls score exactly 0."""
    cfg = config_from_mapping({
        "run": {"name": "engine", "profile": "human", "seed": 1, "calibrated": False, "horizon_y": 3.0,
                "out_dir": str(tmp_path)},
        "screen": {"kernel": "engine", "panel": "core", "loci": ["INS_null", "EIF2AK3_lof", "KCNJ11_gof_mild"],
                   "stages": ["N"], "parameter_map": False, "workers": 1}})
    # the acceptance gate (SPEC 9): no protocol has judged the hard rows yet, so the real engine is refused ...
    with pytest.raises(ScreenError, match="UNVERIFIED"):
        run_screen(cfg, resume=False, workers=1)
    # ... unless the override is given explicitly; the manifest records it
    cfg = dataclasses.replace(cfg, require_acceptance="unverified")
    store = RunStore(run_screen(cfg, resume=False, workers=1))
    acceptance = store.read_manifest()["acceptance"]
    assert acceptance["applied"] and acceptance["gate"] == "unverified" and acceptance["override"] is True
    genotypes = store.read("genotypes").set_index("genotype_id")
    assert genotypes.at["EIF2AK3:EIF2AK3_lof/+", "labels"] == "quarantined,calibrated_severity"      # SPEC 9.6
    assert genotypes.at["INS:INS_null/+", "labels"] == ""
    evals = store.read("evals").set_index("genotype_id")
    assert len(evals) == 1 + 13 + 13 * 12 // 2
    assert evals.loc["WT", "class"] == "normal" and evals.loc["WT", "M11"] == 4.5 and evals.loc["WT", "c11"] == 1
    assert np.isfinite(evals.loc["WT", "M_imm"]) and not evals["invalid"].any()
    assert evals.loc["KCNJ11:KCNJ11_gof_mild/+", "G_fast_1y"] == pytest.approx(5.79, rel=0.01)
    assert evals.loc["KCNJ11:KCNJ11_gof_mild/+", "n_fallback"] > 0
    shams = [g for g in evals.index if g.startswith("SHAM") and "|" not in g]
    for column in ("M7", "M11", "M_imm", "lnF", "G_fast_end", "D_cum"):
        assert (evals.loc[shams, column] == evals.loc["WT", column]).all(), column
    controls = store.read("controls")
    assert controls["passed"].all()
    eps = store.read("epistasis")
    sham_rows = eps[eps["set_id"].str.contains("SHAM")]
    assert len(sham_rows) and (sham_rows["eps_M"] == 0.0).all()


def test_catalog_backend_serves_environment_pseudo_loci(human):
    """SPEC 6.7 / 7.1: OB and the IMM levels are parameter rows on ``env.*``; PX50 (an event) is not."""
    backend = CatalogBackend(human.cat, "environment", None)
    by_id = {locus.id: locus for locus in backend._loci}
    assert set(by_id) == {"OB"} | {f"IMM_L{k}" for k in range(-6, 1)} and backend.skipped_environment == ("PX50",)
    assert by_id["OB"].effects[0].param == "env.ffa_mode" and by_id["OB"].effects[0].value == 2.0
    assert by_id["IMM_L-4"].effects[0].param == "env.E" and by_id["IMM_L-4"].effects[0].value == 2.0 ** -4
    cfg = config_from_mapping({"run": {"name": "env", "profile": "human", "calibrated": False},
                               "screen": {"kernel": "engine", "panel": "environment"}})
    gene = CatalogBackend(human.cat, "core", None).loci(cfg)[0]
    composed = backend.compose(cfg, [(by_id["OB"],), (gene, by_id["IMM_L-4"]), ()], np.array([-1, -1, -1]))
    p = composed.params
    np.testing.assert_array_equal(p["env.ffa_mode"][:, 0], [2.0, 0.0, 0.0])
    np.testing.assert_array_equal(p["env.E"][:, 0], [0.0, 2.0 ** -4, 0.0])
    changed = [name for name in gene.params if p[name][1, 0] != p[name][2, 0]]
    assert changed == list(gene.params) and not composed.clipped.any()


# ---------------------------------------------------------------------------------------------------------------------
# slow: full evaluations, the explicit reference run, the batch of 2000
# ---------------------------------------------------------------------------------------------------------------------
PANEL = ["wt", GCK_HET, KATP_STRONG, KATP_MILD, NRF2_RED, PAIR, INS_MIS, INS_MIS_CHOP, PERK_HOM, WFS1_HOM, ZNT8_HET,
         "BCL2L11:BCL2L11_null/BCL2L11_null", "TXNIP:TXNIP_null/TXNIP_null", "GCK:GCK_gof/+", "HNF1A:HNF1A_lof/+",
         GLUT_HET, GLUT_HOM]
# Appendix B.4: (M7, M11) for K = 1 and K = 3; -1.00 = censored at the lower bracket. The two SLC2A2 rows are those
# of SPEC 8.4.1 item 5 (validation prototype with the converged (R1)).
PANEL_MARGINS = {
    1: [(2.23, 2.23), (0.70, 3.30), (-1.0, -1.0), (1.77, 1.95), (None, 1.98), (None, 1.02), (-1.0, -1.0),
        (-1.0, -1.0), (-1.0, -1.0), (-1.0, -1.0), (2.36, 2.36), (2.30, 3.11), (2.45, 3.17), (1.52, 1.52), (1.55, 2.02),
        (2.27, 2.30), (-1.0, 3.48)],
    3: [(2.17, 2.17), (0.70, 3.23), (-1.0, -1.0), (1.73, 1.89), (None, None), (None, None), (-1.0, -1.0),
        (-1.0, -1.0), (-1.0, -1.0), (-0.98, -0.98), (2.30, 2.30), (2.30, 3.08), (2.45, 3.14), (1.45, 1.45), (1.55, 1.98),
        (2.23, 2.23), (-1.0, 3.48)],
}


@pytest.mark.slow
@pytest.mark.parametrize("K", [1, 3])
def test_evaluate_reproduces_the_appendix_b_panel(K, human):
    """Full evaluations (40 y, ladder + 4 bisection rounds) of the catalog panel: margins within 0.05 of
    Appendix B.4, the STD outcomes, and the synergy example of B.5 (KCNJ11_gof_mild het x NFE2L2_red het)."""
    res = evaluate(genotype_rows(human, PANEL), human.ref[K], immune=(K == 1))
    row = {g: i for i, g in enumerate(PANEL)}
    for i, (M7, M11) in enumerate(PANEL_MARGINS[K]):
        if M7 is not None:
            assert res.margin.M7[i] == pytest.approx(M7, abs=0.05), (PANEL[i], "M7")
        if M11 is not None:
            assert res.margin.M11[i] == pytest.approx(M11, abs=0.05), (PANEL[i], "M11")
    assert not res.margin.nonmonotone.any() and not res.flags["invalid"].any()
    np.testing.assert_array_equal(res.margin.c11[[row[g] for g in (KATP_STRONG, INS_MIS, INS_MIS_CHOP, PERK_HOM)]], -1)
    # SLC2A2_lof hom with the converged (R1): M7 censored low (dx7 from t = 0 at every level), M11 exact
    assert res.margin.c7[row[GLUT_HOM]] == -1 and res.margin.c11[row[GLUT_HOM]] == 0
    assert res.std["t_dx7"][row[GLUT_HOM]] == 0.0 and np.isnan(res.std["t_dx11"][row[GLUT_HOM]])
    assert res.std["G_fast_end"][row[GLUT_HOM]] == pytest.approx(8.00, rel=0.01)
    assert res.std["F_end"][row[GLUT_HOM]] == pytest.approx(1.025, abs=0.02)        # no cell loss, no expansion
    assert res.std["D_cum"][row[GLUT_HOM]] < res.std["D_cum"][0]                    # fewer deaths than the wild type
    assert res.std["class"][row[GLUT_HET]] == "normal"
    # SLC30A8 loss of function het: M11 +0.13 against the wild type (G17)
    assert res.margin.M11[row[ZNT8_HET]] - res.margin.M11[0] == pytest.approx(0.13, abs=0.05)
    # the synergy example: eps_M = M_ab - M_a - M_b + M_wt
    eps = lambda M: M[row[PAIR]] - M[row[KATP_MILD]] - M[row[NRF2_RED]] + M[0]
    assert eps(res.margin.M11) == pytest.approx(-0.69 if K == 1 else -0.66, abs=0.05)
    if K == 1:
        assert eps(res.margin.M7) == pytest.approx(-0.81, abs=0.07)
    # STD outcomes (table columns "at S = 2", K = 1) and classes
    std = res.std
    t_pair = 21.1 if K == 1 else 13.8
    assert std["t_dx7"][row[PAIR]] == pytest.approx(t_pair, abs=0.15)
    assert np.isnan(std["t_dx7"][[row[KATP_MILD], row[NRF2_RED]]]).all()       # both singles tolerated at STD
    assert std["class"][0] == "normal" and std["class"][row[GCK_HET]] == "set_point"
    assert std["class"][row["GCK:GCK_gof/+"]] == "hyperinsulinism"
    assert std["class"][row[INS_MIS]] == "cell_loss" and std["class"][row[WFS1_HOM]] == "cell_loss"
    if K == 1:
        assert std["G_fast_end"][0] == pytest.approx(5.17, rel=0.01)
        assert std["G_fast_end"][row[GCK_HET]] == pytest.approx(7.08, rel=0.01)
        # functional mass at the STD horizon (B.4 "at S = 2": cell number 1.31 / 1.08 / 0.00 with Id 1.00 / 1.00)
        assert std["F_end"][0] == pytest.approx(1.31, abs=0.02) and std["F_end"][row[GCK_HET]] == pytest.approx(1.08, abs=0.02)
        assert std["F_end"][row[INS_MIS]] < 1e-3                             # extinct: eps_F floors it at 1e-3
        assert std["lnF"][row[GCK_HET]] == pytest.approx(math.log(1.08 / 1.31), abs=0.03)
        assert std["t_dx7"][row[GCK_HET]] == pytest.approx(7.07, abs=0.1) and np.isnan(std["t_dx11"][row[GCK_HET]])
        assert std["t_dx11"][row[KATP_STRONG]] == pytest.approx(1.60, abs=0.1)
        assert (std["t_dx7"][row[INS_MIS]], std["t_dx11"][row[INS_MIS]]) == pytest.approx((0.30, 0.47), abs=0.1)
        assert (std["t_dx7"][row[INS_MIS_CHOP]], std["t_dx11"][row[INS_MIS_CHOP]]) == pytest.approx((0.40, 1.11), abs=0.1)
        assert (std["t_dx7"][row[PERK_HOM]], std["t_dx11"][row[PERK_HOM]]) == pytest.approx((1.21, 3.81), abs=0.1)
        assert (std["t_dx7"][row[WFS1_HOM]], std["t_dx11"][row[WFS1_HOM]]) == pytest.approx((6.60, 6.96), abs=0.1)
        assert std["G_fast_end"][row[PAIR]] == pytest.approx(11.0, rel=0.02)
        # immune ladder: the wild type first fails at 2^-4, BIM-null at 2^-3 (Appendix B.4)
        assert res.M_imm[0] == -4.5 and res.M_imm[row["BCL2L11:BCL2L11_null/BCL2L11_null"]] == -3.5


@pytest.mark.slow
def test_class_reads_the_death_component_at_the_dx11_crossing(human):
    """SPEC 5.4: ``dx11`` at STD is ``secretory_failure`` if ``L_death < 0.2`` AT THE CROSSING. Appendix B.5:
    NFE2L2_red x HNF1A_lof has ``dx7 = dx11`` at 7.1 y with cell number 1.02 ("secretory, not cell loss"); against
    the wild type, which expands to 1.31 at STD, the death component is small at the crossing but 0.22 at the
    horizon, so reading it at the horizon instead would call the pair ``cell_loss``."""
    res = evaluate(genotype_rows(human, ["HNF1A:HNF1A_lof/+ | " + NRF2_RED]), human.ref[1])
    std = res.std
    assert (std["t_dx7"][0], std["t_dx11"][0]) == pytest.approx((7.1, 7.1), abs=0.1)
    assert res.margin.M11[0] == pytest.approx(0.67, abs=0.05)
    assert 0.2 <= std["L_death_60"][0] < 0.5 and std["L_death_30"][0] < 0.2
    assert std["class"][0] == "secretory_failure"


@pytest.mark.slow
def test_n03_step_size_convergence_against_the_explicit_half_day_run(human):
    """N03: on the demand ladder, t_dx7 within 0.06 y and t_dx11 within 0.10 y of the fully explicit 0.5-day run
    (explicit gamma, explicit store) at 5-day steps; with the explicit store update at 5-day steps t_dx11 is off
    by about 2 years and the test must fail; margins at 2.5-day and 5-day steps differ by less than 0.05."""
    failing = np.array([5.66, 8.0, 11.3, 16.0])
    env = load_scenario("REF", "human", 4, registry=human.reg).with_changes(S_target=failing)
    ref = human.ref[1]
    explicit = human.p.replace({"num.implicit_gamma": 0.0, "num.implicit_store": 0.0})
    truth = simulate(explicit, env, ref=ref, years=18.0, dt=0.5)
    kernel = simulate(human.p, env, ref=ref, years=18.0, dt=5.0)
    assert np.abs(kernel.t_dx7 - truth.t_dx7).max() < 0.06
    assert np.abs(kernel.t_dx11 - truth.t_dx11).max() < 0.10
    half = simulate(human.p, env, ref=ref, years=18.0, dt=2.5)
    assert np.abs(half.t_dx7 - truth.t_dx7).max() < 0.03 and np.abs(half.t_dx11 - truth.t_dx11).max() < 0.05
    euler_store = simulate(human.p.replace({"num.implicit_store": 0.0}), env, ref=ref, years=18.0, dt=5.0)
    assert np.abs(euler_store.t_dx11 - truth.t_dx11).max() > 1.0
    m5 = critical_margins(human.p, ref)
    m25 = critical_margins(human.p.replace({"num.dt": 2.5}), ref)
    assert abs(m5.M7[0] - m25.M7[0]) < 0.05 and abs(m5.M11[0] - m25.M11[0]) < 0.05
    assert m5.M11[0] == pytest.approx(2.234, abs=0.02)


@pytest.mark.slow
def test_n07_evaluate_in_a_batch_of_2000(human):
    """N07 as written: a row's EvalResult is bitwise identical alone, in a batch of 7 and in a batch of 2000."""
    seven = evaluation_rows(human, 3.0)
    ref = human.ref[3]
    res7 = evaluate(seven, ref, immune=True)
    assert_same_result(evaluate(seven.take([2]), ref, immune=True), res7.take([2]))
    big = ParamSet.concat([short(crowd(human, 1000), 3.0), seven, short(crowd(human, 993, seed=11), 3.0)])
    res2000 = evaluate(big, ref, immune=True)
    assert big.n == 2000
    assert_same_result(res2000.take(slice(1000, 1007)), res7)


@pytest.mark.slow
def test_hazard_clamp_names_the_mechanism_of_the_synergy_pair(human):
    """Appendix B.5: KCNJ11_gof_mild x NFE2L2_red at STD fails by cell death: with the hazard clamped to
    baseline there is no event and glucose stays near 6.5 mM."""
    p = genotype_rows(human, [PAIR])
    env = load_scenario("STD", "human", registry=human.reg)
    free = simulate(p, env, ref=human.ref[1], record=("G_fast", "B"))
    clamped = simulate(p, env, ref=human.ref[1], record=("G_fast", "B"), clamps=("hazard",))
    assert free.t_dx7[0] == pytest.approx(21.1, abs=0.15) and free.records["B"][-1, 0] == pytest.approx(0.39, abs=0.03)
    assert np.isnan(clamped.t_dx7[0]) and clamped.records["G_fast"][-1, 0] == pytest.approx(6.5, abs=0.15)


@pytest.mark.slow
def test_n03_event_times_of_failing_genotypes_against_the_explicit_half_day_run(human):
    """SPEC 4.7 (table added by 8.4.1): the N03 limits (0.06 / 0.10 y) hold for the wild type on the demand
    ladder; genotypes that fail at ``REF`` are within 0.15 y of the fully explicit 0.5-day run at 5-day steps and
    within 0.08 y at the 2.5-day steps of the confirmation of hits (largest measured over K = 1, 3, 7: 0.140 y and
    0.071 y; this test runs K = 1). Measured (K = 1), t_dx7 / t_dx11: WFS1_lof hom
    -0.130 / -0.112 and -0.041 / -0.037; EIF2AK3_lof hom +0.122 / +0.137 and +0.060 / +0.062; INS_misfold het
    +0.100 / +0.095 and +0.059 / +0.047."""
    p = genotype_rows(human, [WFS1_HOM, PERK_HOM, INS_MIS])
    env = load_scenario("REF", "human", 3, registry=human.reg)
    ref = human.ref[1].tile(3)
    explicit = p.replace({"num.implicit_gamma": 0.0, "num.implicit_store": 0.0})
    truth = simulate(explicit, env, ref=ref, years=16.0, dt=0.5)
    assert truth.t_dx7 == pytest.approx([14.58, 2.51, 0.215], abs=0.01)
    assert truth.t_dx11 == pytest.approx([14.93, 6.86, 0.385], abs=0.01)
    screen = simulate(p, env, ref=ref, years=16.0, dt=5.0)
    confirm = simulate(p, env, ref=ref, years=16.0, dt=2.5)
    for event, d5, d25 in (("t_dx7", (-0.130, 0.122, 0.100), (-0.041, 0.060, 0.059)),
                           ("t_dx11", (-0.112, 0.137, 0.095), (-0.037, 0.062, 0.047))):
        err5 = getattr(screen, event) - getattr(truth, event)
        err25 = getattr(confirm, event) - getattr(truth, event)
        assert err5 == pytest.approx(d5, abs=0.01), event
        assert err25 == pytest.approx(d25, abs=0.01), event
        assert np.abs(err5).max() < 0.15 and np.abs(err25).max() < 0.08                    # the stated accuracy
        assert np.all(np.abs(err25) < np.abs(err5))                                       # half step: closer
    # ... and that is outside the wild-type limits of N03 at 5-day steps (0.06 y for t_dx7, 0.10 y for t_dx11)
    assert np.abs(screen.t_dx7 - truth.t_dx7).min() > 0.06
    assert np.abs(screen.t_dx11 - truth.t_dx11)[:2].min() > 0.10


@pytest.mark.slow
def test_a_reported_hit_is_confirmed_at_half_step_and_seven_classes(human, tmp_path):
    """SPEC 7.8 with the real engine on the first pair of Appendix B.5 (KCNJ11_gof_mild x NFE2L2_red): the screen
    (K = 1, 5-day steps) finds M11 1.02, eps_M -0.69, dx7 at STD at 21.1 y; the confirmation stage re-evaluates
    the pair and its subsets at 2.5-day steps with K = 7 and 6 bisection rounds (B.5: half step -0.69, K = 7
    -0.66, dx7 at 13.8 y with K = 3)."""
    cfg = config_from_mapping({
        "run": {"name": "confirm", "profile": "human", "seed": 1, "calibrated": False, "out_dir": str(tmp_path)},
        "screen": {"kernel": "engine", "panel": "core", "loci": ["KCNJ11_gof_mild", "NFE2L2_red"], "stages": ["N"],
                   "workers": 1, "require_acceptance": "unverified"}})
    backend = CatalogBackend(human.cat, "core", None, controls=False)
    store = RunStore(run_screen(cfg, resume=False, workers=1, backend=backend))
    (hit,) = store.read("confirmation").to_dict("records")
    assert hit["table"] == "synergy" and hit["set_id"] == PAIR and hit["phenotype"] == "M11"
    assert (hit["dt"], hit["K"], hit["dt_confirm"], hit["K_confirm"], hit["rounds_confirm"]) == (5.0, 1, 2.5, 7, 6)
    assert hit["M_set"] == pytest.approx(1.02, abs=0.05) and hit["eps_M"] == pytest.approx(-0.69, abs=0.05)
    assert hit["t_dx7"] == pytest.approx(21.1, abs=0.1) and math.isnan(hit["t_dx11"])
    assert hit["eps_M_confirm"] == pytest.approx(-0.66, abs=0.05)
    assert hit["class"] == hit["class_confirm"] == "synergistic" and hit["confirmed"] and hit["same_class"]
    assert hit["t_dx7_confirm"] == pytest.approx(13.8, abs=0.3)          # K = 7 is within 0.04 of K = 3 on margins
    assert hit["t_dx7_confirm"] < hit["t_dx7"] - 5.0                     # the event time moves by years with K (4.8)
    plan = store.read_plan("C")
    assert set(plan["genotype_id"]) == {"WT", KATP_MILD, NRF2_RED, PAIR} and (plan["dt"] == 2.5).all()
    manifest = store.read_manifest()
    assert manifest["confirmation"]["hits"] == manifest["confirmation"]["confirmed"] == 1
