"""Unit tests of the organism layer (build unit U4): glucose solve, environment and scenarios, read-outs.

Covers test N06 of SPEC 9.1 with a synthetic insulin function (Newton and bisection agree to 1e-8; residual
monotone in G; fall-backs below 0.1% of solves; zero secretion gives the renal-limited glucose), the per-row
fall-back rule behind N07, the scenario table of SPEC 4.5, the definitions of SPEC 5.1-5.4 and regression values
of SPEC 4.4 / 4.6 / Appendix B (reference individual; converged solves of the validation prototype).
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from betacell.organism import environment as envmod
from betacell.organism import glucose as glu
from betacell.organism import readouts as rd
from betacell.organism.environment import (HoursScenario, Ladder, apply_events, at_level, drug_event, env_at,
                                           environment_from_params, event_schedule, event_step, horizon_years,
                                           ladder_environment, ladder_levels, load_hours_scenario, load_ladder,
                                           load_scenario, resistance, scenario_ids)
from betacell.organism.glucose import (GlucoseSolution, glucose_residual, glucose_supply, initial_glucose,
                                       make_insulin_fn, plasma_insulin, renal_cap, renal_loss, required_insulin,
                                       solve_glucose)
from betacell.organism.readouts import (LOSS_COMPONENTS, READOUT_NAMES, a1c_inf, a1c_step, advance_sustained,
                                        cell_number, class_mean, disposition_index, dx7_condition, dx11_condition,
                                        dx11_glucose_threshold, functional_mass, homa, hypo_flag, ifg_flag,
                                        loss_decomposition, mean_glucose, outcome_class, secretory_capacity)
from betacell.types import INC, OUTCOME_CLASSES, EnvNow, Environment, Event, SlowState


# ---------------------------------------------------------------------------------------------------------------------
# synthetic insulin function (N06)
# ---------------------------------------------------------------------------------------------------------------------
def _dose_response(G, inc, K=8.0, n=4.0, basal=0.02, incretin=0.7):
    """Sigmoid per-cell secretion with a basal rate and an incretin gain; increasing in G."""
    Gn = np.power(G, n)
    return (basal + Gn / (K ** n + Gn)) * (1.0 + incretin * inc)


def synthetic_insulin(p, mass=1.0, **shape):
    """``insulin_fn`` of a toy organism: plasma insulin = kappa * mass * sigmoid(G), scaled so that a row with
    ``mass = 1`` and ``S = 1`` fasts at ``org.G_fast_ref``."""
    G_ref = p.scalar("org.G_fast_ref")
    kappa = float(required_insulin(initial_glucose(p), p)[0, 0]) / float(_dose_response(G_ref, 0.0, **shape))
    mass = np.asarray(mass, dtype=np.float64).reshape(-1)

    def insulin_fn(G, inc):
        isr = _dose_response(G, inc, **shape)
        return kappa * mass * isr, isr

    return insulin_fn


def _panel(rng, n):
    """Random rows: secreting mass in [0, 3] (a tenth with none) and resistance fold in [0.5, 16]."""
    mass = rng.uniform(0.05, 3.0, n)
    mass[rng.random(n) < 0.1] = 0.0
    S = np.exp2(rng.uniform(-1.0, 4.0, n))
    return mass, S


def test_n06_reference_row_fasts_at_the_reference_glucose(p):
    sol = solve_glucose(synthetic_insulin(p), p, 1.0, glucose_supply(p))
    assert isinstance(sol, GlucoseSolution)
    assert sol.G.shape == sol.I.shape == sol.residual.shape == (2, 1)
    assert sol.G[0, 0] == pytest.approx(p.scalar("org.G_fast_ref"), abs=1e-9)
    assert sol.G[1, 0] > sol.G[0, 0] and sol.I[1, 0] > sol.I[0, 0]      # the meal raises glucose and insulin
    assert sol.n_fallback.shape == (1,) and sol.n_fallback.dtype.kind == "i"


def test_n06_residual_is_monotone_in_glucose(p, rng):
    mass, S = _panel(rng, 40)
    fn = synthetic_insulin(p, mass)
    grid = np.linspace(p.scalar("num.G_lo"), p.scalar("num.G_hi"), 400)
    R = glucose_supply(p)
    res = np.stack([glucose_residual(np.full((2, 40), g), fn(np.full((2, 40), g), INC[:, :, 0])[0], p, S, R)
                    for g in grid])
    assert np.all(np.diff(res, axis=0) > 0.0)
    assert np.all(res[0] < 0.0) and np.all(res[-1] > 0.0)               # the bracket holds exactly one root
    # at fixed insulin the residual rises at least as fast as insulin-independent disposal
    fixed = np.stack([glucose_residual(np.full((2, 1), g), np.full((2, 1), 7.0), p, 1.0, R) for g in grid])
    assert np.all(np.diff(fixed, axis=0) >= p.scalar("org.E_G0") * np.diff(grid)[:, None, None] * (1 - 1e-9))


def test_n06_newton_and_bisection_agree_to_1e8(p, rng):
    mass, S = _panel(rng, 300)
    fn = synthetic_insulin(p, mass)
    R = glucose_supply(p)
    bis = solve_glucose(fn, p, S, R, method="bisect")
    assert np.all(bis.n_fallback == 0)
    cold = solve_glucose(fn, p, S, R)                                   # cold start: accepted rows are within tolerance
    assert np.all(np.abs(cold.residual) <= p.scalar("num.newton_tol") * R * (1 + 1e-9))
    warm = solve_glucose(fn, p, S, R, cold.G)                           # the kernel's situation: warm start
    assert np.all(warm.n_fallback == 0)
    assert np.max(np.abs(warm.G - bis.G)) < 1e-8
    assert np.max(np.abs(warm.I - bis.I)) < 1e-6
    # fully converged Newton (more iterations, no warm start) agrees as well
    many = solve_glucose(fn, p.replace({"num.newton_iter": 30.0}), S, R)
    assert np.all(many.n_fallback == 0)
    assert np.max(np.abs(many.G - bis.G)) < 1e-8
    assert np.max(np.abs(bis.residual)) < 1e-6


def test_n06_zero_secretion_gives_the_renal_limited_glucose(p):
    silent = lambda G, inc: (np.zeros_like(G), None)
    R = glucose_supply(p)
    for method in ("newton", "bisect"):
        sol = solve_glucose(silent, p, 1.0, R, method=method)
        # SPEC 4.4: (R0 + k_ren G_ren)/(E_G0 + k_ren) = 14.51 mM fasting, 22.2 mM fed, in both profiles
        assert sol.G[:, 0] == pytest.approx([14.511, 22.246], abs=1.5e-3)
        assert sol.G == pytest.approx(renal_cap(p), abs=1e-3)
        assert np.all(sol.I == 0.0)
    # insulin resistance is irrelevant without insulin; a secreting mass of zero is the same thing
    dead = solve_glucose(synthetic_insulin(p, 0.0), p, 7.0, R, method="bisect")
    assert dead.G[:, 0] == pytest.approx([14.5107, 22.2462], abs=1e-4)
    # exact balance without insulin: E_G0 G + renal loss = R
    assert p["org.E_G0"][:, 0] * dead.G + renal_loss(dead.G, p) == pytest.approx(R, rel=1e-9)
    # the solver's residual reads the ROW's renal threshold (gene handle org.G_ren, e.g. HNF1A x0.7): the
    # renal-limited glucose follows it row by row, with both methods
    rows = p.replace({"org.G_ren": [7.0, 10.0, 12.5]})
    for method in ("newton", "bisect"):
        sol = solve_glucose(silent, rows, 1.0, glucose_supply(rows), method=method)
        assert sol.G == pytest.approx(renal_cap(rows), abs=1e-3)
        assert np.all(np.diff(sol.G, axis=1) > 1.0)                 # 7.0 -> 10.0 -> 12.5 mM moves the cap by > 1 mM


def test_n06_fallbacks_are_rare_on_a_warm_started_panel(p, rng):
    """A panel of 200 synthetic trajectories: resistance ramps up while secreting mass adapts or collapses."""
    n, steps = 200, 150
    S_target = np.exp2(rng.uniform(0.0, 4.0, n))
    collapse = rng.random(n) < 0.3
    R = glucose_supply(p)
    start = solve_glucose(synthetic_insulin(p), p, 1.0, R, method="bisect").G
    G = np.broadcast_to(initial_glucose(p, start[1]), (2, n))           # first-step rule: (G_fast_ref, G_fed_ref)
    fallbacks = np.zeros(steps, dtype=int)
    for i in range(steps):
        frac = min(i / 100.0, 1.0)
        S = S_target ** frac
        mass = np.where(collapse, np.exp(-0.05 * i), 1.0 + 0.6 * frac)
        sol = solve_glucose(synthetic_insulin(p, mass), p, S, R, G)
        assert np.all(np.abs(sol.residual) <= p.scalar("num.newton_tol") * R)
        fallbacks[i] = sol.n_fallback.sum()
        G = sol.G
    assert fallbacks.sum() < 1e-3 * 2 * n * steps                       # N06: below 0.1% of solves
    assert fallbacks[2:].sum() == 0                                     # Appendix B.2: none after the cold start


def test_fallback_is_chosen_per_row_and_counted(p, rng):
    """With three Newton iterations from a distant start some rows miss the tolerance: only they are replaced."""
    mass, S = _panel(rng, 500)
    few = p.replace({"num.newton_iter": 3.0})
    fn = synthetic_insulin(p, mass)
    R = glucose_supply(p)
    inc = INC[:, :, 0]
    sol = solve_glucose(fn, few, S, R)
    bis = solve_glucose(fn, few, S, R, method="bisect")
    assert 0 < (sol.n_fallback > 0).sum() < 500                         # a mixed batch
    assert set(np.unique(sol.n_fallback)) <= {0, 1, 2}
    # the plain Newton iterate of SPEC 4.7 step 1, written out
    G = np.array(np.broadcast_to(initial_glucose(few), (2, 500)))
    for _ in range(3):
        f0 = glucose_residual(G, fn(G, inc)[0], few, S, R)
        h = few.scalar("num.newton_fd") * G
        f1 = glucose_residual(G + h, fn(G + h, inc)[0], few, S, R)
        step = np.clip(-f0 * h / (f1 - f0), -few.scalar("num.newton_dn") * G, few.scalar("num.newton_up") * G)
        G = np.clip(G + step, few.scalar("num.G_lo"), few.scalar("num.G_hi"))
    missed = np.abs(glucose_residual(G, fn(G, inc)[0], few, S, R)) > few.scalar("num.newton_tol") * R
    assert np.array_equal(missed.sum(axis=0), sol.n_fallback)
    assert np.array_equal(sol.G[~missed], G[~missed])                   # converged rows keep their Newton result
    assert np.array_equal(sol.G[missed], bis.G[missed])                 # the others take the bisection result
    assert np.max(np.abs(sol.residual[missed])) < 1e-6
    # insulin and aux belong to the returned glucose
    I_final, aux_final = fn(sol.G, inc)
    assert np.array_equal(sol.I, I_final) and np.array_equal(sol.aux, aux_final)


@pytest.mark.parametrize("iterations", [3.0, 4.0])
def test_n07_rows_are_bitwise_independent_of_their_batch(p, rng, iterations):
    """A row alone, in a batch of 7 and in a batch of 2000; the batches mix rows with and without fall-back."""
    q = p.replace({"num.newton_iter": iterations})
    mass, S = _panel(rng, 2000)
    R = glucose_supply(q)
    big = solve_glucose(synthetic_insulin(q, mass), q, S, R)
    with_fallback, without = np.flatnonzero(big.n_fallback > 0), np.flatnonzero(big.n_fallback == 0)
    assert len(with_fallback) >= 4 and len(without) >= 3
    seven = np.sort(np.concatenate([with_fallback[[0, 1, -2, -1]], without[[0, len(without) // 2, -1]]]))
    mid = solve_glucose(synthetic_insulin(q, mass[seven]), q, S[seven], R)
    for field in ("G", "I", "residual", "n_fallback"):
        assert np.array_equal(getattr(mid, field), getattr(big, field)[..., seven]), field
    for j, row in enumerate(seven):
        alone = solve_glucose(synthetic_insulin(q, mass[row]), q, S[row], R)
        for field in ("G", "I", "residual", "n_fallback"):
            assert np.array_equal(getattr(alone, field)[..., 0], getattr(mid, field)[..., j]), (field, row)


def test_restricted_fallback_evaluates_only_failing_rows_and_gives_identical_results(p, rng):
    mass, S = _panel(rng, 400)
    one = p.replace({"num.newton_iter": 3.0})
    R = glucose_supply(one)
    full = solve_glucose(synthetic_insulin(one, mass), one, S, R)
    assert 0 < (full.n_fallback > 0).sum() < 400
    seen = []

    def restrict(rows):
        seen.append(rows)
        return synthetic_insulin(one, mass[rows])

    part = solve_glucose(synthetic_insulin(one, mass), one, S, R, restrict=restrict)
    assert len(seen) == 1 and np.array_equal(seen[0], np.flatnonzero(full.n_fallback > 0))
    for field in ("G", "I", "residual", "n_fallback"):
        assert np.array_equal(getattr(part, field), getattr(full, field)), field
    # no fall-back, no call
    seen.clear()
    solve_glucose(synthetic_insulin(p, mass), p, S, R, full.G, restrict=restrict)
    assert seen == []


def test_solver_keeps_glucose_inside_its_limits_and_flags_nonfinite_rows(p):
    R = glucose_supply(p)
    flood = lambda G, inc: (np.full_like(G, 1e9), None)                 # absurd insulin: root below G_lo
    low = solve_glucose(flood, p, 1.0, R)
    assert low.G == pytest.approx(np.full((2, 1), p.scalar("num.G_lo")), abs=1e-9)
    assert np.all(low.n_fallback == 2)                                  # the residual cannot be met: counted
    broken = lambda G, inc: (np.where(np.arange(G.shape[1]) == 1, np.nan, 5.0) * np.ones_like(G), None)
    sol = solve_glucose(broken, p.tile(1), np.ones(3), R)
    assert np.array_equal(sol.n_fallback, [0, 2, 0])                    # a non-finite row never passes as converged
    assert np.all(np.isfinite(sol.G)) and np.all(np.isnan(sol.residual[:, 1]))
    assert np.all(np.abs(sol.residual[:, [0, 2]]) <= p.scalar("num.newton_tol") * R)


def test_solver_inputs_shapes_and_errors(p):
    fn = synthetic_insulin(p, [1.0, 0.5, 2.0])
    R = glucose_supply(p)
    a = solve_glucose(fn, p, np.array([1.0, 2.0, 4.0]), R)
    b = solve_glucose(fn, p, np.array([[1.0], [2.0], [4.0]]), np.broadcast_to(R, (2, 3)))
    assert a.G.shape == (2, 3) and np.array_equal(a.G, b.G)
    # trailing class axis of size 1 on the insulin is accepted
    c = solve_glucose(lambda G, inc: (fn(G, inc)[0][..., None], None), p, [1.0, 2.0, 4.0], R)
    assert np.array_equal(a.G, c.G)
    # explicit start and incretin state
    d = solve_glucose(fn, p, [1.0, 2.0, 4.0], R, a.G, inc=[0.0, 1.0])
    assert d.G == pytest.approx(a.G, abs=1e-4)
    no_incretin = solve_glucose(fn, p, [1.0, 2.0, 4.0], R, a.G, inc=[0.0, 0.0])
    assert np.all(no_incretin.G[1] > d.G[1]) and no_incretin.G[0] == pytest.approx(d.G[0], abs=1e-4)
    with pytest.raises(ValueError, match="unknown method"):
        solve_glucose(fn, p, 1.0, R, method="secant")
    with pytest.raises(ValueError, match="operating points"):
        solve_glucose(fn, p, 1.0, np.ones((3, 1)))
    with pytest.raises(ValueError):
        solve_glucose(fn, p, 1.0, 47.96)


def test_supply_start_value_and_required_insulin(reg_human, reg_mouse):
    for reg, G_ref, I_ref in ((reg_human, 5.0, 6.79), (reg_mouse, 6.0, 5.46)):
        p = reg.defaults()
        R = glucose_supply(p)
        assert R.shape == (2, 1) and R[:, 0] == pytest.approx([47.96, 2.2 * 47.96])
        assert np.array_equal(initial_glucose(p), [[G_ref], [G_ref]])
        assert np.array_equal(initial_glucose(p, np.array([[G_ref + 0.4]])), [[G_ref], [G_ref + 0.4]])
        I = required_insulin(initial_glucose(p), p)
        assert I[0, 0] == pytest.approx(I_ref, abs=0.005)               # SPEC 4.6: I_ref 6.79 / 5.46 uU/ml
        # (O1) holds at that insulin, renal term included; doubling resistance doubles the requirement
        assert glucose_residual(initial_glucose(p), I, p, 1.0) == pytest.approx(0.0, abs=1e-10)
        assert required_insulin(initial_glucose(p), p, S=2.0) == pytest.approx(2.0 * I)
    three = reg_human.defaults().replace({"org.meal": [2.0, 2.2, 3.0]})
    assert glucose_supply(three).shape == (2, 3)
    assert glucose_supply(three)[1] == pytest.approx(47.96 * np.array([2.0, 2.2, 3.0]))


def test_renal_term(p_human):
    G = np.array([[5.0], [10.0], [15.0], [30.0]])
    loss = renal_loss(G[:, 0][None, :], p_human)[0]
    assert loss[0] == pytest.approx(6.0 * 0.5 * np.log1p(np.exp(-10.0)))        # negligible below threshold
    assert loss[1] == pytest.approx(6.0 * 0.5 * np.log(2.0))                    # soft threshold at G_ren
    assert loss[3] == pytest.approx(6.0 * 20.0, rel=1e-9)                       # linear above it
    assert np.all(np.diff(loss) > 0.0)
    # a higher renal threshold (gene handle org.G_ren) raises the cap, a lower one lowers it
    caps = renal_cap(p_human.replace({"org.G_ren": [8.0, 10.0, 12.0]}))
    assert caps.shape == (2, 3) and np.all(np.diff(caps, axis=1) > 0.0)
    assert caps[:, 1] == pytest.approx([(47.96 + 60.0) / 7.44, (2.2 * 47.96 + 60.0) / 7.44])


def test_plasma_insulin_sums_over_secreting_cells(p_human, rng):
    B = rng.uniform(0.1, 1.0, (4, 3))
    Id = rng.uniform(0.3, 1.0, (4, 3))
    ISR = rng.uniform(0.0, 2.0, (2, 4, 3))
    kappa = rng.uniform(5e4, 1e5, (4, 1))
    I = plasma_insulin(ISR, B, Id, kappa, p_human)
    assert I.shape == (2, 4)
    expected = kappa[:, 0] * np.einsum("nk,jnk->jn", B * Id, ISR) / 700.0
    assert I == pytest.approx(expected, rel=1e-12)
    assert np.all(plasma_insulin(ISR, B, np.zeros((4, 3)), kappa, p_human) == 0.0)   # dedifferentiated cells are silent

    class Out:
        def __init__(self, isr):
            self.ISR = isr

    seen = {}

    def isr_fn(G, inc):
        seen["shapes"] = (G.shape, inc.shape)
        return Out(np.broadcast_to(G / 10.0 * (1.0 + inc), (2, 4, 3)))

    fn = make_insulin_fn(isr_fn, B, Id, kappa, p_human)
    G = np.full((2, 4), 6.0)
    I2, out = fn(G, INC[:, :, 0])
    assert seen["shapes"] == ((2, 4, 1), (2, 1, 1)) and isinstance(out, Out)
    assert np.array_equal(I2, plasma_insulin(out.ISR, B, Id, kappa, p_human))       # the same (O2), bitwise
    # the class sum of a row does not depend on the rows around it
    alone = plasma_insulin(ISR[:, 2:3], B[2:3], Id[2:3], kappa[2:3], p_human)
    assert np.array_equal(alone[:, 0], I[:, 2])
    seven = np.full((5, 7), 1.0 / 7.0)
    assert plasma_insulin(np.ones((2, 5, 7)), seven, np.ones((5, 7)), 700.0, p_human) == pytest.approx(np.ones((2, 5)))


# ---------------------------------------------------------------------------------------------------------------------
# glucose solve with Tier R as the secretion map: regression against the validation prototype (Appendix B)
# ---------------------------------------------------------------------------------------------------------------------
#: (gamma, m_ox, s_ER, C, secreting mass B*Id, S) -> glucose (fasting, fed) mM and insulin (fasting, fed) uU/ml.
#: Converged roots (60 bisection steps) of the validation prototype model.py with its own Tier R, in which the two
#: fixed-point passes of (R1) are replaced by an 80-step bisection on the transporter balance (SPEC 8.4.1: the
#: converged (R1)); kappa_I from its reference calibration (SPEC 4.6: 83716 human, 65235 mouse). The same script
#: with the two-pass prototype reproduced the earlier values of this table to the last digit.
_PROTO_KAPPA_I = {"human": 83715.85806159816, "mouse": 65235.07405866494}
_PROTO_SOLVES = {
    "human": [
        ((0.0, 1.0, 1.0, 1.0, 1.0, 1.0), (5.0, 5.383863644997275), (6.793310633883726, 15.131472693169819)),
        ((0.0, 1.0, 1.0, 1.0, 1.0, 2.0), (5.549051114047359, 5.966848014810594),
         (12.004742556006573, 27.071466917844706)),
        ((0.05, 0.9, 0.95, 0.6, 1.3, 4.0), (5.916269015537935, 6.429262439991156),
         (22.22105487037533, 49.902815018853225)),
        ((-0.04, 1.0, 1.0, 1.1, 0.5, 1.0), (6.032413784944307, 6.480019425042222),
         (5.4251708562995065, 12.368551489890606)),
        ((0.12, 0.8, 0.8, 0.1, 0.3, 5.66), (11.31094747623666, 14.452229208949749),
         (9.839582001947885, 18.924788749944447)),
        ((0.0, 1.0, 1.0, 1.0, 0.0, 1.0), (14.510703983077434, 22.246236559130487), (0.0, 0.0)),
        ((0.0, 1.0, 1.0, 1.0, 2.5, 0.5), (3.8205982987098963, 4.343273677349718),
         (4.630418485852765, 9.522161608928368)),
    ],
    "mouse": [
        ((0.0, 1.0, 1.0, 1.0, 1.0, 1.0), (6.0, 6.597898872176872), (5.460971358455738, 12.126044721971097)),
        ((0.0, 1.0, 1.0, 1.0, 1.0, 2.0), (6.622083934130195, 7.090869717377476),
         (9.669843444985295, 22.397873678906514)),
        ((0.05, 0.9, 0.95, 0.6, 1.3, 4.0), (6.971077566318961, 7.49436850196658),
         (18.12949663745301, 42.12059947464781)),
        ((-0.04, 1.0, 1.0, 1.1, 0.5, 1.0), (7.182763168167439, 7.709796669170167),
         (4.3630055250948505, 10.201230677974111)),
        ((0.12, 0.8, 0.8, 0.1, 0.3, 5.66), (10.742305368468749, 12.436743149204197),
         (12.041398533415473, 27.6701826160728)),
        ((0.0, 1.0, 1.0, 1.0, 0.0, 1.0), (14.510703983077434, 22.246236559130487), (0.0, 0.0)),
        ((0.0, 1.0, 1.0, 1.0, 2.5, 0.5), (1.90898213758748, 4.178655920831563),
         (9.86805667932026, 9.920924236766263)),
    ],
}


def _tier_r_setup(p, profile, K=1):
    """Batch of the prototype states with Tier R wired in the way the engine does it."""
    import betacell.fast.reduced as reduced           # hard import: a broken fast layer must fail, not skip
    from betacell.types import FastMods, Reference

    cases = _PROTO_SOLVES[profile]
    state = np.array([c[0] for c in cases])                             # (n, 6)
    n = state.shape[0]
    col = lambda j: np.repeat(state[:, j:j + 1], K, axis=1)
    mods = FastMods(gamma=col(0), m_ox=col(1), s_ER=col(2), C=col(3))
    ref = Reference.build(n, K, kappa_I=_PROTO_KAPPA_I[profile], **reduced.reference_constants(p))
    B = col(4) * ref.w[None, :]                                         # the secreting mass spread over the classes
    Id = np.ones((n, K))
    fn = make_insulin_fn(lambda G, inc: reduced.tier_r(G, p, mods, inc, ref), B, Id, ref.kappa_I, p)
    G_proto = np.array([c[1] for c in cases]).T                         # (2, n)
    I_proto = np.array([c[2] for c in cases]).T
    return fn, state[:, 5], G_proto, I_proto


@pytest.mark.parametrize("K", [1, 3])
def test_regression_tier_r_loop_reproduces_the_prototype_roots(p, profile, K):
    fn, S, G_proto, I_proto = _tier_r_setup(p, profile, K)
    R = glucose_supply(p)
    bis = solve_glucose(fn, p, S, R, method="bisect")
    assert bis.G == pytest.approx(G_proto, rel=1e-7)
    assert bis.I == pytest.approx(I_proto, rel=1e-6, abs=1e-9)
    assert bis.aux.ISR.shape == (2, len(S), K)                          # the Tier R record at the solution
    cold = solve_glucose(fn, p, S, R, initial_glucose(p, G_proto[1, 0]))
    assert cold.G == pytest.approx(G_proto, rel=1e-4)                   # Appendix B.4 tolerance is 1% on glucose
    warm = solve_glucose(fn, p, S, R, cold.G)
    assert np.all(warm.n_fallback == 0)
    assert np.max(np.abs(warm.G - bis.G)) < 1e-8                        # N06 with the real secretion map


def test_n07_tier_r_loop_rows_are_bitwise_independent_of_their_batch(p, profile):
    """The solver with the real secretion map: every prototype state alone equals its row in the batch, with the
    cold start of a first step (some rows fall back to bisection) and with a warm start."""
    import betacell.fast.reduced as reduced           # hard import: a broken fast layer must fail, not skip
    from betacell.types import FastMods, Reference

    fn, S, G_proto, _ = _tier_r_setup(p, profile, K=3)
    R = glucose_supply(p)
    cold = solve_glucose(fn, p, S, R, initial_glucose(p, G_proto[1, 0]))
    warm = solve_glucose(fn, p, S, R, cold.G)
    assert cold.n_fallback.sum() > 0
    ref = Reference.build(1, 3, kappa_I=_PROTO_KAPPA_I[profile], **reduced.reference_constants(p))
    for row, (state, _, _) in enumerate(_PROTO_SOLVES[profile]):
        gamma, m_ox, s_ER, C, mass, S_row = state
        full = lambda v: np.full((1, 3), v)
        mods = FastMods(gamma=full(gamma), m_ox=full(m_ox), s_ER=full(s_ER), C=full(C))
        one = make_insulin_fn(lambda G, inc: reduced.tier_r(G, p, mods, inc, ref), mass * ref.w[None, :],
                              np.ones((1, 3)), ref.kappa_I, p)
        alone = solve_glucose(one, p, S_row, R, initial_glucose(p, G_proto[1, 0]))
        again = solve_glucose(one, p, S_row, R, alone.G)
        for batch, single in ((cold, alone), (warm, again)):
            for field in ("G", "I", "residual", "n_fallback"):
                assert np.array_equal(getattr(single, field)[..., 0], getattr(batch, field)[..., row]), (field, row)


def test_regression_reference_individual_of_spec_4_4(reg_human, reg_mouse, runv_reference, printed_close):
    """Fasting 5.00 mM / 6.79 uU/ml, HOMA-IR 1.51, HOMA-B 91%, fed 5.38 mM, HbA1c estimate 4.86% (human)."""
    for reg in (reg_human, reg_mouse):
        p = reg.defaults()
        fn, S, _, _ = _tier_r_setup(p, reg.profile)
        sol = solve_glucose(fn, p, S, glucose_supply(p), initial_glucose(p))
        G, I = sol.G[:, 0], sol.I[:, 0]                                 # row 0 is the reference individual
        expect = runv_reference[reg.profile]
        assert G[0] == pytest.approx(p.scalar("org.G_fast_ref"), abs=1e-4)
        assert printed_close(G[1], *expect["G_fed_ref"])
        assert printed_close(I[0], *expect["I_ref"])
        if reg.profile == "human":
            index = homa(G[0], I[0], p)
            assert index.ir == pytest.approx(1.51, abs=0.005)
            assert index.b == pytest.approx(91.0, abs=0.5)
            assert a1c_inf(mean_glucose(sol.G, p), p)[0] == pytest.approx(4.86, abs=0.005)
        # without secreting cells both profiles sit at the renal cap (row 5)
        assert sol.G[:, 5] == pytest.approx([14.51, 22.25], abs=0.005)


def test_tier_r_loop_residual_is_monotone(p, profile):
    import betacell.fast.reduced as reduced           # hard import: a broken fast layer must fail, not skip
    from betacell.types import Reference

    ref = Reference.build(1, 1, kappa_I=_PROTO_KAPPA_I[profile], **reduced.reference_constants(p))
    mods = reduced.reference_mods(1, 1)
    one = np.ones((1, 1))
    fn = make_insulin_fn(lambda G, inc: reduced.tier_r(G, p, mods, inc, ref), one, one, ref.kappa_I, p)
    grid = np.arange(0.5, 60.0, 0.25)
    res = np.stack([glucose_residual(np.full((2, 1), g), fn(np.full((2, 1), g), INC[:, :, 0])[0], p, 1.0)
                    for g in grid])
    assert np.all(np.diff(res, axis=0) > 0.0)


# ---------------------------------------------------------------------------------------------------------------------
# environment: scenarios
# ---------------------------------------------------------------------------------------------------------------------
SPEC_SCENARIOS = {
    "human": {"days": ["REF", "DEM", "STD", "OB", "IMM", "PX50"],
              "hours": ["VITRO-G5", "VITRO-G11", "VITRO-G25", "VITRO-TG", "VITRO-TG-PULSE", "VITRO-FFA"]},
    "mouse": {"days": ["REF", "M-REF", "M-HFD", "M-PX60", "M-PX90"],
              "hours": ["VITRO-G5", "VITRO-G11", "VITRO-G25", "VITRO-TG", "VITRO-TG-PULSE", "VITRO-FFA"]},
}


def test_every_scenario_of_spec_4_5_is_present_and_loads(profile, reg):
    for mode, expected in SPEC_SCENARIOS[profile].items():
        assert list(scenario_ids(profile, mode)) == expected
    for sid in scenario_ids(profile, "days"):
        env = load_scenario(sid, profile, 3, registry=reg)
        assert isinstance(env, Environment) and env.n == 3 and env.name == sid
        assert env.age0 == reg["init.age0"].default
        assert env.ramp_y == (0.1 if sid == "M-HFD" else reg["env.ramp_y"].default)
    for sid in scenario_ids(profile, "hours"):
        assert isinstance(load_hours_scenario(sid, profile), HoursScenario)
    assert set(scenario_ids()) == {s for prof in SPEC_SCENARIOS.values() for ids in prof.values() for s in ids}


def test_scenario_definitions_match_the_spec_table(reg_human, reg_mouse):
    ref = load_scenario("REF", "human", registry=reg_human)
    assert (ref.S_target[0], ref.ffa_mode, ref.E[0], ref.events, ref.E_schedule) == (1.0, "off", 0.0, (), ())
    assert ref.ramp_y == 10.0 and ref.horizon_y is None
    assert horizon_years(ref, reg_human.defaults()) == 40.0
    assert horizon_years(load_scenario("REF", "mouse", registry=reg_mouse), reg_mouse.defaults()) == 1.0
    std = load_scenario("STD", "human", 2, registry=reg_human)
    assert np.array_equal(std.S_target, [2.0, 2.0]) and std.ffa_mode == "off"
    px = load_scenario("PX50", "human", registry=reg_human)
    assert px.events == (Event(t_years=10.0, kind="remove_cells", value=0.5),)      # age 30 = 10 y after age 20
    assert px.S_target[0] == 1.0
    hfd = load_scenario("M-HFD", "mouse", registry=reg_mouse)
    assert (hfd.S_target[0], hfd.ramp_y, hfd.ffa_mode, hfd.FFA[0]) == (3.0, 0.1, "const", 0.5)
    for sid, frac in (("M-PX60", 0.6), ("M-PX90", 0.9)):
        env = load_scenario(sid, "mouse", registry=reg_mouse)
        assert env.events == (Event(t_years=0.0, kind="remove_cells", value=frac),)
    dem = load_scenario("DEM", "human", registry=reg_human)
    assert (dem.ramp_y, dem.horizon_y, dem.ffa_mode, dem.S_target[0]) == (10.0, 40.0, "off", 1.0)
    ob = load_scenario("OB", "human", registry=reg_human)
    assert ob.ffa_mode == "obesity" and ob.horizon_y == 40.0
    imm = load_scenario("IMM", "human", registry=reg_human)
    assert imm.S_target[0] == 1.0 and imm.E[0] == 0.0


def test_scenario_errors(reg_human):
    with pytest.raises(KeyError, match="unknown scenario"):
        load_scenario("NOPE", "human")
    with pytest.raises(ValueError, match="not defined for profile"):
        load_scenario("STD", "mouse")
    with pytest.raises(ValueError, match="hours"):
        load_scenario("VITRO-G5", "human")
    with pytest.raises(ValueError, match="days"):
        load_hours_scenario("REF", "human")
    with pytest.raises(ValueError, match="no ladder"):
        load_ladder("STD", "human")
    with pytest.raises(ValueError, match="no ladder"):
        load_scenario("STD", "human", level=1.0)
    with pytest.raises(ValueError, match="registry is for profile"):
        load_scenario("REF", "mouse", registry=reg_human)
    with pytest.raises(ValueError):
        load_scenario("REF", "human", 0)


def test_default_registry_is_the_profile_registry():
    env = load_scenario("REF", "mouse")
    assert env.ramp_y == 0.1 and env.n == 1


def test_ladders_of_dem_ob_and_imm(reg_human):
    p = reg_human.defaults()
    for sid, margins in (("DEM", ("M7", "M11")), ("OB", ("M11_ob",))):
        lad = load_ladder(sid, "human")
        assert isinstance(lad, Ladder) and lad.knob == "S_target" and lad.margins == margins
        assert np.array_equal(lad.levels, np.arange(-1.0, 4.51, 0.5)) and len(lad) == 12       # SPEC 4.5, 5.3
        assert (lad.lo, lad.hi, lad.step) == (p.scalar("num.ladder_lo"), p.scalar("num.ladder_hi"),
                                              p.scalar("num.ladder_step"))
        assert lad.values[[0, 2, 4, -1]] == pytest.approx([0.5, 1.0, 2.0, 2.0 ** 4.5])
    imm = load_ladder("IMM", "human")
    assert imm.knob == "E" and imm.margins == ("M_imm",)
    assert np.array_equal(imm.levels, [-6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0])               # Appendix B.1 item 10
    assert (imm.lo, imm.hi, imm.step) == (p.scalar("num.imm_lo"), p.scalar("num.imm_hi"), p.scalar("num.imm_step"))
    assert np.array_equal(ladder_levels(-1.0, 4.5, 0.5), load_ladder("DEM", "human").levels)
    with pytest.raises(ValueError):
        ladder_levels(0.0, 1.0, 0.3)
    with pytest.raises(ValueError):
        ladder_levels(1.0, 0.0, 0.5)


def test_ladder_levels_select_members_of_the_family(reg_human):
    # level 1 of DEM is STD, level 0 is REF (SPEC 7.2)
    std = load_scenario("STD", "human", registry=reg_human)
    ref = load_scenario("REF", "human", registry=reg_human)
    p = reg_human.defaults()
    for level, twin in ((1.0, std), (0.0, ref)):
        dem = load_scenario("DEM", "human", level=level, registry=reg_human)
        for t in (0.0, 900.0, 3650.0, 14600.0):
            a, b = env_at(dem, t, p), env_at(twin, t, p)
            assert all(np.array_equal(x, y) for x, y in zip(a, b))
    per_row = load_scenario("DEM", "human", 3, level=[-1.0, 0.5, 4.5], registry=reg_human)
    assert per_row.S_target == pytest.approx([0.5, 2.0 ** 0.5, 2.0 ** 4.5])
    imm = load_scenario("IMM", "human", 2, level=[-6.0, 0.0], registry=reg_human)
    assert imm.E == pytest.approx([2.0 ** -6, 1.0]) and np.array_equal(imm.S_target, [1.0, 1.0])
    # the full ladder for n parameter rows is ordered like ParamSet.repeat(L)
    env = ladder_environment("DEM", "human", 3, registry=reg_human)
    lad = load_ladder("DEM", "human")
    assert env.n == 36 and env.name == "DEM"
    assert np.array_equal(env.S_target, np.tile(lad.values, 3))
    rows = p.replace({"env.S_mult": [1.0, 2.0, 3.0]}).repeat(len(lad))
    S_end = env_at(env, 40 * 365.0, rows).S[:, 0]
    assert S_end.reshape(3, 12) == pytest.approx(np.outer([1.0, 2.0, 3.0], lad.values))
    custom = ladder_environment("IMM", "human", 2, levels=[-3.0, -1.0], registry=reg_human)
    assert custom.E == pytest.approx([0.125, 0.5, 0.125, 0.5])
    with pytest.raises(ValueError):
        at_level(env, "FFA", 1.0)
    with pytest.raises(ValueError):
        at_level(env, "S_target", [1.0, 2.0])


def test_hours_scenarios(profile):
    g5 = load_hours_scenario("VITRO-G5", profile)
    assert (g5.glucose_mM, g5.hours, g5.FFA, g5.stimuli) == (5.5, 96.0, 0.0, ())
    assert load_hours_scenario("VITRO-G11", profile).glucose_mM == 11.0
    assert load_hours_scenario("VITRO-G25", profile).glucose_mM == 25.0
    assert load_hours_scenario("VITRO-FFA", profile).FFA == 1.0
    tg = load_hours_scenario("VITRO-TG", profile)
    assert tg.stimuli == ({"t_hours": 0.0, "kind": "set_param", "name": "fast.serca", "value": 0.02},)
    pulse = load_hours_scenario("VITRO-TG-PULSE", profile)
    assert [(s["t_hours"], s["value"]) for s in pulse.stimuli] == [(0.0, 0.02), (2.0, 1.0)] and pulse.hours == 24.0


def test_environment_from_params(p_human):
    q = p_human.replace({"env.S_target": [1.0, 4.0], "env.ffa_mode": 2.0, "env.E": 0.25, "env.ramp_y": 5.0})
    env = environment_from_params(q, horizon_y=12.0)
    assert np.array_equal(env.S_target, [1.0, 4.0]) and env.ffa_mode == "obesity" and env.ramp_y == 5.0
    assert np.array_equal(env.E, [0.25, 0.25]) and env.age0 == 20.0 and env.horizon_y == 12.0
    assert horizon_years(env, q) == 12.0
    assert environment_from_params(p_human).ffa_mode == "off"
    with pytest.raises(ValueError, match="lipid-mode code"):
        environment_from_params(p_human.replace({"env.ffa_mode": 1.5}))


# ---------------------------------------------------------------------------------------------------------------------
# environment: schedules
# ---------------------------------------------------------------------------------------------------------------------
def test_resistance_is_a_geometric_ramp_from_one(p_human):
    env = Environment(S_target=[1.0, 2.0, 5.66, 0.5], ramp_y=10.0)
    S0 = resistance(env, 0.0, p_human)
    assert S0.shape == (4, 1) and np.array_equal(S0, np.ones((4, 1)))
    half = resistance(env, 5 * 365.0, p_human)[:, 0]
    assert half == pytest.approx(np.sqrt([1.0, 2.0, 5.66, 0.5]))                    # geometric, not linear
    for t in (3650.0, 3650.0 + 5.0, 40 * 365.0):
        assert resistance(env, t, p_human)[:, 0] == pytest.approx([1.0, 2.0, 5.66, 0.5])
    one_year = resistance(env, 365.0, p_human)[:, 0]
    assert one_year == pytest.approx(np.power([1.0, 2.0, 5.66, 0.5], 0.1))
    # the genotype's out-of-cell contribution multiplies from t = 0
    q = p_human.replace({"env.S_mult": [1.0, 1.5, 1.0, 2.0]})
    assert resistance(env, 0.0, q)[:, 0] == pytest.approx([1.0, 1.5, 1.0, 2.0])
    assert resistance(env, 3650.0, q)[:, 0] == pytest.approx([1.0, 3.0, 5.66, 1.0])
    # mouse ramp: 0.1 y
    mouse = Environment(S_target=3.0, ramp_y=0.1)
    assert resistance(mouse, 36.5, p_human)[0, 0] == pytest.approx(3.0)
    assert resistance(mouse, 18.25, p_human)[0, 0] == pytest.approx(np.sqrt(3.0))


def test_env_at_shapes_and_broadcasting(p_human):
    env = Environment(S_target=[1.0, 2.0, 4.0])
    now = env_at(env, 100.0, p_human)
    assert isinstance(now, EnvNow)
    assert all(x.shape == (3, 1) and x.dtype == np.float64 for x in now)
    one = env_at(Environment(S_target=2.0), 100.0, p_human.tile(1).replace({"env.E_add": [0.0, 0.1, 0.2, 0.3]}))
    assert all(x.shape == (4, 1) for x in one)
    assert one.E[:, 0] == pytest.approx([0.0, 0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="rows"):
        env_at(env, 0.0, p_human.replace({"env.S_mult": [1.0, 2.0]}))


def test_lipid_modes(p_human):
    S_target = np.array([1.0, 2.0, 4.0, 0.5])
    t_end = 3650.0
    off = env_at(Environment(S_target=S_target, ffa_mode="off", FFA=0.7), t_end, p_human)
    assert np.all(off.FFA == 0.0)
    const = env_at(Environment(S_target=S_target, ffa_mode="const", FFA=[0.0, 0.3, 0.6, 1.0]), 0.0, p_human)
    assert const.FFA[:, 0] == pytest.approx([0.0, 0.3, 0.6, 1.0])
    ob = Environment(S_target=S_target, ffa_mode="obesity")
    assert np.all(env_at(ob, 0.0, p_human).FFA == 0.0)                              # S = 1 at t = 0
    end = env_at(ob, t_end, p_human)
    assert end.FFA[:, 0] == pytest.approx([0.0, 0.25, 0.5, 0.0])                    # (S - 1)/(S + 2), clipped at 0
    mid = env_at(ob, t_end / 2, p_human)
    S_mid = np.sqrt(S_target)
    assert mid.FFA[:, 0] == pytest.approx(np.clip((S_mid - 1) / (S_mid + 2), 0.0, 1.0))
    # obesity mode follows the current S including the genotype's multiplier
    q = p_human.replace({"env.S_mult": 2.0})
    assert env_at(ob, 0.0, q).FFA[:, 0] == pytest.approx(np.full(4, 0.25))
    # the genotype's additive lipid load, clipped to [0, 1]
    add = p_human.replace({"env.FFA_add": [0.0, 0.2, 0.5, 0.2]})
    got = env_at(Environment(S_target=S_target, ffa_mode="const", FFA=[0.0, 0.3, 0.6, 1.0]), 0.0, add)
    assert got.FFA[:, 0] == pytest.approx([0.0, 0.5, 1.0, 1.0])
    assert env_at(Environment(S_target=S_target), 0.0, add).FFA[:, 0] == pytest.approx([0.0, 0.2, 0.5, 0.2])


def test_immune_pressure_constant_schedule_and_handle(p_human):
    const = Environment(S_target=1.0, E=[0.0, 0.25, 1.0])
    for t in (0.0, 5000.0):
        assert env_at(const, t, p_human).E[:, 0] == pytest.approx([0.0, 0.25, 1.0])
    sched = Environment(S_target=[1.0, 1.0], E=[0.0, 0.1], E_schedule=[(5.0, 0.2), (10.0, 0.4), (20.0, 0.0)])
    expect = {0.0: [0.0, 0.1], 4.99: [0.0, 0.1], 5.0: [0.2, 0.2], 9.99: [0.2, 0.2], 10.0: [0.4, 0.4],
              19.0: [0.4, 0.4], 20.0: [0.0, 0.0], 39.0: [0.0, 0.0]}
    for t_years, value in expect.items():
        assert env_at(sched, t_years * 365.0, p_human).E[:, 0] == pytest.approx(value), t_years
    q = p_human.replace({"env.E_add": [0.0, 0.3]})
    assert env_at(sched, 12 * 365.0, q).E[:, 0] == pytest.approx([0.4, 0.7])          # E_add adds to the schedule
    assert env_at(const, 0.0, p_human.replace({"env.E_add": 0.5})).E[:, 0] == pytest.approx([0.5, 0.75, 1.5])


def test_env_at_rows_do_not_depend_on_the_batch(p_human, rng):
    S_target = np.exp2(rng.uniform(-1, 4.5, 50))
    E = rng.uniform(0, 1, 50)
    env = Environment(S_target=S_target, ffa_mode="obesity", E=E, E_schedule=[(3.0, 0.3)])
    q = p_human.replace({"env.S_mult": rng.uniform(0.5, 2, 50), "env.FFA_add": rng.uniform(0, 0.3, 50),
                         "env.E_add": rng.uniform(0, 0.2, 50)})
    for t in (0.0, 700.0, 1100.0, 9000.0):
        full = env_at(env, t, q)
        for row in (0, 13, 49):
            alone = env_at(env.take([row]), t, q.take([row]))
            assert all(np.array_equal(a[0], f[row]) for a, f in zip(alone, full))


# ---------------------------------------------------------------------------------------------------------------------
# environment: events
# ---------------------------------------------------------------------------------------------------------------------
def test_event_times_are_snapped_to_the_grid():
    assert event_step(0.0, 5.0) == 0
    assert event_step(10.0, 5.0) == 730                                             # PX50: age 30 on the 5-day grid
    assert event_step(10.0, 2.5) == 1460
    assert event_step(1.0, 0.5) == 730                                              # mouse grid
    assert event_step(6.0 / 365.0, 5.0) == 1 and event_step(7.4 / 365.0, 5.0) == 1 and event_step(7.6 / 365.0, 5.0) == 2
    assert event_step(2.5 / 365.0, 5.0) == 1                                        # a tie is not lost
    with pytest.raises(ValueError):
        event_step(1.0, 0.0)


def test_event_schedule_groups_events_by_step(reg_human):
    px = load_scenario("PX50", "human", registry=reg_human)
    assert event_schedule(px, 5.0) == {730: px.events}
    assert event_schedule(load_scenario("REF", "human", registry=reg_human), 5.0) == {}
    events = (Event(t_years=2.0, kind="scale_param", name="fast.gbar_KATP", value=0.02),
              Event(t_years=0.0, kind="remove_cells", value=0.5),
              Event(t_years=2.001, kind="set_param", name="fast.serca", value=0.5),
              Event(t_years=0.0, kind="set_param", name="slow.chop", value=0.0))
    sched = event_schedule(events, 5.0)
    assert list(sched) == [0, 146]
    assert sched[0] == (events[1], events[3]) and sched[146] == (events[0], events[2])


def test_apply_events(p_human):
    w = np.array([1 / 6, 2 / 3, 1 / 6])
    st = SlowState.reference(2, w, B0=[1.0, 0.8])
    st.D_cum += 0.01
    before = st.copy()
    p2 = apply_events([Event(t_years=10.0, kind="remove_cells", value=0.5)], p_human, st)
    assert p2 is p_human
    assert st.B == pytest.approx(0.5 * before.B) and st.B.sum(axis=1) == pytest.approx([0.5, 0.4])
    for name in ("D_cum", "births", "Id", "C", "gamma"):                            # removal is not death
        assert np.array_equal(getattr(st, name), getattr(before, name))
    clamps = [Event(t_years=0.0, kind="scale_param", name="fast.gbar_KATP", value=0.02),
              Event(t_years=0.0, kind="set_param", name="fast.serca", value=0.02),
              Event(t_years=0.0, kind="scale_param", name="fast.gbar_KATP", value=0.5)]
    q = p_human.replace({"fast.gbar_KATP": [1.0, 0.5]})
    p3 = apply_events(clamps, q)
    assert p3["fast.gbar_KATP"][:, 0] == pytest.approx([0.01, 0.005]) and p3.scalar("fast.serca") == 0.02
    assert q["fast.gbar_KATP"][:, 0] == pytest.approx([1.0, 0.5])                   # the input set is unchanged
    assert apply_events([], p_human) is p_human
    with pytest.raises(ValueError, match="slow state"):
        apply_events([Event(t_years=0.0, kind="remove_cells", value=0.5)], p_human)
    with pytest.raises(KeyError):
        apply_events([Event(t_years=0.0, kind="set_param", name="fast.nope", value=1.0)], p_human)


def test_drug_clamps_as_events():
    """Clamp sizes of SPEC 4.5 after Appendix B.1 item 9."""
    assert drug_event("sulfonylurea") == Event(t_years=0.0, kind="scale_param", name="fast.gbar_KATP", value=0.02)
    assert drug_event("diazoxide", 2.0) == Event(t_years=2.0, kind="scale_param", name="fast.f_ATP", value=10.0)
    assert drug_event("nifedipine") == Event(t_years=0.0, kind="scale_param", name="fast.g_Ca", value=0.1)
    assert drug_event("thapsigargin") == Event(t_years=0.0, kind="set_param", name="fast.serca", value=0.02)
    for name in ("glp1", "kcl"):
        with pytest.raises(ValueError, match="not a parameter clamp"):
            drug_event(name)
    with pytest.raises(KeyError):
        drug_event("aspirin")


# ---------------------------------------------------------------------------------------------------------------------
# read-outs: indices
# ---------------------------------------------------------------------------------------------------------------------
def test_hba1c_estimate(p_human):
    G = np.array([[5.0, 7.0, 14.51], [5.38, 9.0, 22.2]])
    Gbar = mean_glucose(G, p_human)
    assert Gbar == pytest.approx(0.6 * G[0] + 0.4 * G[1])
    A = a1c_inf(Gbar, p_human)
    assert A[0] == pytest.approx(4.86, abs=0.005)                                   # SPEC 4.4: reference 4.86%
    assert A == pytest.approx((Gbar + 2.5944) / 1.5944)
    assert a1c_inf(7.77, p_human) == pytest.approx(6.5, abs=0.005)                   # eAG of 6.5% is 7.77 mM
    # (O3): exact relaxation with tau_A1c = 40 d; NaN = not initialised -> A1c_inf
    start = np.array([np.nan, 5.0, 5.0])
    first = a1c_step(start, G, p_human, 5.0)
    assert first[0] == A[0]
    assert first[1:] == pytest.approx(A[1:] + (5.0 - A[1:]) * np.exp(-5.0 / 40.0))
    state = np.full(3, 5.0)
    for _ in range(400):
        state = a1c_step(state, G, p_human, 5.0)
    assert state == pytest.approx(A, abs=1e-12)                                     # fixed point is A1c_inf
    # step-size independent for constant glucose (exact exponential)
    two = a1c_step(a1c_step(np.full(3, 5.0), G, p_human, 2.5), G, p_human, 2.5)
    assert two == pytest.approx(a1c_step(np.full(3, 5.0), G, p_human, 5.0), rel=1e-13)


def test_homa_and_disposition_index(p_human):
    index = homa(np.array([5.0, 3.5, 3.0, 7.0]), np.array([6.793, 6.0, 11.0, 4.0]), p_human)
    assert index.ir[0] == pytest.approx(1.51, abs=0.005) and index.b[0] == pytest.approx(91.0, abs=0.5)   # SPEC 4.4
    assert index.ir == pytest.approx(np.array([5.0, 3.5, 3.0, 7.0]) * np.array([6.793, 6.0, 11.0, 4.0]) / 22.5)
    assert np.isnan(index.b[1]) and np.isnan(index.b[2])                            # undefined at or below 3.5 mM
    assert index.b[3] == pytest.approx(20.0 * 4.0 / 3.5)
    DI = disposition_index(np.array([6.79, 13.07, 25.12]), np.array([[1.0], [2.0], [4.0]]), p_human)
    assert DI == pytest.approx([6.79 * 1.2, 13.07 * 0.6, 25.12 * 0.3])
    # the compensating wild type of Appendix B.4 keeps the disposition index within a few percent at S = 2
    assert DI[1] / DI[0] == pytest.approx(1.0, abs=0.05)


def test_class_aggregates(p_human):
    B = np.array([[0.2, 0.6, 0.2], [0.0, 0.0, 0.0], [1e-12, 0.5, 2e-10]])
    Id = np.array([[1.0, 0.5, 0.0], [0.4, 0.5, 0.6], [1.0, 1.0, 1.0]])
    assert cell_number(B) == pytest.approx([1.0, 0.0, 0.5 + 1e-12 + 2e-10])
    assert np.array_equal(cell_number(B, p_human), [1.0, 0.0, 0.5])                 # classes below 1e-9 are extinct
    assert functional_mass(B, Id) == pytest.approx([0.5, 0.0, 0.5])
    mean = class_mean(Id, B)
    assert mean[0] == pytest.approx(0.5) and mean[1] == pytest.approx(0.5) and mean[2] == pytest.approx(1.0)
    assert np.all(np.isfinite(mean))
    # Sec11 is 1 at the reference individual for any class split
    w = np.array([[1 / 6, 2 / 3, 1 / 6]])
    assert secretory_capacity(w, np.ones((1, 3)), np.full((1, 3), 0.83), np.array([[0.83]])) == pytest.approx([1.0])
    assert secretory_capacity(B, Id, np.full((3, 3), 0.5), np.full((3, 1), 1.0)) == pytest.approx([0.25, 0.0, 0.25])


def test_o09_reporting_interface_has_every_readout_of_spec_4_4(p_human):
    w = np.array([1 / 6, 2 / 3, 1 / 6])
    st = SlowState.reference(2, w, B0=[1.0, 0.5])
    st.Id[1] = [1.0, 0.8, 0.2]
    st.D_cum[:] = 0.01
    G = np.array([[5.0, 6.5], [5.38, 8.0]])
    I = np.array([[6.79, 5.0], [15.1, 9.0]])
    h = np.full((2, 3), 1.3e-4) * np.array([1.0, 2.0, 4.0])
    out = rd.readouts(G, I, st, p_human, np.array([[1.0], [2.0]]), h)
    assert tuple(out) == READOUT_NAMES
    for name in ("G_fast", "G_fed", "A1c", "I_fast", "HOMA_IR", "HOMA_B", "DI", "B", "Id", "C", "h", "D_cum"):
        assert out[name].shape == (2,), name                                        # the read-outs named in SPEC 4.4
    for name in ("B_k", "Id_k", "C_k", "h_k", "D_cum_k"):
        assert out[name].shape == (2, 3), name
    assert out["G_fast"] == pytest.approx([5.0, 6.5]) and out["G_fed"] == pytest.approx([5.38, 8.0])
    assert out["A1c"][0] == pytest.approx(4.86, abs=0.005)                          # state not initialised: steady value
    assert out["HOMA_IR"][0] == pytest.approx(1.51, abs=0.005) and out["HOMA_B"][0] == pytest.approx(91, abs=0.5)
    assert out["DI"] == pytest.approx([6.79 * 1.2, 5.0 * 0.6])
    assert out["B"] == pytest.approx([1.0, 0.5]) and out["D_cum"] == pytest.approx([0.03, 0.03])
    assert out["Id"] == pytest.approx([1.0, (1 + 4 * 0.8 + 0.2) / 6]) and out["F"] == pytest.approx([1.0, 0.5 * 0.733333333])
    assert out["h"] == pytest.approx(np.full(2, 1.3e-4 * (1 + 8 + 4) / 6))
    st.A1c[:] = [5.5, 7.0]
    assert np.array_equal(rd.readouts(G, I, st, p_human, 1.0)["A1c"], [5.5, 7.0])
    assert np.all(np.isnan(rd.readouts(G, I, st, p_human, 1.0)["h"]))               # hazard not given


# ---------------------------------------------------------------------------------------------------------------------
# read-outs: events (SPEC 5.2)
# ---------------------------------------------------------------------------------------------------------------------
def test_dx_conditions(p_human, p_mouse):
    G = np.array([6.99, 7.0, 6.0, 6.0, 12.0])
    A1c = np.array([5.0, 5.0, 6.5, 6.49, np.nan])
    assert np.array_equal(dx7_condition(G, A1c, p_human), [False, True, True, False, True])
    # mouse: 9.0 mM, HbA1c criterion off
    assert np.array_equal(dx7_condition(np.array([8.9, 9.0, 6.0]), np.array([5.0, 5.0, 12.0]), p_mouse),
                          [False, True, False])
    G = np.array([11.0, 11.1, 11.1, 14.5])
    Sec11 = np.array([0.1, 0.39, 0.40, 0.0])
    assert np.array_equal(dx11_condition(G, Sec11, p_human), [False, True, False, True])
    assert np.array_equal(dx11_condition(np.array([13.8, 13.9]), np.array([0.1, 0.1]), p_mouse), [False, True])


def test_dx11_renal_rule(p_human):
    """A genotype that moves org.G_ren by more than 5% is judged at the 7.0 mM criterion (SPEC 5.2, B.5)."""
    q = p_human.replace({"org.G_ren": [10.0, 10.4, 10.6, 9.4, 7.0, 12.0]})           # 7.0 = HNF1A_lof (x0.7)
    assert np.array_equal(dx11_glucose_threshold(q), [11.1, 11.1, 7.0, 7.0, 7.0, 7.0])
    assert np.array_equal(dx11_condition(np.full(6, 8.0), np.full(6, 0.2), q), [False, False, True, True, True, True])
    assert not dx11_condition(np.full(6, 8.0), np.full(6, 0.5), q).any()            # capacity still decides
    # measured against the member's own renal threshold if one is given
    assert np.array_equal(dx11_glucose_threshold(q, G_ren_ref=10.6), [7.0, 11.1, 11.1, 7.0, 7.0, 7.0])
    assert dx11_glucose_threshold(p_human).shape == (1,)


def test_sustained_events_are_timed_at_the_start_of_the_run(p_human, p_mouse):
    dt = 5.0
    steps = 60
    # row 0: condition from the first step; row 1: from step 20 on; row 2: a run broken one step short, then a
    # full run from step 30; row 3: never
    cond = np.zeros((steps, 4), dtype=bool)
    cond[:, 0] = True
    cond[20:, 1] = True
    cond[5:22, 2] = True
    cond[30:, 2] = True
    run = np.zeros(4)
    t_event = np.full(4, np.nan)
    first_seen = np.full(4, -1)
    for i in range(steps):
        run, t_event = advance_sustained(run, t_event, cond[i], (i + 1) * dt, dt, p_human)
        first_seen = np.where((first_seen < 0) & ~np.isnan(t_event), i, first_seen)
    assert t_event[:3] == pytest.approx(np.array([0.0, 100.0, 150.0]) / 365.0) and np.isnan(t_event[3])
    assert np.array_equal(first_seen, [17, 37, 47, -1])                 # recorded once 90 days (18 steps) are complete
    assert run[3] == 0.0 and run[0] == steps * dt
    # an event time is never overwritten by a later run
    run2, t2 = advance_sustained(np.array([85.0]), np.array([1.5]), np.array([True]), 5000.0, dt, p_human)
    assert t2[0] == 1.5 and run2[0] == 90.0
    # mouse: 14 days on the 0.5-day grid
    run = np.zeros(1)
    t_event = np.full(1, np.nan)
    for i in range(40):
        run, t_event = advance_sustained(run, t_event, np.array([i >= 4]), (i + 1) * 0.5, 0.5, p_mouse)
        if i < 4 + 27:
            assert np.isnan(t_event[0])
    assert t_event[0] == pytest.approx(2.0 / 365.0)


def test_ifg_and_hypo_flags(p_human, p_mouse):
    G = np.array([5.59, 5.6, 6.9, 6.999, 7.0, 3.49, 3.5])
    assert np.array_equal(ifg_flag(G, p_human), [False, True, True, True, False, False, False])
    assert np.array_equal(hypo_flag(G, p_human), [False, False, False, False, False, True, False])
    assert np.array_equal(hypo_flag(np.array([4.1, 4.3]), p_mouse), [True, False])
    assert np.array_equal(ifg_flag(np.array([6.0, 6.8, 9.0]), p_mouse), [False, True, False])


# ---------------------------------------------------------------------------------------------------------------------
# read-outs: loss decomposition (SPEC 5.1)
# ---------------------------------------------------------------------------------------------------------------------
def test_loss_decomposition_is_exact(p_human, rng):
    n, K = 200, 3
    B_k = rng.uniform(0.01, 1.0, (n, K))
    Id_k = rng.uniform(0.3, 1.0, (n, K))
    isr_k = rng.uniform(0.05, 1.5, (n, K))
    Bw_k = rng.uniform(0.2, 1.0, (n, K))
    Idw_k = rng.uniform(0.9, 1.0, (n, K))
    isrw_k = rng.uniform(0.5, 1.5, (n, K))
    ref = np.full((n, 1), 0.83)
    B, F, Sec = cell_number(B_k), functional_mass(B_k, Id_k), secretory_capacity(B_k, Id_k, isr_k, ref)
    Bw, Fw, Secw = cell_number(Bw_k), functional_mass(Bw_k, Idw_k), secretory_capacity(Bw_k, Idw_k, isrw_k, ref)
    d = loss_decomposition(B, F, Sec, Bw, Fw, Secw, p_human)
    # SPEC 5.1 definitions from the class arrays
    assert d.L_death == pytest.approx(1.0 - B_k.sum(1) / Bw_k.sum(1), rel=1e-12)
    assert d.L_dediff == pytest.approx((B_k * (1.0 - Id_k)).sum(1) / B_k.sum(1), rel=1e-12)
    per_cell = (B_k * Id_k * isr_k).sum(1) / (B_k * Id_k).sum(1)        # number-weighted over differentiated cells
    per_cell_wt = (Bw_k * Idw_k * isrw_k).sum(1) / (Bw_k * Idw_k).sum(1)
    assert d.L_func == pytest.approx(1.0 - per_cell / per_cell_wt, rel=1e-12)
    # exact decomposition of ln(Sec11 / Sec11_wt)
    assert d.ln_Sec11 == pytest.approx(np.log(Sec / Secw), abs=1e-12)
    assert d.ln_number + d.ln_identity + d.ln_function == pytest.approx(np.log(Sec / Secw), abs=1e-12)
    assert d.ln_number == pytest.approx(np.log1p(-d.L_death), abs=1e-12)
    assert d.ln_function == pytest.approx(np.log1p(-d.L_func), abs=1e-12)
    # the dominant term is the most negative one
    terms = np.stack([d.ln_number, d.ln_identity, d.ln_function])
    expect = np.where(terms.min(0) < 0, np.array(LOSS_COMPONENTS)[terms.argmin(0)], "none")
    assert np.array_equal(d.dominant, expect) and not d.extinct.any()


def test_loss_decomposition_named_cases(p_human):
    one = np.ones(6)
    #            wt   death  dediff  function  extinct  developmental (fewer cells, healthy)
    B = np.array([1.0, 0.3, 1.0, 1.0, 0.0, 0.2])
    F = np.array([1.0, 0.3, 0.5, 1.0, 0.0, 0.2])
    Sec = np.array([1.0, 0.3, 0.5, 0.25, 0.0, 0.2])
    d = loss_decomposition(B, F, Sec, one, one, one, p_human)
    assert list(d.dominant) == ["none", "death", "dedifferentiation", "secretory_failure", "death", "death"]
    assert d.L_death[:4] == pytest.approx([0.0, 0.7, 0.0, 0.0]) and d.L_death[4] == 1.0
    assert d.L_dediff[:4] == pytest.approx([0.0, 0.0, 0.5, 0.0])
    assert d.L_func[:4] == pytest.approx([0.0, 0.0, 0.0, 0.75])
    assert np.array_equal(d.extinct, [False, False, False, False, True, False])
    assert d.ln_number[4] == -np.inf and np.isnan(d.L_dediff[4]) and np.isnan(d.L_func[4])
    # a population far below the extinction threshold but not exactly zero still decomposes exactly
    tiny = loss_decomposition(np.array([5e-117]), np.array([2.4e-117]), np.array([1.2e-117]), one[:1], one[:1],
                              one[:1], p_human)
    assert tiny.extinct[0] and tiny.dominant[0] == "death"
    assert tiny.L_dediff[0] == pytest.approx(0.52) and tiny.L_func[0] == pytest.approx(0.5)
    assert tiny.ln_Sec11[0] == pytest.approx(np.log(1.2e-117))
    # more cells than the wild type (compensation): negative death component
    more = loss_decomposition(np.array([1.3]), np.array([1.3]), np.array([1.1]), one[:1], one[:1], one[:1], p_human)
    assert more.L_death[0] == pytest.approx(-0.3) and more.dominant[0] == "secretory_failure"


# ---------------------------------------------------------------------------------------------------------------------
# read-outs: outcome class (SPEC 5.4)
# ---------------------------------------------------------------------------------------------------------------------
def _classify(p, **over):
    """One genotype with wild-type-like defaults; override what the case needs."""
    args = dict(M7=2.23, M11=2.23, M11_wt=2.23, t_dx7_std=np.nan, t_dx11_std=np.nan, L_death_early=0.0,
                L_dediff_early=0.0, L_death_cross=np.nan, L_death_end=0.0, hypo=False, G_end_std=5.17,
                t_dx7_ref=np.nan, G_end_ref=5.0, M_imm=-4.0, M_imm_wt=-4.0)
    args.update(over)
    out = outcome_class(p, **{k: (np.atleast_1d(v) if v is not None else None) for k, v in args.items()})
    assert out.shape == (1,)
    return str(out[0])


def test_outcome_classes_follow_spec_5_4(p_human):
    c = lambda **over: _classify(p_human, **over)
    assert OUTCOME_CLASSES == ("normal", "set_point", "reduced_margin", "secretory_failure", "cell_loss",
                               "immune_only", "hyperinsulinism")
    # normal: no event at STD, M11 >= M11_wt - 0.25 (wild type; KCNJ11_lof het 2.20; EIF2AK3 het 2.36)
    assert c() == "normal" and c(M7=2.20, M11=2.20) == "normal" and c(M7=2.33, M11=2.36) == "normal"
    assert c(M11=1.98, M7=1.98) == "normal"                                         # exactly at the edge: not below
    # reduced_margin: no event at STD, M11 < M11_wt - 0.25 (DNAJC3 hom 1.83; ATP2A2 het at 2.05 is still normal)
    assert c(M7=1.83, M11=1.83) == "reduced_margin" and c(M7=2.05, M11=2.05) == "normal"
    assert c(M7=1.39, M11=1.42, G_end_std=6.17, L_death_end=0.24) == "reduced_margin"     # aox x0.7
    # set_point: GCK het (M7 0.70, M11 3.30, dx7 at STD at 7.07 y, no loss)
    assert c(M7=0.70, M11=3.30, t_dx7_std=7.07, G_end_std=7.08, G_end_ref=6.82) == "set_point"
    # ... also through ifg alone, at REF or at STD
    assert c(M7=0.70, M11=3.30, G_end_std=5.4, G_end_ref=6.4) == "set_point"
    assert c(M7=0.70, M11=3.30, G_end_std=6.4, G_end_ref=5.4) == "set_point"
    assert c(M7=0.70, M11=3.30, t_dx7_ref=3.0) == "set_point"
    # ... a censored M7 (-1 means <= -1) still satisfies M7 < M11 - 1
    assert c(M7=-1.0, M11=2.39, t_dx7_std=0.0, G_end_std=9.9) == "set_point"
    # ... but not with 5% death or dedifferentiation at 30 y, and not when the margins move together
    assert c(M7=0.70, M11=3.30, t_dx7_std=7.07, L_death_early=0.06) == "secretory_failure"
    assert c(M7=0.70, M11=3.30, t_dx7_std=7.07, L_dediff_early=0.06, L_death_end=0.3) == "cell_loss"
    assert c(M7=1.55, M11=2.02, G_end_std=6.66, G_end_ref=6.38) == "normal"         # HNF1A het: gap 0.47 < 1
    assert c(M7=0.70, M11=3.30, G_end_std=5.4, G_end_ref=5.4) == "normal"           # no hyperglycaemia anywhere
    # secretory_failure: dx11 at STD with L_death < 0.2 at the crossing (GCK hom: diabetic without cell loss)
    assert c(M7=-1.0, M11=-1.0, t_dx7_std=0.0, t_dx11_std=0.0, L_death_cross=-0.03, L_death_end=0.2) == "secretory_failure"
    # cell_loss: dx11 with L_death >= 0.2 at the crossing, or >= 0.5 at the horizon
    assert c(M7=0.1, M11=0.1, t_dx7_std=4.4, t_dx11_std=7.4, L_death_cross=0.2, L_death_end=0.4) == "cell_loss"
    assert c(M7=-1.0, M11=-1.0, t_dx7_std=0.0, t_dx11_std=1.6, L_death_cross=0.05, L_death_end=1.0) == "cell_loss"
    assert c(M7=1.0, M11=1.5, L_death_end=0.5) == "cell_loss"                       # no dx11, half the cells gone
    assert c(M7=1.02, M11=1.11, G_end_std=6.86, L_death_end=0.63) == "cell_loss"    # rep x0.5: 0.49 vs 1.31 cells
    assert c(M7=1.0, M11=1.5, L_death_end=0.49) == "reduced_margin"
    # hyperinsulinism: the hypo flag is never read as protection, even with a normal or better margin
    assert c(hypo=True) == "hyperinsulinism" and c(hypo=True, M7=3.0, M11=3.0) == "hyperinsulinism"
    assert c(hypo=True, M7=1.52, M11=1.52, L_death_end=-0.4) == "hyperinsulinism"   # GCK gof
    assert c(hypo=True, t_dx7_std=5.0, t_dx11_std=6.0, L_death_cross=0.3) == "cell_loss"    # failure outranks it
    # immune_only: nothing at STD, DEM margin intact, immune margin below the wild type's
    assert c(M_imm=-5.0) == "immune_only" and c(M_imm=-4.2) == "normal" and c(M_imm=-3.0) == "normal"
    assert c(M_imm=-5.0, M7=1.5, M11=1.5) == "reduced_margin"
    assert c(M_imm=np.nan) == "normal" and c(M_imm=None, M_imm_wt=None) == "normal"
    # dx7 without dx11 that is not a set-point (not covered by the table of 5.4): by the death component
    assert c(M7=0.9, M11=1.2, t_dx7_std=20.0, L_death_end=0.1) == "secretory_failure"
    assert c(M7=0.9, M11=1.2, t_dx7_std=20.0, L_death_end=0.3) == "cell_loss"


def test_outcome_class_is_vectorised_and_optional_inputs_default_to_absent(p_human):
    n = 5
    out = outcome_class(
        p_human, M7=np.array([2.23, 0.70, 1.0, -1.0, 2.0]), M11=np.array([2.23, 3.30, 1.1, -1.0, 2.0]), M11_wt=2.23,
        t_dx7_std=np.array([np.nan, 7.07, np.nan, 0.0, np.nan]), t_dx11_std=np.array([np.nan, np.nan, np.nan, 0.5, np.nan]),
        L_death_early=np.zeros(n), L_dediff_early=np.zeros(n), L_death_cross=np.array([np.nan, np.nan, np.nan, 0.6, np.nan]),
        L_death_end=np.array([0.0, 0.0, 0.3, 1.0, 0.0]), hypo=np.array([False, False, False, False, True]))
    assert list(out) == ["normal", "set_point", "reduced_margin", "cell_loss", "hyperinsulinism"]
    assert set(out) <= set(OUTCOME_CLASSES)


# ---------------------------------------------------------------------------------------------------------------------
# architecture
# ---------------------------------------------------------------------------------------------------------------------
def test_organism_modules_never_import_the_fast_or_slow_layers():
    """SPEC 8.1 import rules: organism imports only params, types, units, numpy / scipy and the standard library."""
    allowed_internal = {"params", "types", "units"}
    for module in (glu, envmod, rd):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level == 0:
                    assert node.module.split(".")[0] in {"__future__", "dataclasses", "typing", "numpy", "math",
                                                         "scipy"}, (module.__name__, node.module)
                else:
                    assert node.level == 2 and node.module in allowed_internal, (module.__name__, node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] in {"numpy", "math", "scipy"}, (module.__name__, alias.name)


def test_public_api_of_spec_8_4_is_exported():
    import betacell

    assert betacell.solve_glucose is solve_glucose
    assert betacell.load_scenario is load_scenario and betacell.env_at is env_at
    for name in ("homa", "a1c_inf", "loss_decomposition", "outcome_class"):       # SPEC 8.1 layout of readouts.py
        assert callable(getattr(rd, name))
