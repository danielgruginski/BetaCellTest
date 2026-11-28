"""Slow cell layer (SPEC 4.3): equations S1-S17, the aggregate ``cell_algebra``, the IAPP module, hours mode
(4.3.6) and the numerical tests N05 and N11.

The slow layer never imports the fast layer, so most tests drive it with a STUB fast map (``stub_fast``: a toy with
the signature of ``tier_r``). Two groups go further:

* ``GOLDEN``: ``cell_algebra`` against values produced by the validated prototype (RUN-V ``model.py: cell_alg``)
  for a fixed stub ``FastOut``, both profiles.
* the last section uses the real ``tier_r`` (skipped if ``betacell.fast.reduced`` is absent) to check the
  slow-layer reference constants of SPEC 4.6 and the hours-mode numbers of SPEC 4.3.6 / Appendix B.3.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

from betacell.params import ParamSet, param_names_in_source
from betacell.slow import er, fate, redox_mito
from betacell.slow.cell import cell_algebra, daily_mean, slow_reference_constants
from betacell.slow.hours import (DAY_STATES, DERIVED_NAMES, NUMBER_STATES, SIGNALS, STATE_NAMES, HoursState,
                                 HoursTrajectory, Stimulus, equilibrate_hours, quasi_steady_signals, simulate_hours)
from betacell.types import INC, CellAlg, EnvNow, Event, FastMods, FastOut, Reference, SlowState

SLOW_DIR = Path(er.__file__).parent
SLOW_MODULES = ("er.py", "redox_mito.py", "fate.py", "cell.py", "hours.py")
G_STUB = (5.0, 5.4)     # operating points (fasting, fed) of the stub reference individual, mM
TG = ({"t_hours": 0.0, "kind": "set_param", "name": "fast.serca", "value": 0.02},)     # thapsigargin (SPEC 4.5)


# ---------------------------------------------------------------------------------------------------------------------
# helpers: a stub fast map, reference constants and states built from it
# ---------------------------------------------------------------------------------------------------------------------
def stub_fast(G, p, mods: FastMods, inc, ref) -> FastOut:
    """Toy fast map with the signature of ``tier_r``: smooth, monotone in glucose, and coupled to the slow state
    the way Tier R is (``gamma`` shifts the signal, ``m_ox`` scales oxidative flux, ``s_ER`` / ``fast.serca`` /
    ``fast.leak`` set ER Ca, the store ``C`` limits granule flux). Not a model of anything."""
    G = np.asarray(G, dtype=np.float64)
    J = p["fast.v_GK"] * er.hill(G, 8.0, 1.7) * np.ones_like(mods.gamma)
    J_raw = J * mods.m_ox
    J_m = np.maximum(J_raw + mods.gamma, 0.0)
    PF = er.hill(J_m, 0.40, 6.0)
    c = 0.06 + 0.19 * PF
    c_er = c + 500.0 * p["fast.serca"] * mods.s_ER * (0.25 + 0.6 * PF) / p["fast.leak"]
    GF = (0.02 + PF * (1.0 + 0.8 * np.asarray(inc, dtype=np.float64))) * 1.3 * mods.C / (0.3 + mods.C)
    Tr = 0.04 + 0.96 * er.hill(J_m, 0.346, 3.0)
    one = np.ones_like(J)
    return FastOut(J=J, J_raw=J_raw, J_m=J_m, o=0.5 * one, PF=PF, c=c, c_er=c_er, GF=GF, ISR=GF * p["fast.q_ins"],
                   Tr=Tr, amp=one, eta=one)


def ref_mods(n: int, K: int = 1) -> FastMods:
    one = np.ones((n, K))
    return FastMods(gamma=np.zeros((n, K)), m_ox=one, s_ER=one, C=one)


def mods_of(st: SlowState, p: ParamSet) -> FastMods:
    return FastMods(gamma=st.gamma, m_ox=st.Mh * p["fast.mt"], s_ER=st.s_ER, C=st.C)


def stub_reference(p: ParamSet, K: int = 3) -> Reference:
    """Reference of the wild-type rows of ``p`` for the stub fast map (slow-layer constants only)."""
    points = stub_fast(np.array(G_STUB).reshape(2, 1, 1), p, ref_mods(p.n), INC, None)
    return Reference.build(p.n, K, **slow_reference_constants(points, p, p["org.w_fed"], K))


def stub_points(st: SlowState, p: ParamSet, ref: Reference, G=G_STUB) -> FastOut:
    """Stub fast output at the two operating points for the slow state ``st``: fields ``(2, N, K)``."""
    return stub_fast(np.array(G, dtype=np.float64).reshape(2, 1, 1), p, mods_of(st, p), INC, ref)


def env_now(n: int, FFA=0.0, E=0.0) -> EnvNow:
    col = lambda v: np.array(np.broadcast_to(np.asarray(v, dtype=np.float64).reshape(-1, 1), (n, 1)))
    return EnvNow(S=np.ones((n, 1)), FFA=col(FFA), E=col(E))


def algebra(p: ParamSet, ref: Reference, st: SlowState | None = None, *, FFA=0.0, E=0.0, G=G_STUB) -> CellAlg:
    """``cell_algebra`` on the stub fast map at the two operating points ``G``."""
    st = SlowState.reference(p.n, ref.w) if st is None else st
    return cell_algebra(stub_points(st, p, ref, G), st, p, ref, env_now(p.n, FFA, E), p["org.w_fed"])


def stressed_state(n: int, w, rng: np.random.Generator) -> SlowState:
    """A random slow state away from reference (all classes different)."""
    st = SlowState.reference(n, w, age0=rng.uniform(20.0, 60.0, n))
    k = st.k
    st.gamma = rng.uniform(-0.1, 0.1, (n, k))
    st.C = rng.uniform(0.2, 1.5, (n, k))
    st.Bp = rng.uniform(0.8, 2.5, (n, k))
    st.s_ER = rng.uniform(0.6, 1.0, (n, k))
    st.X = rng.uniform(0.7, 2.2, (n, k))
    st.Mh = rng.uniform(0.6, 1.0, (n, k))
    st.Id = rng.uniform(0.5, 1.0, (n, k))
    return st


MUTANT = {"slow.m_frac": 0.1, "slow.perk": 0.6, "slow.wfs1": 0.5, "slow.chop": 0.8, "slow.S_ext": 0.2,
          "slow.bim": 0.7, "slow.mcl1": 0.8, "slow.txnip": 1.2, "slow.aox": 0.8, "fast.serca": 0.6}


def scalar(x) -> float:
    return float(np.asarray(x).reshape(-1)[0])


# ---------------------------------------------------------------------------------------------------------------------
# architecture: import rules and registered names
# ---------------------------------------------------------------------------------------------------------------------
def test_slow_modules_import_only_contracts_numpy_and_scipy():
    """SPEC 8.1 import rules: the slow layer knows nothing about the fast, organism, engine or gene layers."""
    for filename in SLOW_MODULES:
        for node in ast.walk(ast.parse((SLOW_DIR / filename).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                assert all(a.name.split(".")[0] in {"numpy", "scipy"} for a in node.names), filename
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0:
                    assert node.module.split(".")[0] in {"__future__", "typing", "dataclasses", "numpy", "scipy"}, \
                        (filename, node.module)
                elif node.level == 1:
                    assert node.module in (None, "er", "fate", "redox_mito"), (filename, node.module)
                else:
                    assert node.level == 2 and node.module in {"params", "types", "units"}, (filename, node.module)


def test_slow_modules_read_only_registered_parameters(reg_human):
    """N01 for this unit: every parameter name the slow modules read exists in the registry."""
    found: set[str] = set()
    for filename in SLOW_MODULES:
        names = param_names_in_source((SLOW_DIR / filename).read_text(encoding="utf-8"))
        assert all(name in reg_human for name in names), sorted(n for n in names if n not in reg_human)
        found |= names
    slow_names = {n for n in reg_human.names if n.startswith("slow.")}
    assert slow_names <= found, f"slow parameters read by no equation: {sorted(slow_names - found)}"


# ---------------------------------------------------------------------------------------------------------------------
# er.py: (S1)-(S5), (S7)
# ---------------------------------------------------------------------------------------------------------------------
def test_hill_and_positive_part():
    assert er.hill(2.0, 2.0, 4.0) == pytest.approx(0.5)
    assert er.hill(-1.0, 2.0, 3.0) == 0.0
    assert er.hill(1.0, 3.0, 2.0) == pytest.approx(0.1)
    np.testing.assert_array_equal(er.positive_part(np.array([-0.5, 0.0, 0.3])), [0.0, 0.0, 0.3])


def test_shared_columns_view_gives_the_same_values(p_human):
    p = p_human.replace({"slow.perk": [1.0, 0.5, 0.2]})
    q = er.SharedColumns(p)
    assert q["slow.K_att"].shape == (1, 1) and q["slow.perk"].shape == (3, 1)
    np.testing.assert_array_equal(q["slow.perk"], p["slow.perk"])
    np.testing.assert_array_equal(er.atf6_signal(q) * np.ones((3, 1)), er.atf6_signal(p))


def test_synthesis_load_scales_with_gene_output(p_human):
    Tr = np.array([[0.3, 0.6]])
    np.testing.assert_allclose(er.synthesis_load(Tr, p_human, 0.45), Tr / 0.45)
    np.testing.assert_allclose(er.synthesis_load(Tr, p_human.replace({"slow.f_ins": 0.75}), 0.45), 0.75 * Tr / 0.45)


def test_clearance_capacity_shares(p_human):
    p = p_human
    phi_ref = scalar(er.hill(300.0, p["slow.K_f"], p["slow.h_f"]))
    w_f, w_aut, k_fX = (p.scalar(n) for n in ("slow.w_f", "slow.w_aut", "slow.k_fX"))
    assert scalar(er.clearance_capacity(300.0, 1.0, 1.0, p, phi_ref)) == pytest.approx(1.0, abs=1e-15)
    # the chaperone pool scales everything; oxidative damage and low ER Ca hit only the folding share
    assert scalar(er.clearance_capacity(300.0, 1.7, 1.0, p, phi_ref)) == pytest.approx(1.7)
    assert scalar(er.clearance_capacity(300.0, 1.0, 2.0, p, phi_ref)) == pytest.approx(w_f / (1 + k_fX) + 1 - w_f)
    assert scalar(er.clearance_capacity(300.0, 1.0, 0.5, p, phi_ref)) == pytest.approx(1.0)     # (X - 1)_+ = 0
    assert scalar(er.clearance_capacity(0.0, 1.0, 1.0, p, phi_ref)) == pytest.approx(1 - w_f)
    low, high = (scalar(er.clearance_capacity(c, 1.0, 1.0, p, phi_ref)) for c in (100.0, 400.0))
    assert low < 1.0 < high
    # gene handles: fold acts on the folding share, erad and aut on the disposal share
    assert scalar(er.clearance_capacity(300.0, 1.0, 1.0, p.replace({"slow.fold": 0.0}), phi_ref)) \
        == pytest.approx(1 - w_f)
    assert scalar(er.clearance_capacity(300.0, 1.0, 1.0, p.replace({"slow.aut": 0.0}), phi_ref)) \
        == pytest.approx(w_f + (1 - w_f) * (1 - w_aut))
    assert scalar(er.clearance_capacity(300.0, 1.0, 1.0, p.replace({"slow.erad": 0.0}), phi_ref)) \
        == pytest.approx(w_f + (1 - w_f) * w_aut)


def _random_balance_inputs(p_human, rng, n):
    p = p_human.replace({
        "slow.perk": rng.uniform(0.01, 2.0, n), "slow.K_att": rng.uniform(0.2, 5.0, n),
        "slow.S_ext": rng.uniform(0.0, 3.0, n), "slow.m_frac": rng.uniform(0.0, 0.5, n),
        "slow.f_mis": rng.uniform(0.5, 3.0, n), "slow.k_lipo": rng.uniform(0.0, 2.0, n)})
    J0 = rng.uniform(0.05, 3.0, (n, 3))
    Phi = rng.uniform(0.1, 4.0, (n, 3))
    FFA = rng.uniform(0.0, 1.0, (n, 1))
    kap = rng.uniform(0.2, 1.0, (n, 1))
    return p, J0, Phi, FFA, kap


def test_er_balance_is_the_unique_positive_root(p_human, rng):
    """N11: the returned U solves the balance, is positive, and the other root of the quadratic is negative."""
    n = 300
    p, J0, Phi, FFA, kap = _random_balance_inputs(p_human, rng, n)
    U, att = er.er_balance(J0, Phi, FFA, p, kap)
    assert U.shape == (n, 3) and np.all(U > 0.0) and np.all((att > 0.0) & (att < 1.0))
    S_tr, S_x = er.burden_inputs(J0, FFA, p)
    pe = p["slow.perk"] / p["slow.K_att"]
    clearance = kap * Phi * U
    np.testing.assert_allclose(clearance, S_tr / (1.0 + U * pe) + S_x, rtol=1e-12)
    np.testing.assert_allclose(att, 1.0 / (1.0 + U * pe), rtol=1e-15)
    a, b, c = kap * Phi * pe, kap * Phi - S_x * pe, -(S_tr + S_x)
    # the SPEC's form of the same root
    np.testing.assert_allclose(U, (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a), rtol=1e-7)     # loses digits
    for i, k in ((0, 0), (17, 1), (123, 2), (299, 0)):
        roots = np.roots([a[i, k], b[i, k], c[i, k]]).real
        assert np.sum(roots > 0.0) == 1
        assert roots.max() == pytest.approx(U[i, k], rel=1e-6)


def test_er_balance_stays_finite_as_perk_goes_to_zero(p_human):
    """N11: with PERK lost the balance has no attenuation, U -> (S_tr + S_x)/(kap Phi)."""
    perk = np.array([1.0, 0.1, 1e-3, 1e-6, 1e-9, 0.0])
    p = p_human.replace({"slow.perk": perk, "slow.S_ext": 0.3})
    U, att = er.er_balance(1.2, 0.9, 0.5, p, 0.5)
    assert np.all(np.isfinite(U)) and np.all(np.isfinite(att))
    assert np.all(np.diff(U[:, 0]) >= 0.0), "less attenuation must not lower the burden"
    S_tr, S_x = er.burden_inputs(1.2, 0.5, p)
    limit = scalar((S_tr + S_x)[0] / (0.5 * 0.9))
    assert U[-1, 0] == pytest.approx(limit, rel=1e-5) and att[-1, 0] == pytest.approx(1.0, abs=1e-5)
    assert U[-1, 0] == U[-2, 0], "perk is floored at num.perk_floor"
    # the cancellation-free root stays accurate where the textbook formula loses digits
    a = 0.45 * 1e-6
    assert a * U[-1, 0] ** 2 + (0.45 - scalar(S_x[0]) * 1e-6) * U[-1, 0] - scalar((S_tr + S_x)[0]) \
        == pytest.approx(0.0, abs=1e-14)


def test_er_balance_monotone_in_load_and_capacity(p_human):
    base = scalar(er.er_balance(1.0, 1.0, 0.0, p_human, 0.5).U)
    assert scalar(er.er_balance(1.5, 1.0, 0.0, p_human, 0.5).U) > base              # more synthesis
    assert scalar(er.er_balance(1.0, 1.0, 0.5, p_human, 0.5).U) > base              # lipid load
    assert scalar(er.er_balance(1.0, 1.5, 0.0, p_human, 0.5).U) < base              # more capacity
    for change in ({"slow.S_ext": 1.0}, {"slow.m_frac": 0.25}, {"slow.f_mis": 2.0}, {"slow.perk": 0.5},
                   {"slow.K_att": 2.0}):
        assert scalar(er.er_balance(1.0, 1.0, 0.0, p_human.replace(change), 0.5).U) > base, change
    # a dominant mutant share adds k_mut times its share to the burden production (S3)
    S_tr, S_x = er.burden_inputs(1.0, 0.25, p_human.replace({"slow.m_frac": 0.5, "slow.S_ext": 0.4}))
    assert scalar(S_tr) == pytest.approx(1.0 + p_human.scalar("slow.k_mut") * 0.5)
    assert scalar(S_x) == pytest.approx(0.4 + p_human.scalar("slow.k_lipo") * 0.25)


def test_upr_outputs_wild_type_and_handles(p_human):
    p = p_human
    U = np.array([[0.5, 1.0, 3.0, 8.0]])
    out = er.upr_outputs(U, p)
    np.testing.assert_allclose(out.R, er.hill(U, p["slow.K_R"], 4.0))
    np.testing.assert_allclose(out.CHOP, er.hill(U, p["slow.K_c"], p["slow.n_c"]))
    assert out.phix[0, 1] == pytest.approx(1.0) and np.all(np.diff(out.phix[0]) < 0.0)     # congestion
    assert np.all(np.diff(out.R[0]) > 0.0) and np.all(np.diff(out.CHOP[0]) > 0.0)
    np.testing.assert_array_equal(er.upr_outputs(U, p.replace({"slow.chop": 0.0})).CHOP, 0.0)
    np.testing.assert_array_equal(er.upr_outputs(U, p.replace({"slow.ire1": 0.0})).R, 0.0)
    np.testing.assert_allclose(er.upr_outputs(U, p.replace({"slow.export": 0.3})).phix, 0.3 * out.phix)
    # WFS1 loss disinhibits ATF6 (S4): a6sig = 1 + k_W, drive = U [(1 - a_6) + a_6 (1 + k_W)]
    a_6, k_W = p.scalar("slow.a_6"), p.scalar("slow.k_W")
    null = p.replace({"slow.wfs1": 0.0})
    assert scalar(er.atf6_signal(null)) == pytest.approx(1.0 + k_W)
    assert scalar(er.atf6_signal(p.replace({"slow.wfs1": 2.0}))) == pytest.approx(1.0)      # no gain above 1
    np.testing.assert_allclose(er.upr_outputs(U, null).CHOP,
                               er.hill(U * (1 - a_6 + a_6 * (1 + k_W)), p["slow.K_c"], p["slow.n_c"]))
    # PERK loss removes the PERK share of the CHOP drive
    np.testing.assert_allclose(er.upr_outputs(U, p.replace({"slow.perk": 0.0})).CHOP,
                               er.hill(U * a_6, p["slow.K_c"], p["slow.n_c"]))


def test_upr_outputs_with_dynamic_atf4_reduce_to_the_closed_form(p_human):
    p = p_human.replace({"slow.perk": 0.6, "slow.wfs1": 0.4, "slow.chop": 0.9})
    U = np.linspace(0.3, 6.0, 7).reshape(1, -1)
    closed, dynamic = er.upr_outputs(U, p), er.upr_outputs(U, p, A4=p["slow.perk"] * U)
    np.testing.assert_allclose(dynamic.CHOP, closed.CHOP, rtol=1e-13)
    np.testing.assert_array_equal(dynamic.R, closed.R)
    assert np.all(er.upr_outputs(U, p, A4=0.0 * U).CHOP < closed.CHOP)


def test_folded_yield_terms(p_human):
    base = scalar(er.folded_yield(1.2, 0.5, 0.0, 1.0, p_human))
    assert base == pytest.approx(0.6)
    assert scalar(er.folded_yield(1.2, 0.5, 0.0, 1.0, p_human.replace({"slow.m_frac": 0.5}))) == pytest.approx(0.3)
    ridd = p_human.scalar("slow.rho_ridd")
    assert scalar(er.folded_yield(1.2, 0.5, 0.4, 0.7, p_human)) == pytest.approx(0.6 * (1 - ridd * 0.4) * 0.7)


def test_induction_strength_and_bp_target(p_human):
    p = p_human
    i_4, i_6, i_X = (p.scalar(n) for n in ("slow.i_4", "slow.i_6", "slow.i_X"))
    assert i_4 + i_6 + i_X == pytest.approx(1.0)
    assert scalar(er.induction_strength(p)) == pytest.approx(1.0)
    assert scalar(er.induction_strength(p.replace({"slow.perk": 0.0}))) == pytest.approx(1.0 - i_4)
    assert scalar(er.induction_strength(p.replace({"slow.perk": 2.0}))) == pytest.approx(1.0)
    assert scalar(er.induction_strength(p.replace({"slow.xbp1": 0.0}))) == pytest.approx(1.0 - i_X)
    assert scalar(er.induction_strength(p.replace({"slow.wfs1": 0.0}))) \
        == pytest.approx(1.0 + i_6 * p.scalar("slow.k_W"))
    # A(u) and the target of the chaperone pool
    K_A, beta_B = p.scalar("slow.K_A"), p.scalar("slow.beta_B")
    assert scalar(er.chaperone_activation(K_A, p)) == pytest.approx(0.5)
    assert scalar(er.bp_target(1.0, p)) == 1.0
    U = np.array([[0.2, 1.0, 2.0, 5.0, 1e6]])
    target = er.bp_target(U, p)[0]
    assert np.all(np.diff(target) > 0.0)
    assert target[-1] == pytest.approx(1.0 + beta_B * (1.0 - 1.0 / (K_A ** 2 + 1.0)), rel=1e-9)     # 3.4
    assert target[-1] == pytest.approx(3.4, rel=1e-9)
    np.testing.assert_allclose(er.bp_target(U, p.replace({"slow.bip": 0.5})), 0.5 * er.bp_target(U, p))
    np.testing.assert_allclose(er.bp_from_activation(er.chaperone_activation(U, p), p), er.bp_target(U, p))
    # without PERK the adaptive response is weaker
    assert scalar(er.bp_target(3.0, p.replace({"slow.perk": 0.0}))) < scalar(er.bp_target(3.0, p))


# ---------------------------------------------------------------------------------------------------------------------
# redox_mito.py: (S8)-(S11), IAPP
# ---------------------------------------------------------------------------------------------------------------------
def test_serca_target(p_human):
    p = p_human
    k_sC, k_sX, k_sF, k_sN = (p.scalar(n) for n in ("slow.k_sC", "slow.k_sX", "slow.k_sF", "slow.k_sN"))
    assert scalar(redox_mito.serca_target(0.015, 1.0, 0.0, 0.0, p, 0.015)) == 1.0
    assert scalar(redox_mito.serca_target(0.015, 0.5, 0.0, 0.0, p, 0.015)) == 1.0          # no gain below X = 1
    value = scalar(redox_mito.serca_target(0.3, 1.8, 0.4, 0.2, p, 0.015))
    assert value == pytest.approx((1 + k_sC * 0.015) / (1 + k_sC * 0.3 + k_sX * 0.8 + k_sF * 0.4 + k_sN * 0.2))
    for args in ((0.3, 1.0, 0.0, 0.0), (0.015, 2.0, 0.0, 0.0), (0.015, 1.0, 0.5, 0.0), (0.015, 1.0, 0.0, 0.5)):
        assert scalar(redox_mito.serca_target(*args, p, 0.015)) < 1.0, args


def test_txnip_follows_glycolytic_flux(p_human):
    p = p_human
    J_set = 0.31
    TX_ref = scalar(redox_mito.txnip(J_set, 0.015, 0.0016, p, J_set, 1.0))
    k_tx, t_U = p.scalar("slow.k_tx"), p.scalar("slow.t_U")
    assert TX_ref == pytest.approx(1.0 / (k_tx ** 2 + 1.0) + t_U * (0.015 + 0.0016))
    assert scalar(redox_mito.txnip(J_set, 0.015, 0.0016, p, J_set, TX_ref)) == pytest.approx(1.0, abs=1e-15)
    J = np.linspace(0.1, 0.9, 9).reshape(1, -1)
    assert np.all(np.diff(redox_mito.txnip(J, 0.015, 0.0016, p, J_set, TX_ref)[0]) > 0.0)
    assert scalar(redox_mito.txnip(k_tx * J_set, 0.0, 0.0, p, J_set, 1.0)) == pytest.approx(0.5)
    assert scalar(redox_mito.txnip(0.5, 0.2, 0.1, p.replace({"slow.txnip": 0.0}), J_set, TX_ref)) == 0.0
    assert scalar(redox_mito.txnip(J_set, 0.3, 0.1, p, J_set, TX_ref)) > 1.0                 # UPR induction


def test_antioxidant_and_ros(p_human):
    p = p_human
    n_N, K_N = p.scalar("slow.n_N"), p.scalar("slow.K_N")
    assert scalar(redox_mito.antioxidant(1.0, p)) == 1.0
    X = np.linspace(0.2, 3.0, 8).reshape(1, -1)
    assert np.all(np.diff(redox_mito.antioxidant(X, p)[0]) > 0.0)                           # NRF2 induction
    flat = redox_mito.antioxidant(X, p.replace({"slow.nrf2": 0.0}))
    np.testing.assert_allclose(flat, 1.0 / (1.0 + n_N / (K_N + 1.0)))
    np.testing.assert_allclose(redox_mito.antioxidant(X, p.replace({"slow.aox": 0.7})),
                               0.7 * redox_mito.antioxidant(X, p))
    rho_m, rho_er, rho_tx, rho_cy, rho_F, rho_O, d_mito = (p.scalar(f"slow.{n}") for n in (
        "rho_m", "rho_er", "rho_tx", "rho_cy", "rho_F", "rho_O", "d_mito"))
    assert rho_m + rho_er + rho_tx == pytest.approx(1.0)
    ROS_ref = scalar(redox_mito.ros(0.31, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, p, 0.31, 1.0))
    assert ROS_ref == pytest.approx(rho_m + rho_er + rho_tx)
    ref_args = dict(J_raw_bar=0.31, Mh=1.0, Jsyn=1.0, TX=1.0, X=1.0, FFA=0.0, cyt=0.0, O_excess=0.0)

    def ros_with(**change) -> float:
        return scalar(redox_mito.ros(**{**ref_args, **change}, p=p, J_set=0.31, ROS_ref=ROS_ref))

    assert ros_with() == pytest.approx(1.0, abs=1e-15)
    assert ros_with(Mh=0.5) == pytest.approx(1.0 + rho_m * d_mito * 0.5)       # damaged mitochondria leak more
    assert ros_with(J_raw_bar=0.62) == pytest.approx(1.0 + rho_m)             # OXIDATIVE flux drives it
    assert ros_with(Jsyn=2.0) == pytest.approx(1.0 + rho_er)
    assert ros_with(TX=3.0) == pytest.approx(1.0 + 2.0 * rho_tx)
    assert ros_with(cyt=0.4) == pytest.approx(1.0 + 0.4 * rho_cy)
    assert ros_with(FFA=1.0) == pytest.approx(1.0 + rho_F)
    assert ros_with(O_excess=0.5) == pytest.approx(1.0 + 0.5 * rho_O)
    assert ros_with(X=2.0) < 1.0                                               # induced antioxidant capacity


def test_mito_target_is_the_relaxation_form_of_s11(p_human):
    p = p_human.replace({"slow.q_mph": 0.7})
    X = np.array([[0.5, 1.0, 1.6, 2.5]])
    Mh = np.array([[0.9, 1.0, 0.8, 0.6]])
    Mh_inf, tau = redox_mito.mito_target(X, p)
    q_mph, delta_M, tau_M = (p.scalar(n) for n in ("slow.q_mph", "slow.delta_M", "slow.tau_M"))
    ode = (q_mph * (1 - Mh) - delta_M * np.maximum(X - 1, 0) * Mh) / tau_M
    np.testing.assert_allclose((Mh_inf - Mh) / tau, ode, rtol=1e-13, atol=1e-18)
    np.testing.assert_array_equal(Mh_inf[0, :2], 1.0)
    np.testing.assert_allclose(tau[0, :2], tau_M / q_mph)
    assert np.all(np.diff(Mh_inf[0, 1:]) < 0.0) and np.all((Mh_inf > 0.0) & (Mh_inf <= 1.0))
    # less mitophagy: lower steady state under damage
    assert scalar(redox_mito.mito_target(2.0, p)[0]) < scalar(redox_mito.mito_target(2.0, p_human)[0])


def test_iapp_module_off_by_default_and_on(p_human):
    p_off, p_on = p_human, p_human.replace({"slow.iapp_on": 1.0})
    k_nuc, k_clr = p_human.scalar("slow.k_nuc"), p_human.scalar("slow.k_clr")
    O = np.array([[0.2, 0.5, np.nan]])
    assert p_off.scalar("slow.iapp_on") == 0.0
    np.testing.assert_array_equal(redox_mito.iapp_excess(O, p_off, np.nan), 0.0)           # exactly 0 when off
    np.testing.assert_allclose(redox_mito.iapp_excess(O[:, :2], p_on, 0.1), [[0.1, 0.4]])
    O_inf, tau_O = redox_mito.iapp_target(1.0, p_on)
    assert scalar(O_inf) == pytest.approx(k_nuc / k_clr) and scalar(tau_O) == pytest.approx(1.0 / k_clr)
    assert scalar(redox_mito.iapp_target(3.0, p_on)[0]) == pytest.approx(9.0 * k_nuc / k_clr)   # W^2
    more = p_on.replace({"slow.iapp": 2.0, "slow.aut": 0.5})
    assert scalar(redox_mito.iapp_target(1.0, more)[0]) == pytest.approx(4.0 * k_nuc / k_clr)
    assert scalar(redox_mito.iapp_target(1.0, more)[1]) == pytest.approx(2.0 / k_clr)


# ---------------------------------------------------------------------------------------------------------------------
# fate.py: (S12)-(S17)
# ---------------------------------------------------------------------------------------------------------------------
def test_identity_stress_and_rates(p_human):
    p = p_human
    J_set = 0.31
    w_iX, w_iU, w_iG, w_iC, k_ok = (p.scalar(f"slow.{n}") for n in ("w_iX", "w_iU", "w_iG", "w_iC", "k_ok"))
    assert scalar(fate.identity_stress(1.0, 1.0, J_set, 0.0, p, J_set)) == 0.0
    assert scalar(fate.identity_stress(0.5, 0.5, k_ok * J_set, 0.0, p, J_set)) == pytest.approx(0.0, abs=1e-15)
    value = scalar(fate.identity_stress(1.5, 2.0, 2.0 * k_ok * J_set, 0.3, p, J_set))
    assert value == pytest.approx(0.5 * w_iX + 1.0 * w_iU + 1.0 * w_iG + 0.3 * w_iC)
    k_re, k_de, K_id = (p.scalar(n) for n in ("slow.k_re", "slow.k_de", "slow.K_id"))
    r, d = fate.identity_rates(np.array([[0.0, K_id, 1e6]]), p)
    assert scalar(r) == pytest.approx(k_re)
    np.testing.assert_allclose(d[0], [0.0, 0.5 * k_de, k_de], rtol=1e-9)
    assert scalar(r) / (scalar(r) + d[0, -1]) == pytest.approx(0.4, rel=1e-6)       # at most 60% dedifferentiated
    r2, d2 = fate.identity_rates(K_id, p.replace({"slow.redif": 0.5, "slow.id_frag": 2.0}))
    assert scalar(r2) == pytest.approx(0.5 * k_re) and scalar(d2) == pytest.approx(k_de)


def test_priming_reference_value_and_family_members(p_human):
    p = p_human
    CHOP_ref, R_ref, c_ref, att_ref = 0.0154, 0.0016, 0.108, 0.5
    w_C, w_J, w_T, w_dam, w_Ca, w_cy, w_O, c_tox, b_bim = (p.scalar(f"slow.{n}") for n in (
        "w_C", "w_J", "w_T", "w_dam", "w_Ca", "w_cy", "w_O", "c_tox", "b_bim"))
    g_M, g_2, g_X, att_cap = (p.scalar(f"slow.{n}") for n in ("g_M", "g_2", "g_X", "att_cap"))
    assert g_M + g_2 + g_X == pytest.approx(1.0)

    def prime(q=p, CHOP=CHOP_ref, R=R_ref, TX=1.0, X=1.0, c=c_ref, att=att_ref, cyt=0.0, O=0.0) -> float:
        return scalar(fate.priming(CHOP, R, TX, X, c, att, cyt, O, q, c_ref, att_ref))

    base = prime()
    assert base == pytest.approx(w_C * CHOP_ref + w_J * R_ref)                 # SPEC 4.6 step 7 (guard = 1)
    assert scalar(fate.guardians(att_ref, p, att_ref)) == pytest.approx(1.0)
    # each stress input adds its weight
    assert prime(TX=2.0) == pytest.approx(base + w_T) and prime(TX=0.5) == pytest.approx(base)
    assert prime(X=3.0) == pytest.approx(base + 2.0 * w_dam)
    assert prime(cyt=0.5) == pytest.approx(base + 0.5 * w_cy)
    assert prime(O=0.4) == pytest.approx(base + 0.4 * w_O)
    # Ca overload: off up to c_tox times the reference Ca, then linear, scaled by calpain
    assert prime(c=c_tox * c_ref) == pytest.approx(base)
    assert prime(c=2.0 * c_ref) == pytest.approx(base + w_Ca * (2.0 - c_tox))
    assert prime(p.replace({"slow.calp": 2.0}), c=2.0 * c_ref) == pytest.approx(base + 2.0 * w_Ca * (2.0 - c_tox))
    assert prime(p.replace({"slow.calp": 2.0})) == pytest.approx(base)          # silent in normoglycaemia
    # BH3-only activators and BAX
    assert prime(p.replace({"slow.bim": 0.0})) == pytest.approx((1.0 - b_bim) * base)
    assert prime(p.replace({"slow.puma": 0.0})) == pytest.approx(b_bim * base)
    assert prime(p.replace({"slow.bim": 0.0, "slow.puma": 0.0})) == 0.0
    assert prime(p.replace({"slow.bax": 0.5})) == pytest.approx(0.5 * base)
    # guardians: separate terms; MCL1 follows translation with a cap
    assert prime(p.replace({"slow.bcl2": 0.0})) == pytest.approx(base / (1.0 - g_2))
    assert prime(p.replace({"slow.bclxl": 2.0})) == pytest.approx(base / (1.0 + g_X))
    assert prime(p.replace({"slow.mcl1": 0.0})) == pytest.approx(base / (g_2 + g_X))
    assert prime(att=0.5 * att_ref) == pytest.approx(base / (0.5 * g_M + g_2 + g_X))     # attenuation lowers MCL1
    assert prime(att=2.0 * att_ref) == pytest.approx(base / (att_cap * g_M + g_2 + g_X))  # capped


def test_hazard_classes_and_immune_term(p_human):
    p = p_human
    h0, h_max, K_P, sigma, kap_imm, v_U = (p.scalar(f"slow.{n}") for n in (
        "h0", "h_max", "K_P", "sigma_het", "kap_imm", "v_U"))
    z3 = np.array([-np.sqrt(3.0), 0.0, np.sqrt(3.0)])
    np.testing.assert_allclose(fate.class_half_point(p, z3), K_P * np.exp(sigma * z3)[None, :])
    np.testing.assert_array_equal(fate.class_half_point(p, np.array([0.0])), [[K_P]])
    np.testing.assert_array_equal(fate.hazard(0.0, 1.0, 0.0, p, z3), np.full((1, 3), h0))
    assert scalar(fate.hazard(K_P, 1.0, 0.0, p, np.array([0.0]))) == pytest.approx(h0 + 0.5 * h_max)
    h = fate.hazard(2.5, 1.0, 0.0, p, z3)[0]
    assert h[0] > h[1] > h[2] > h0, "a lower half-point (z < 0) is a more fragile class"
    assert np.all(np.diff(fate.hazard(np.linspace(0.0, 8.0, 9)[None, :], 1.0, 0.0, p, np.array([0.0]))[0]) > 0.0)
    assert scalar(fate.stress_hazard(1e9, p, np.array([0.0]))) == pytest.approx(h_max)
    assert scalar(fate.stress_hazard(1e9, p.replace({"slow.exec": 0.5}), np.array([0.0]))) \
        == pytest.approx(0.5 * h_max)
    # immune killing: linear in E and visibility, raised by ER stress
    assert scalar(fate.immune_hazard(1.0, 0.5, p)) == pytest.approx(0.5 * kap_imm)
    assert scalar(fate.immune_hazard(0.5, 0.5, p)) == pytest.approx(0.5 * kap_imm)
    assert scalar(fate.immune_hazard(2.0, 0.5, p)) == pytest.approx(0.5 * kap_imm * (1.0 + v_U))
    assert scalar(fate.immune_hazard(2.0, 0.5, p.replace({"slow.vis": 0.0}))) == 0.0
    assert scalar(fate.hazard(0.0, 1.0, 1.0, p, np.array([0.0]))) == pytest.approx(h0 + kap_imm)


def test_replication(p_human, p_mouse):
    p = p_human
    rho0, F_rho, c_inf, p_rep, K_W, tau_age = (p.scalar(f"slow.{n}") for n in (
        "rho0", "F_rho", "c_inf", "p_rep", "K_W", "tau_age"))
    CHOP_ref = 0.0154
    rho = lambda q=p, W=1.0, CHOP=CHOP_ref, age=20.0, norm=1.0: scalar(
        fate.replication(W, CHOP, age, q, norm, CHOP_ref))
    assert rho() == pytest.approx(rho0, rel=1e-15)                               # balanced at reference
    assert rho(norm=1.0003) == pytest.approx(1.0003 * rho0)
    # workload: no restoring term below W = 1, ceiling F_rho at high workload in the young adult
    gains = fate.workload_gain(np.array([[0.2, 1.0, K_W, 50.0]]), p)[0]
    assert gains[0] == 0.0 and gains[1] == 0.0 and 0.0 < gains[2] < 1.0 and gains[3] == pytest.approx(1.0, abs=1e-5)
    assert np.all(np.diff(fate.workload_gain(np.linspace(1.0, 6.0, 11)[None, :], p)[0]) > 0.0)
    assert rho(W=0.3) == pytest.approx(rho0) and rho(W=1e3) == pytest.approx(F_rho * rho0, rel=1e-6)
    # age: only the inducible part declines
    assert scalar(fate.replication_capacity(10.0, p)) == 1.0 and scalar(fate.replication_capacity(20.0, p)) == 1.0
    assert scalar(fate.replication_capacity(20.0 + tau_age, p)) == pytest.approx(c_inf + (1 - c_inf) * np.exp(-1))
    assert rho(age=80.0) == pytest.approx(rho0)
    assert rho(W=1e3, age=1e4) == pytest.approx((1.0 + c_inf * (F_rho - 1.0)) * rho0, rel=1e-6)
    assert scalar(fate.replication_capacity(500.0, p_mouse)) == 1.0             # mouse: c_inf = 1
    # PERK dependence, CHOP brake, dosage
    assert rho(p.replace({"slow.perk": 0.0})) == pytest.approx((1.0 - p_rep) * rho0)
    assert rho(p.replace({"slow.perk": 0.5})) == pytest.approx((1.0 - 0.25 * p_rep) * rho0)
    assert rho(p.replace({"slow.perk": 2.0})) == pytest.approx(rho0)
    assert rho(CHOP=0.5) == pytest.approx(rho0 * 0.5 / (1.0 - CHOP_ref))
    assert rho(CHOP=1.2) == 0.0
    assert rho(p.replace({"slow.rep": 0.5})) == pytest.approx(0.5 * rho0)


def test_gamma_target(p_human):
    p = p_human
    gam_max, J_w = p.scalar("slow.gam_max"), p.scalar("slow.J_w")
    J_set = 0.31
    assert scalar(fate.gamma_target(J_set, p, J_set)) == 0.0
    assert scalar(fate.gamma_target(J_set + J_w, p, J_set)) == pytest.approx(gam_max * np.tanh(1.0))
    J = np.linspace(0.0, 1.0, 41).reshape(1, -1)
    target = fate.gamma_target(J, p, J_set)[0]
    assert np.all(np.abs(target) <= gam_max) and np.all(np.diff(target) >= 0.0)
    assert target[0] == pytest.approx(-gam_max, rel=1e-6) and target[-1] == pytest.approx(gam_max, rel=1e-9)
    np.testing.assert_allclose(fate.gamma_target(J_set + 0.02, p, J_set), -fate.gamma_target(J_set - 0.02, p, J_set))


def test_number_update_is_the_exact_integral(p_human):
    B, D, births = np.array([[1.0, 0.5]]), np.array([[0.1, 0.0]]), np.array([[0.2, 0.0]])
    rho, h, dt = np.array([[3e-4, 1e-3]]), np.array([[1e-4, 2e-2]]), 5.0
    B1, D1, b1 = fate.number_update(B, D, births, rho, h, dt, p_human)
    g = rho - h
    np.testing.assert_allclose(B1, B * np.exp(g * dt), rtol=1e-14)
    np.testing.assert_allclose(D1 - D, h * B * np.expm1(g * dt) / g, rtol=1e-11)
    np.testing.assert_allclose(b1 - births, rho * B * np.expm1(g * dt) / g, rtol=1e-11)
    # balanced turnover: number unchanged, births = deaths = h B dt
    B2, D2, b2 = fate.number_update(B, D, births, h, h, dt, p_human)
    np.testing.assert_array_equal(B2, B)
    np.testing.assert_allclose(D2 - D, h * B * dt, rtol=1e-11)
    np.testing.assert_allclose(D2 - D, b2 - births, rtol=1e-11)
    # a nearly balanced step uses the same limit without loss of accuracy
    B3, D3, _ = fate.number_update(B, D, births, h * (1.0 + 1e-15), h, dt, p_human)
    np.testing.assert_allclose(D3 - D, h * B * dt, rtol=1e-11)
    np.testing.assert_allclose(B3, B, rtol=1e-12)


def test_number_bookkeeping_closes_over_a_long_run(p_human, rng):
    """N11: B(t) = B(0) + births - D_cum to 1e-10 with rates from cell_algebra on a stub fast map, including
    classes that go extinct and classes that expand."""
    n, K, dt = 6, 3, 5.0
    p = p_human.replace({"slow.m_frac": [0.0, 0.0, 0.3, 0.0, 0.5, 0.1], "slow.rep": [1.0, 2.5, 1.0, 0.3, 1.0, 1.0],
                         "slow.h_max": [0.02, 0.02, 0.2, 0.02, 0.2, 0.05]})
    ref = stub_reference(p_human, K)
    st = SlowState.reference(n, ref.w, B0=[1.0, 1.0, 1.0, 0.4, 1.0, 2.0])
    B0 = st.B.copy()
    for step in range(1500):                                  # 20.5 years of 5-day steps
        G = (rng.uniform(4.7, 5.4), rng.uniform(5.0, 6.2))
        alg = algebra(p, ref, st, FFA=0.3 * (step % 7 == 0), E=0.05 * (step > 1400), G=G)
        st.B, st.D_cum, st.births = fate.number_update(st.B, st.D_cum, st.births, alg.rho, alg.h, dt, p)
        st.X = alg.ROS + (st.X - alg.ROS) * np.exp(-dt / p["slow.tau_X"])
        st.Bp = alg.Bp_inf + (st.Bp - alg.Bp_inf) * np.exp(-dt / p["slow.tau_B"])
        st.age = st.age + dt / 365.0
    assert np.all(np.isfinite(st.B)) and np.all(st.B >= 0.0)
    fold = st.B / B0
    assert fold.min() < 1e-6 and fold.max() > 2.0, "the run should cover extinction and expansion"
    assert np.all(st.D_cum >= 0.0) and np.all(st.births >= 0.0)
    assert np.max(np.abs(st.B - (B0 + st.births - st.D_cum))) < 1e-10


# ---------------------------------------------------------------------------------------------------------------------
# cell.py: daily means, cell_algebra, reference constants
# ---------------------------------------------------------------------------------------------------------------------
def test_daily_mean():
    x = np.arange(12.0).reshape(2, 2, 3)
    np.testing.assert_allclose(daily_mean(x, 0.4), 0.6 * x[0] + 0.4 * x[1])
    np.testing.assert_allclose(daily_mean(x, np.array([[0.0], [1.0]])), np.stack([x[0, 0], x[1, 1]]))
    with pytest.raises(ValueError):
        daily_mean(np.ones((3, 2)), 0.4)


@pytest.mark.parametrize("K", [1, 3, 7])
def test_reference_individual_is_a_fixed_point_of_cell_algebra(p, K):
    """SPEC 4.6: with the constants of slow_reference_constants the reference state reproduces itself
    (N11: Ubar = 1 at reference)."""
    ref = stub_reference(p, K)
    alg = algebra(p, ref)
    for name in ("U", "Jsyn", "Bp_inf", "TX", "s_inf", "ROS", "W", "Mh_inf"):
        np.testing.assert_allclose(getattr(alg, name), 1.0, rtol=0, atol=1e-13, err_msg=name)
    for name in ("S_id", "gam_inf"):
        np.testing.assert_allclose(getattr(alg, name), 0.0, rtol=0, atol=1e-13, err_msg=name)
    np.testing.assert_allclose(alg.att, ref.att_ref * np.ones((1, K)), rtol=1e-13)
    np.testing.assert_allclose(alg.CHOP, ref.CHOP_ref * np.ones((1, K)), rtol=1e-13)
    np.testing.assert_allclose(alg.R, ref.R_ref * np.ones((1, K)), rtol=1e-13)
    np.testing.assert_allclose(alg.Prime, ref.Prime_ref * np.ones((1, K)), rtol=1e-12)
    np.testing.assert_allclose(alg.J_raw_bar, ref.J_set * np.ones((1, K)), rtol=1e-13)
    np.testing.assert_allclose(alg.c_bar, ref.c_ref * np.ones((1, K)), rtol=1e-13)
    np.testing.assert_allclose(alg.tau_Mh, p["slow.tau_M"] * np.ones((1, K)), rtol=1e-13)
    # baseline turnover is balanced in every class
    np.testing.assert_allclose(alg.rho, alg.h, rtol=1e-12)
    np.testing.assert_allclose(alg.h, ref.rho_norm * p["slow.rho0"], rtol=1e-13)
    assert np.all(alg.h >= p.scalar("slow.h0")) and np.all(alg.h < 1.01 * p.scalar("slow.h0"))


def test_slow_reference_constants_shapes_and_values(p_human, rng):
    n, K = 5, 3
    p = p_human.replace({"slow.K_att": rng.uniform(0.5, 2.0, n), "slow.K_c": rng.uniform(3.0, 6.0, n),
                         "slow.w_f": rng.uniform(0.6, 0.9, n), "slow.K_P": rng.uniform(3.0, 5.0, n),
                         "slow.k_tx": rng.uniform(1.3, 2.5, n), "org.w_fed": rng.uniform(0.3, 0.5, n)})
    points = stub_fast(np.array(G_STUB).reshape(2, 1, 1), p, ref_mods(n), INC, None)
    c = slow_reference_constants(points, p, p["org.w_fed"], K)
    assert set(c) == {"T_ref", "J_set", "GF_ref", "c_ref", "phiCa_ref", "kap", "att_ref", "CHOP_ref", "R_ref",
                      "Jsyn_ref", "TX_ref", "ROS_ref", "Prime_ref", "rho_norm", "O_ref", "z", "w"}
    for name, value in c.items():
        expected = {"rho_norm": (n, K), "z": (K,), "w": (K,)}.get(name, (n, 1))
        assert value.shape == expected and value.dtype == np.float64, name
    lo, hi = p.scalar("num.kap_lo"), p.scalar("num.kap_hi")
    assert np.all((c["kap"] > lo) & (c["kap"] < hi))
    np.testing.assert_allclose(c["T_ref"], daily_mean(points.Tr, p["org.w_fed"]))
    np.testing.assert_allclose(c["J_set"], daily_mean(points.J_raw, p["org.w_fed"]))
    np.testing.assert_allclose(c["ROS_ref"], p["slow.rho_m"] + p["slow.rho_er"] + p["slow.rho_tx"])
    np.testing.assert_allclose(c["Prime_ref"], p["slow.w_C"] * c["CHOP_ref"] + p["slow.w_J"] * c["R_ref"])
    np.testing.assert_array_equal(c["O_ref"], 0.0)                                           # module off
    # Ubar = 1 for every member; each member equals its own single-row calibration (batch independence)
    ref = Reference.build(n, K, **c)
    np.testing.assert_allclose(algebra(p, ref).U, 1.0, rtol=0, atol=1e-13)
    for i in (0, 3):
        p_i = p.take([i])
        single = slow_reference_constants(stub_fast(np.array(G_STUB).reshape(2, 1, 1), p_i, ref_mods(1), INC, None),
                                          p_i, p_i["org.w_fed"], K)
        for name in ("kap", "att_ref", "CHOP_ref", "Jsyn_ref", "TX_ref", "rho_norm"):
            np.testing.assert_array_equal(single[name][0], c[name][i], err_msg=name)
    # IAPP module on: O_ref = k_nuc/k_clr
    on = slow_reference_constants(points, p.replace({"slow.iapp_on": 1.0}), p["org.w_fed"], K)
    np.testing.assert_allclose(on["O_ref"], p["slow.k_nuc"] / p["slow.k_clr"])
    with pytest.raises(ValueError):
        slow_reference_constants(stub_fast(np.array(G_STUB).reshape(2, 1, 1), p, ref_mods(n, K), INC, None),
                                 p, p["org.w_fed"], K)


def test_cell_algebra_shapes_dtypes_and_no_mutation(p_human, rng):
    n, K = 4, 3
    ref = stub_reference(p_human, K).tile(n)
    p = p_human.replace({"slow.perk": [1.0, 0.5, 1.0, 0.02], "slow.m_frac": [0.0, 0.0, 0.25, 0.0]})
    st = stressed_state(n, ref.w, rng)
    before = st.copy()
    alg = algebra(p, ref, st, FFA=[0.0, 0.3, 0.0, 1.0], E=[0.0, 0.0, 0.5, 0.0])
    assert isinstance(alg, CellAlg)
    for name in CellAlg._fields:
        value = getattr(alg, name)
        assert value.shape == (n, K) and value.dtype == np.float64 and np.all(np.isfinite(value)), name
    for name in SlowState.CLASS_FIELDS + SlowState.ROW_FIELDS:
        np.testing.assert_array_equal(getattr(st, name), getattr(before, name), err_msg=name)
    assert np.all((alg.att > 0.0) & (alg.att <= 1.0)) and np.all(alg.U > 0.0)
    assert np.all((alg.Mh_inf > 0.0) & (alg.Mh_inf <= 1.0)) and np.all(alg.tau_Mh > 0.0)
    assert np.all(alg.h > 0.0) and np.all(alg.rho >= 0.0) and np.all(alg.S_id >= 0.0)
    assert np.all(np.abs(alg.gam_inf) <= p.scalar("slow.gam_max"))


def test_cell_algebra_row_is_bitwise_independent_of_its_batch(p_human, rng):
    """SPEC 3.3 / N07 at the level of this unit: alone, in a batch of 7 and in a batch of 200."""
    K = 3
    ref1 = stub_reference(p_human, K)
    handles = ("slow.perk", "slow.fold", "slow.chop", "slow.bim", "slow.mcl1", "slow.aox", "slow.rep", "slow.wfs1",
               "slow.q_mph", "slow.txnip", "fast.serca", "fast.mt")
    for n in (7, 200):
        p = p_human.replace({name: rng.uniform(0.3, 1.5, n) for name in handles})
        ref = ref1.tile(n)
        st = stressed_state(n, ref.w, rng)
        FFA, E = rng.uniform(0.0, 1.0, n), rng.uniform(0.0, 0.5, n)
        batch = algebra(p, ref, st, FFA=FFA, E=E)
        for i in (0, n // 2, n - 1):
            alone = algebra(p.take([i]), ref1, st.take([i]), FFA=FFA[i], E=E[i])
            for name in CellAlg._fields:
                np.testing.assert_array_equal(getattr(alone, name)[0], getattr(batch, name)[i], err_msg=name)


def test_cell_algebra_reads_no_glucose_and_only_six_fast_fields(p_human, rng):
    """Decision 5: toxicity is flux-driven. The slow layer reads J, J_raw, c, c_er, GF, Tr and nothing else."""
    K = 3
    ref = stub_reference(p_human, K)
    st = stressed_state(1, ref.w, rng)
    f = stub_points(st, p_human, ref, (4.0, 5.0))
    nan = np.full_like(f.J, np.nan)
    env, w_fed = env_now(1), p_human["org.w_fed"]
    full = cell_algebra(f, st, p_human, ref, env, w_fed)
    lean = cell_algebra(f._replace(J_m=nan, o=nan, PF=nan, ISR=nan, amp=nan, eta=nan), st, p_human, ref, env, w_fed)
    for name in CellAlg._fields:
        np.testing.assert_array_equal(getattr(lean, name), getattr(full, name), err_msg=name)
    # glycolytic flux drives TXNIP and identity; oxidative flux drives ROS and the adaptation controller
    more_glycolysis = cell_algebra(f._replace(J=1.5 * f.J), st, p_human, ref, env, w_fed)
    assert np.all(more_glycolysis.TX > full.TX) and np.all(more_glycolysis.S_id >= full.S_id)
    np.testing.assert_array_equal(more_glycolysis.gam_inf, full.gam_inf)
    more_oxidation = cell_algebra(f._replace(J_raw=1.5 * f.J_raw), st, p_human, ref, env, w_fed)
    np.testing.assert_array_equal(more_oxidation.TX, full.TX)
    np.testing.assert_array_equal(more_oxidation.S_id, full.S_id)
    assert np.all(more_oxidation.gam_inf > full.gam_inf) and np.all(more_oxidation.ROS > full.ROS)


def test_cell_algebra_averages_after_the_nonlinearity(p_human, rng):
    """Bridge C (SPEC 4.7): nonlinear quantities are evaluated per operating point and then averaged."""
    K = 3
    ref = stub_reference(p_human, K)
    p = p_human
    st = stressed_state(1, ref.w, rng)
    f = stub_points(st, p, ref, (4.5, 14.0))
    w_fed = p["org.w_fed"]
    alg = cell_algebra(f, st, p, ref, env_now(1), w_fed)
    J0 = er.synthesis_load(f.Tr, p, ref.T_ref)
    Phi = er.clearance_capacity(f.c_er, st.Bp, st.X, p, ref.phiCa_ref)
    U, att = er.er_balance(J0, Phi, 0.0, p, ref.kap)
    upr = er.upr_outputs(U, p)
    np.testing.assert_array_equal(alg.U, daily_mean(U, w_fed))
    np.testing.assert_array_equal(alg.att, daily_mean(att, w_fed))
    np.testing.assert_array_equal(alg.CHOP, daily_mean(upr.CHOP, w_fed))
    np.testing.assert_array_equal(alg.R, daily_mean(upr.R, w_fed))
    np.testing.assert_allclose(alg.Jsyn, daily_mean(er.folded_yield(J0, att, upr.R, upr.phix, p), w_fed) / ref.Jsyn_ref)
    np.testing.assert_allclose(alg.W, daily_mean(f.GF, w_fed) / ref.GF_ref)
    # ... which is not the value at the mean burden
    assert np.all(alg.CHOP > 1.02 * er.upr_outputs(alg.U, p).CHOP)
    # one operating point lasting all day = two identical points
    single = FastOut(*(x[1] for x in f))
    twice = FastOut(*(np.stack([x[1], x[1]]) for x in f))
    a1 = cell_algebra(single, st, p, ref, env_now(1), w_fed)
    a2 = cell_algebra(twice, st, p, ref, env_now(1), w_fed)
    for name in CellAlg._fields:
        np.testing.assert_allclose(getattr(a1, name), getattr(a2, name), rtol=1e-13, atol=1e-16, err_msg=name)
    with pytest.raises(ValueError):
        cell_algebra(FastOut(*(x[0, 0] for x in f)), st, p, ref, env_now(1), w_fed)


def test_cell_algebra_environment_and_stress_directions(p_human):
    K = 3
    ref = stub_reference(p_human, K)
    base = algebra(p_human, ref)
    lipid = algebra(p_human, ref, FFA=1.0)
    assert np.all(lipid.U > base.U) and np.all(lipid.s_inf < base.s_inf) and np.all(lipid.ROS > base.ROS)
    assert np.all(lipid.CHOP > base.CHOP) and np.all(lipid.Bp_inf > base.Bp_inf) and np.all(lipid.Prime > base.Prime)
    immune = algebra(p_human, ref, E=0.5)
    assert np.all(immune.h > base.h) and np.all(immune.s_inf < base.s_inf) and np.all(immune.S_id > base.S_id)
    assert np.all(immune.Prime > base.Prime) and np.all(immune.ROS > base.ROS)
    np.testing.assert_array_equal(immune.U, base.U)
    np.testing.assert_allclose(immune.h - base.h - p_human["slow.kap_imm"] * 0.5,
                               fate.stress_hazard(immune.Prime, p_human, ref.z)
                               - fate.stress_hazard(base.Prime, p_human, ref.z), rtol=1e-9, atol=1e-18)
    # a dominant misfolding mutant: burden, CHOP, priming and hazard up; yield and replication down
    mutant = algebra(p_human.replace({"slow.m_frac": 0.5}), ref)
    assert np.all(mutant.U > 2.0) and np.all(mutant.CHOP > 3.0 * base.CHOP) and np.all(mutant.Jsyn < 0.5)
    assert np.all(mutant.rho < base.rho) and np.all(mutant.att < base.att)
    assert np.all(mutant.h[:, 0] > mutant.h[:, 1]) and np.all(mutant.h[:, 1] > mutant.h[:, 2])
    assert np.all(mutant.h > base.h)
    # high glucose: workload up, oxidative flux above the set-point (gamma target up), replication up
    high = algebra(p_human, ref, G=(9.0, 14.0))
    assert np.all(high.W > 2.0) and np.all(high.gam_inf > 0.0) and np.all(high.rho > base.rho)
    assert np.all(high.S_id > 0.0) and np.all(high.TX > 1.0) and np.all(high.c_bar > base.c_bar)


def test_cell_algebra_is_finite_without_perk(p_human):
    """N11: PERK loss leaves every algebraic quantity finite (no attenuation, weaker induction and replication)."""
    ref = stub_reference(p_human, 3)
    base = algebra(p_human, ref)
    null = algebra(p_human.replace({"slow.perk": 0.0}), ref)
    for name in CellAlg._fields:
        assert np.all(np.isfinite(getattr(null, name))), name
    assert np.all(null.U > base.U) and np.all(null.att > 0.999) and np.all(null.CHOP < base.CHOP)
    assert np.all(null.rho < 0.25 * base.rho) and np.all(null.Jsyn > base.Jsyn)


def test_cell_algebra_iapp_module(p_human):
    K = 3
    off = p_human
    on = p_human.replace({"slow.iapp_on": 1.0})
    ref_off = stub_reference(off, K)
    ref_on = stub_reference(on, K)
    assert scalar(ref_on.O_ref) == pytest.approx(off.scalar("slow.k_nuc") / off.scalar("slow.k_clr"))
    loaded = SlowState.reference(1, ref_on.w, O=scalar(ref_on.O_ref) + 0.6)
    # off: the oligomer state is ignored
    base = algebra(off, ref_off)
    ignored = algebra(off, ref_off, SlowState.reference(1, ref_off.w, O=5.0))
    for name in CellAlg._fields:
        np.testing.assert_array_equal(getattr(ignored, name), getattr(base, name), err_msg=name)
    # on: at O_ref nothing changes; above it ROS and priming rise by their weights
    at_ref = algebra(on, ref_on, SlowState.reference(1, ref_on.w, O=scalar(ref_on.O_ref)))
    np.testing.assert_allclose(at_ref.ROS, 1.0, atol=1e-13)
    excess = algebra(on, ref_on, loaded)
    np.testing.assert_allclose(excess.ROS - at_ref.ROS, 0.6 * on.scalar("slow.rho_O") / scalar(ref_on.ROS_ref),
                               rtol=1e-9)
    np.testing.assert_allclose(excess.Prime - at_ref.Prime, 0.6 * on.scalar("slow.w_O"), rtol=1e-9)


# Inputs of the prototype comparison: N = 2 rows, K = 3 classes, both operating points.
GOLDEN_REF = dict(T_ref=0.446, J_set=0.312, GF_ref=0.0847, c_ref=0.1082, phiCa_ref=0.6575, kap=0.4993,
                  att_ref=0.5001, CHOP_ref=0.01541, R_ref=0.001603, Jsyn_ref=0.4991, TX_ref=0.2690, ROS_ref=1.0,
                  O_ref=0.0)
GOLDEN_RHO_NORM = [1.00045, 1.00008, 1.000014]
GOLDEN_PARAMS = {
    "slow.m_frac": [0.1, 0.0], "slow.perk": [0.6, 1.0], "slow.wfs1": [0.5, 1.0], "slow.chop": [0.8, 1.0],
    "slow.bim": [0.7, 1.0], "slow.mcl1": [0.8, 1.0], "slow.S_ext": [0.2, 0.0], "slow.txnip": [1.2, 1.0],
    "slow.aox": [0.8, 1.0], "slow.nrf2": [0.7, 1.0], "slow.rep": [0.9, 1.0], "slow.export": [0.8, 1.0],
    "slow.f_ins": [0.9, 1.0], "slow.fold": [0.9, 1.0],
    "slow.ire1": [1.0, 1.3], "slow.atf6": [1.0, 0.8], "slow.xbp1": [1.0, 0.6], "slow.q_mph": [1.0, 0.7],
    "slow.calp": [1.0, 2.0], "slow.cyt_sens": [1.0, 1.5], "slow.vis": [1.0, 1.2], "slow.exec": [1.0, 1.1],
    "slow.bax": [1.0, 0.9], "slow.puma": [1.0, 0.5], "slow.bcl2": [1.0, 1.2], "slow.bclxl": [1.0, 0.7],
    "slow.id_frag": [1.0, 1.5], "slow.redif": [1.0, 0.8], "slow.erad": [1.0, 0.7], "slow.aut": [1.0, 0.6],
    "slow.bip": [1.0, 1.1], "slow.f_mis": [1.0, 1.3]}
# Produced by the prototype's cell_alg for these inputs (14 significant digits).
GOLDEN = {
    "human": {
        "U": [[2.4083742183171, 2.1868694704247, 1.8199842777718],
              [1.4921831128899, 1.2736018763616, 0.90091113792927]],
        "att": [[0.40907772552807, 0.43276122495871, 0.47842656583481],
                [0.40241118831759, 0.44095947161667, 0.52712114687213]],
        "R": [[0.051228169661442, 0.035650935709634, 0.017566843944649],
              [0.010731155797049, 0.0057245474028034, 0.0014452421129738]],
        "CHOP": [[0.10063121890684, 0.078000657192008, 0.047072279351627],
                 [0.04219219852074, 0.026699591336572, 0.0096500355916712]],
        "Jsyn": [[0.31634049794005, 0.40039830499857, 0.54989928882075],
                 [0.8521393482014, 1.0752422508586, 1.5077500426066]],
        "Bp_inf": [[2.3554016396357, 2.1917760812819, 1.8750567522525],
                   [1.5493374654745, 1.3523803563564, 1.0107082941649]],
        "TX": [[1.3583812427156, 1.4181784702511, 1.4626119004165],
               [1.2962468983958, 1.3622454429245, 1.4253890264212]],
        "s_inf": [[0.78643875191237, 0.77099792009005, 0.83820083824688],
                  [0.73169102653833, 0.81519899582728, 0.81233447002242]],
        "ROS": [[1.3402754720998, 1.4229107987355, 1.5501352451367],
                [1.0716920230018, 1.2249289225856, 1.4172191213373]],
        "W": [[1.4403778040142, 1.7945690672963, 2.1487603305785],
              [2.5029515938607, 2.8571428571429, 3.211334120425]],
        "Prime": [[1.0375130038661, 1.0201926901123, 0.56028866811555],
                  [0.98140210512087, 0.63909331779857, 0.70466029386541]],
        "h": [[0.00073905823368448, 0.00023336513428144, 0.0001316721935503],
              [0.0012205222855564, 0.00066698592591538, 0.00061460146945112]],
        "rho": [[0.00010361274856028, 0.00011876817110132, 0.0001355147120816],
                [0.00017624238347484, 0.00018646793494962, 0.00019467811713342]],
        "S_id": [[0.70418710915856, 0.99343473521236, 0.40999213888592],
                 [1.2460915564449, 0.33680093818078, 0.46923076923077]],
        "gam_inf": [[-0.068330605445763, -0.096345714044459, 0.10003855284146],
                    [-0.052000644660359, 0.1014546714872, -0.11400256383626]],
        "Mh_inf": [[1.0, 0.89285714285714, 1.0], [0.72164948453608, 0.95890410958904, 0.88607594936709]],
        "tau_Mh": [[20.0, 17.857142857143, 20.0], [20.618556701031, 27.397260273973, 25.316455696203]],
        "J_bar": [[0.308, 0.328, 0.348], [0.368, 0.388, 0.408]],
        "J_raw_bar": [[0.2926, 0.2788, 0.348], [0.29808, 0.3492, 0.25704]],
        "c_bar": [[0.1084, 0.1244, 0.1404], [0.1564, 0.1724, 0.1884]],
    },
    "mouse": {
        "U": [[3.1798412228851, 2.9274626024534, 2.4813229418412],
              [1.4921831128899, 1.2736018763616, 0.90091113792927]],
        "att": [[0.34414365523312, 0.36324197847717, 0.40242169923912],
                [0.40241118831759, 0.44095947161667, 0.52712114687213]],
        "R": [[0.14136366518808, 0.10643577729, 0.058392209459852],
              [0.010731155797049, 0.0057245474028034, 0.0014452421129738]],
        "CHOP": [[0.1990569285809, 0.16460073944758, 0.10938971247517],
                 [0.04219219852074, 0.026699591336572, 0.0096500355916712]],
        "Jsyn": [[0.19413962963183, 0.25172390239232, 0.36531608643201],
                 [0.8521393482014, 1.0752422508586, 1.5077500426066]],
        "Bp_inf": [[2.7867154551608, 2.6664872747984, 2.4049818584082],
                   [1.5493374654745, 1.3523803563564, 1.0107082941649]],
        "TX": [[1.6107308110139, 1.6288051341208, 1.6006468725725],
               [1.2962468983958, 1.3622454429245, 1.4253890264212]],
        "s_inf": [[0.70628559768369, 0.70225425292037, 0.77857622283947],
                  [0.73169102653833, 0.81519899582728, 0.81233447002242]],
        "ROS": [[1.3501433344886, 1.4156986055689, 1.5148011412842],
                [1.0716920230018, 1.2249289225856, 1.4172191213373]],
        "W": [[1.4403778040142, 1.7945690672963, 2.1487603305785],
              [2.5029515938607, 2.8571428571429, 3.211334120425]],
        "Prime": [[2.3472938496378, 2.1086616078372, 1.2498592287507],
                  [0.98140210512087, 0.63909331779857, 0.70466029386541]],
        "h": [[0.056114272335623, 0.026928528832181, 0.020165303325362],
              [0.022709466037457, 0.020589747693073, 0.020498405877804]],
        "rho": [[0.016931831044521, 0.022784707538799, 0.029658471143138],
                [0.046415304207929, 0.051181897885598, 0.054761483834897]],
        "S_id": [[1.0899206114425, 1.3637313012267, 0.7406614709206],
                 [1.2460915564449, 0.33680093818078, 0.46923076923077]],
        "gam_inf": [[-0.068330605445763, -0.096345714044459, 0.10003855284146],
                    [-0.052000644660359, 0.1014546714872, -0.11400256383626]],
        "Mh_inf": [[1.0, 0.89285714285714, 1.0], [0.72164948453608, 0.95890410958904, 0.88607594936709]],
        "tau_Mh": [[20.0, 17.857142857143, 20.0], [20.618556701031, 27.397260273973, 25.316455696203]],
        "J_bar": [[0.308, 0.328, 0.348], [0.368, 0.388, 0.408]],
        "J_raw_bar": [[0.2926, 0.2788, 0.348], [0.29808, 0.3492, 0.25704]],
        "c_bar": [[0.1084, 0.1244, 0.1404], [0.1564, 0.1724, 0.1884]],
    },
}


def test_cell_algebra_reproduces_the_validation_prototype(p, profile):
    """Regression against ``cell_alg`` of the validated prototype (RUN-V) for a fixed stub FastOut: every field
    of CellAlg, rows with stressed states, lipid load, cytokines, Ca overload and 32 changed gene handles."""
    grid = np.arange(12, dtype=np.float64).reshape(2, 2, 3)
    Mh = np.array([[0.95, 0.85, 1.0], [0.9, 1.0, 0.7]])
    mt = np.array([[1.0], [0.9]])
    J = 0.26 + 0.02 * grid
    nan = np.full((2, 2, 3), np.nan)
    fast = FastOut(J=J, J_raw=J * Mh * mt, J_m=nan, o=nan, PF=nan, c=0.07 + 0.016 * grid, c_er=150.0 + 22.0 * grid,
                   GF=0.05 + 0.03 * grid, ISR=nan, Tr=0.30 + 0.045 * grid, amp=nan, eta=nan)
    ref = Reference.build(2, 3, rho_norm=np.array([GOLDEN_RHO_NORM]), **GOLDEN_REF)
    st = SlowState.reference(2, ref.w, age0=[35.0, 50.0])
    st.Bp = np.array([[1.0, 1.2, 1.5], [0.9, 1.1, 2.0]])
    st.X = np.array([[1.0, 1.4, 0.8], [1.9, 1.1, 1.3]])
    st.Mh = Mh
    q = p.replace(GOLDEN_PARAMS)
    alg = cell_algebra(fast, st, q, ref, env_now(2, FFA=[0.3, 0.0], E=[0.0, 0.2]), q["org.w_fed"])
    expected = GOLDEN[profile]
    assert set(expected) == set(CellAlg._fields)
    for name in CellAlg._fields:
        np.testing.assert_allclose(getattr(alg, name), np.array(expected[name]), rtol=1e-11, err_msg=name)


# ---------------------------------------------------------------------------------------------------------------------
# hours.py with the stub fast map: N05, mechanics, bookkeeping
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def stub_ref1(reg_human) -> Reference:
    return stub_reference(reg_human.defaults(), 1)


@pytest.fixture(scope="module")
def stub_eq(reg_human, stub_ref1) -> HoursState:
    """Start state of the stub cell at 5.5 mM (SPEC 4.3.6 rule)."""
    return equilibrate_hours(reg_human.defaults(), stub_ref1, stub_fast, glucose_mM=5.5)


def test_stimulus_coercion_and_validation():
    s = Stimulus.coerce({"t_hours": 2.0, "kind": "set_param", "name": "fast.serca", "value": 0.02})
    assert s == Stimulus(2.0, "set_param", "fast.serca", 0.02) and Stimulus.coerce(s) is s
    e = Stimulus.coerce(Event(t_years=3.0 / (24.0 * 365.0), kind="scale_param", name="slow.perk", value=0.5))
    assert e.t_hours == pytest.approx(3.0) and e.kind == "scale_param" and e.name == "slow.perk" and e.value == 0.5
    assert Stimulus.coerce({"t_hours": 1.0, "kind": "remove_cells", "value": 0.5}).name is None
    for bad in ({"t_hours": 1.0, "kind": "explode", "name": "fast.serca", "value": 1.0},
                {"t_hours": 1.0, "kind": "set_param", "value": 1.0},
                {"t_hours": -1.0, "kind": "set_param", "name": "fast.serca", "value": 1.0},
                {"t_hours": 1.0, "kind": "remove_cells", "value": 1.5},
                {"t_hours": 1.0, "t_years": 0.1, "kind": "remove_cells", "value": 0.5}):
        with pytest.raises(ValueError):
            Stimulus.coerce(bad)
    with pytest.raises(TypeError):
        Stimulus.coerce((1.0, "set_param"))


def test_half_time_fold_and_interpolation_on_a_known_curve():
    t = np.linspace(0.0, 30.0, 601)
    tau = 4.0
    rec = (2.0 - np.exp(-t / tau)).reshape(-1, 1, 1) * np.array([[[1.0, 3.0]]])
    flat = np.ones((t.size, 1, 2))
    state = HoursState(slow=SlowState.reference(1, [0.5, 0.5]), signals={})
    tr = HoursTrajectory(t_hours=t, records={"y": rec, "flat": flat}, start=state, end=state, glucose_mM=5.5)
    np.testing.assert_allclose(tr.at("y", 10.01), (2.0 - np.exp(-10.01 / tau)) * np.array([[1.0, 3.0]]), rtol=1e-5)
    np.testing.assert_allclose(tr.fold("y", 30.0), (2.0 - np.exp(-7.5)) * np.ones((1, 2)), rtol=1e-12)
    expected = -tau * np.log(1.0 - 0.5 * (1.0 - np.exp(-30.0 / tau)))
    np.testing.assert_allclose(tr.half_time("y", 30.0), expected, rtol=1e-4)
    shifted = -tau * np.log(0.5 * (1.0 + np.exp(-20.0 / tau)))
    np.testing.assert_allclose(tr.half_time("y", 30.0, t_start=10.0), shifted, rtol=1e-4)
    assert np.all(np.isnan(tr.half_time("flat", 30.0)))
    assert tr.final is state.slow
    with pytest.raises(ValueError):
        tr.at("y", 31.0)


def test_simulate_hours_records_and_argument_checks(p_human, stub_ref1, stub_eq):
    tr = simulate_hours(p_human, stub_ref1, stub_fast, glucose_mM=5.5, hours=6.0, st0=stub_eq, every_h=0.5,
                        stimuli=[{"t_hours": 1.25, "kind": "scale_param", "name": "fast.serca", "value": 0.5}])
    assert set(tr.records) == set(STATE_NAMES) | set(DERIVED_NAMES)
    assert STATE_NAMES == SIGNALS + DAY_STATES + NUMBER_STATES
    assert tr.t_hours[0] == 0.0 and tr.t_hours[-1] == 6.0 and 1.25 in tr.t_hours
    assert np.all(np.diff(tr.t_hours) > 0.0) and tr.t_hours.size == 14
    for name, rec in tr.records.items():
        assert rec.shape == (14, 1, 1) and rec.dtype == np.float64 and np.all(np.isfinite(rec)), name
    assert tr.nfev.shape == (1,) and tr.nfev[0] > 0 and tr.glucose_mM == 5.5
    # start and end states
    for name in SIGNALS:
        np.testing.assert_array_equal(tr.records[name][0], stub_eq.signals[name])
        np.testing.assert_array_equal(tr.records[name][-1], tr.end.signals[name])
    for name in DAY_STATES + ("B", "D_cum", "births"):
        np.testing.assert_array_equal(tr.records[name][0], getattr(stub_eq.slow, name))
        np.testing.assert_array_equal(tr.records[name][-1], getattr(tr.final, name))
    tr.final.validate()
    assert tr.final.age[0] == pytest.approx(stub_eq.slow.age[0] + 6.0 / (24.0 * 365.0)) and np.isnan(tr.final.A1c[0])
    np.testing.assert_array_equal(tr.records["dead_frac"][0], 0.0)
    assert np.all(np.diff(tr.records["dead_frac"][:, 0, 0]) > 0.0)
    # the caller's start state is not modified
    assert stub_eq.slow.age[0] == p_human.scalar("init.age0")
    with pytest.raises(ValueError):
        simulate_hours(p_human, stub_ref1, stub_fast, glucose_mM=5.5, hours=0.0, st0=stub_eq)
    with pytest.raises(ValueError):
        simulate_hours(p_human, stub_ref1, stub_fast, glucose_mM=5.5, hours=6.0, st0=stub_eq, every_h=0.0)
    with pytest.raises(ValueError):
        simulate_hours(p_human, stub_ref1, stub_fast, glucose_mM=5.5, hours=6.0, st0=stub_eq,
                       stimuli=[{"t_hours": 6.0, "kind": "set_param", "name": "fast.serca", "value": 0.02}])
    with pytest.raises(ValueError):
        simulate_hours(p_human, stub_ref1, stub_fast, glucose_mM=5.5, hours=6.0, st0=SlowState.reference(1, [0.5, 0.5]))
    with pytest.raises(ValueError):
        simulate_hours(p_human.tile(3), stub_ref1.tile(2), stub_fast, glucose_mM=5.5, hours=6.0)
    with pytest.raises(KeyError):
        simulate_hours(p_human, stub_ref1, stub_fast, glucose_mM=5.5, hours=6.0, st0=stub_eq,
                       stimuli=[{"t_hours": 1.0, "kind": "set_param", "name": "slow.no_such", "value": 1.0}])


def test_output_times_are_strictly_increasing_when_a_stimulus_sits_on_the_grid(p_human, stub_ref1, stub_eq):
    """6 x 0.05 = 0.30000000000000004: a grid point that equals a stimulus time up to rounding must not give a
    second, degenerate output time."""
    assert 6 * 0.05 != 0.3
    tr = simulate_hours(p_human, stub_ref1, stub_fast, glucose_mM=5.5, hours=1.0, st0=stub_eq, every_h=0.05,
                        stimuli=[{"t_hours": 0.3, "kind": "scale_param", "name": "fast.serca", "value": 0.5}])
    assert tr.t_hours.size == 21 and 0.3 in tr.t_hours and tr.t_hours[0] == 0.0 and tr.t_hours[-1] == 1.0
    assert np.min(np.diff(tr.t_hours)) > 0.049
    # the record at the stimulus time carries the post-stimulus parameters; the state is continuous across it
    i = int(np.flatnonzero(tr.t_hours == 0.3)[0])
    assert scalar(tr.records["c_er"][i]) < 0.7 * scalar(tr.records["c_er"][i - 1])
    assert scalar(tr.records["U"][i]) == pytest.approx(scalar(tr.records["U"][i - 1]), rel=1e-4)
    # an interval that does not divide the protocol: the end is still an output time
    odd = simulate_hours(p_human, stub_ref1, stub_fast, glucose_mM=5.5, hours=1.0, st0=stub_eq, every_h=0.3)
    np.testing.assert_allclose(odd.t_hours, [0.0, 0.3, 0.6, 0.9, 1.0], rtol=1e-15)


def test_simulate_hours_rejects_a_non_finite_fast_map(p_human, stub_ref1, stub_eq):
    def broken(G, p, mods, inc, ref):
        out = stub_fast(G, p, mods, inc, ref)
        return out._replace(Tr=np.full_like(out.Tr, np.nan))

    with pytest.raises(RuntimeError):
        simulate_hours(p_human, stub_ref1, broken, glucose_mM=5.5, hours=2.0, st0=stub_eq)


@pytest.mark.parametrize("glucose", [5.5, 11.0, 25.0])
@pytest.mark.parametrize("genotype", ["wild_type", "mutant"])
def test_n05_hours_steady_state_equals_days_closed_forms(p_human, rng, glucose, genotype):
    """N05: with the slow states frozen, hours mode relaxes to the days-mode closed forms (S3)-(S5), (S7), (S13)
    at one operating point, from a start far away from them; tolerance 1e-6."""
    K = 3
    ref = stub_reference(p_human, K)
    p = p_human if genotype == "wild_type" else p_human.replace({**MUTANT, "env.FFA": 0.4, "env.E": 0.1})
    st = SlowState.reference(1, ref.w) if genotype == "wild_type" else stressed_state(1, ref.w, rng)
    FFA, E = scalar(p["env.FFA"]), scalar(p["env.E"])
    # days-mode closed forms: cell_algebra on the single operating point
    f = stub_fast(np.full((1, K), glucose), p, mods_of(st, p), 0.0, ref)
    alg = cell_algebra(f, st, p, ref, env_now(1, FFA, E), p["org.w_fed"])
    closed = {"U": alg.U, "Ep": p["slow.perk"] * alg.U, "A4": p["slow.perk"] * alg.U, "CHOP": alg.CHOP,
              "x": er.chaperone_activation(alg.U, p), "b": alg.Bp_inf, "R": alg.R, "Peff": alg.Prime}
    quasi = quasi_steady_signals(st, p, ref, stub_fast, glucose_mM=glucose)
    for name in SIGNALS:
        np.testing.assert_allclose(quasi[name], closed[name] * np.ones((1, K)), rtol=1e-12, atol=1e-15, err_msg=name)
    # hours mode from a perturbed signalling state
    far = HoursState(slow=st.copy(), signals={name: 1.8 * quasi[name] + 0.05 for name in SIGNALS})
    tr = simulate_hours(p, ref, stub_fast, glucose_mM=glucose, hours=1500.0, st0=far, frozen=True, every_h=500.0)
    for name in SIGNALS:
        assert np.max(np.abs(tr.end.signals[name] - closed[name])) < 1e-6, name
    # the derived quantities at the steady state are the days-mode ones
    for name in ("att", "Jsyn", "TX", "ROS", "W", "S_id", "rho", "Prime"):
        np.testing.assert_allclose(tr.records[name][-1], getattr(alg, name), rtol=1e-6, atol=1e-9, err_msg=name)
    # culture has no immune killing: hazard = lambda_vitro (h0 + stress), below the days-mode h when E > 0
    culture_h = alg.h - fate.immune_hazard(alg.U, E, p)
    np.testing.assert_allclose(tr.records["h"][-1], culture_h, rtol=1e-6)
    if E > 0.0:
        assert np.all(tr.records["h"][-1] < alg.h)
    # frozen: the day-scale states did not move
    for name in DAY_STATES:
        np.testing.assert_allclose(tr.records[name][-1], getattr(st, name), rtol=1e-12, atol=1e-15, err_msg=name)


def test_n05_also_without_perk(p_human):
    """N05 at the PERK floor: no attenuation, CHOP driven by the ATF6 share only."""
    ref = stub_reference(p_human, 1)
    p = p_human.replace({"slow.perk": 0.0})
    st = SlowState.reference(1, ref.w)
    f = stub_fast(np.full((1, 1), 11.0), p, mods_of(st, p), 0.0, ref)
    alg = cell_algebra(f, st, p, ref, env_now(1), p["org.w_fed"])
    tr = simulate_hours(p, ref, stub_fast, glucose_mM=11.0, hours=1500.0, st0=st, frozen=True, every_h=500.0)
    for name, value in (("U", alg.U), ("CHOP", alg.CHOP), ("R", alg.R), ("b", alg.Bp_inf), ("Peff", alg.Prime)):
        assert abs(scalar(tr.end.signals[name]) - scalar(value)) < 1e-6, name
    assert scalar(tr.end.signals["Ep"]) < 1e-5 and scalar(tr.records["att"][-1]) > 0.99999


def test_equilibrated_start_state_is_a_fixed_point(p_human, stub_ref1, stub_eq):
    """SPEC 4.3.6 start rule: all states dynamic, hazard off; a control culture then stays put."""
    np.testing.assert_array_equal(stub_eq.slow.B, [[1.0]])
    np.testing.assert_array_equal(stub_eq.slow.D_cum, 0.0)
    np.testing.assert_array_equal(stub_eq.slow.births, 0.0)
    assert np.isnan(stub_eq.slow.A1c[0]) and stub_eq.slow.age[0] == p_human.scalar("init.age0")
    reference = SlowState.reference(1, stub_ref1.w)
    assert any(abs(scalar(getattr(stub_eq.slow, n)) - scalar(getattr(reference, n))) > 1e-3 for n in DAY_STATES), \
        "5.5 mM is not the reference individual"

    def drift(start: HoursState) -> dict[str, float]:
        """Largest change of each state over a 96 h control culture, relative to max(|value|, 1)."""
        tr = simulate_hours(p_human, stub_ref1, stub_fast, glucose_mM=5.5, hours=96.0, st0=start, every_h=4.0)
        out = {name: float(np.max(np.abs(rec - rec[0])) / max(abs(rec[0]), 1.0))
               for name, rec in ((n, tr.records[n][:, 0, 0]) for n in SIGNALS + DAY_STATES)}
        out["h"] = abs(scalar(tr.fold("h", 96.0)) - 1.0)
        return out

    # the rule of the SPEC (200 days) leaves only the slowest mode (the store, about 55 days) short of its limit
    after_200d = drift(stub_eq)
    assert max(after_200d.values()) < 5e-4, after_200d
    assert max(after_200d, key=after_200d.get) == "C"
    assert all(value < 2e-5 for name, value in after_200d.items() if name != "C"), after_200d
    # a longer equilibration is a fixed point to the integrator tolerance
    converged = drift(equilibrate_hours(p_human, stub_ref1, stub_fast, glucose_mM=5.5, days=1600.0))
    assert max(converged.values()) < 2e-5, converged
    # default start = equilibration at the protocol glucose; baseline_mM overrides the glucose of the start state
    auto = simulate_hours(p_human, stub_ref1, stub_fast, glucose_mM=5.5, hours=1.0, every_h=1.0)
    for name in SIGNALS:
        np.testing.assert_array_equal(auto.start.signals[name], stub_eq.signals[name])
    switched = simulate_hours(p_human, stub_ref1, stub_fast, glucose_mM=25.0, hours=1.0, every_h=1.0,
                              baseline_mM=5.5)
    np.testing.assert_array_equal(switched.start.slow.C, stub_eq.slow.C)
    assert scalar(switched.records["W"][0]) > 2.0 * scalar(auto.records["W"][0])
    other = equilibrate_hours(p_human, stub_ref1, stub_fast, glucose_mM=11.0, days=50.0)
    assert scalar(other.slow.gamma) > scalar(stub_eq.slow.gamma)          # more flux: adaptation target up


def test_start_from_a_slow_state_uses_quasi_steady_signals(p_human, stub_ref1, rng):
    st = stressed_state(1, stub_ref1.w, rng)
    tr = simulate_hours(p_human, stub_ref1, stub_fast, glucose_mM=8.0, hours=2.0, st0=st, every_h=1.0)
    quasi = quasi_steady_signals(st, p_human, stub_ref1, stub_fast, glucose_mM=8.0)
    for name in SIGNALS:
        np.testing.assert_array_equal(tr.start.signals[name], quasi[name])
        np.testing.assert_array_equal(tr.records[name][0], quasi[name])
    np.testing.assert_allclose(tr.records["Prime"][0], quasi["Peff"], rtol=1e-12)


def test_er_stress_protocol_order_and_stimuli(p_human, stub_ref1, stub_eq):
    """SERCA block on the stub cell: S01 order of half-times, and the three stimulus kinds."""
    kw = dict(glucose_mM=5.5, hours=24.0, st0=stub_eq)
    control = simulate_hours(p_human, stub_ref1, stub_fast, **kw)
    block = simulate_hours(p_human, stub_ref1, stub_fast, stimuli=TG, **kw)
    for name in ("U", "Ep", "A4", "CHOP", "x", "b", "R", "Peff", "h"):
        assert scalar(block.fold(name, 24.0)) > 1.05, name
    assert scalar(block.at("c_er", 0.0)) < 0.1 * scalar(control.at("c_er", 0.0))
    assert scalar(block.at("att", 24.0)) < scalar(control.at("att", 24.0))
    t50 = {name: scalar(block.half_time(name, 24.0)) for name in ("Ep", "x", "A4", "CHOP", "b", "h")}
    assert t50["Ep"] < t50["x"] < t50["A4"] <= t50["CHOP"] < t50["b"] < t50["h"]       # S01
    assert scalar(block.at("dead_frac", 24.0)) > scalar(control.at("dead_frac", 24.0))
    # a stimulus given as Event (years), mapping or Stimulus is the same protocol
    as_event = simulate_hours(p_human, stub_ref1, stub_fast, **kw, stimuli=[
        Event(t_years=0.0, kind="set_param", name="fast.serca", value=0.02)])
    as_scale = simulate_hours(p_human, stub_ref1, stub_fast, **kw, stimuli=[
        Stimulus(0.0, "scale_param", "fast.serca", 0.02)])
    for name in ("U", "CHOP", "h", "B"):
        np.testing.assert_array_equal(as_event.records[name], block.records[name])
        np.testing.assert_array_equal(as_scale.records[name], block.records[name])
    # a later stimulus leaves the earlier course unchanged; washout brings the burden back
    pulse = simulate_hours(p_human, stub_ref1, stub_fast, **kw, stimuli=[
        *TG, {"t_hours": 2.0, "kind": "set_param", "name": "fast.serca", "value": 1.0}])
    early = block.t_hours < 2.0
    np.testing.assert_allclose(pulse.records["U"][early], block.records["U"][early], rtol=1e-5)
    assert scalar(pulse.fold("U", 24.0)) < 1.05 < scalar(block.fold("U", 24.0))
    assert scalar(pulse.at("c_er", 2.0)) > 5.0 * scalar(block.at("c_er", 2.0))          # post-stimulus parameters
    # remove_cells scales the number at its time and nothing else
    removed = simulate_hours(p_human, stub_ref1, stub_fast, **kw, stimuli=[
        {"t_hours": 6.0, "kind": "remove_cells", "value": 0.25}])
    late = control.t_hours >= 6.0
    np.testing.assert_allclose(removed.records["B"][late], 0.75 * control.records["B"][late], rtol=1e-6)
    np.testing.assert_allclose(removed.records["B"][~late], control.records["B"][~late], rtol=1e-6)
    np.testing.assert_allclose(removed.records["U"], control.records["U"], rtol=1e-5)


def test_environment_exposure_and_lambda_vitro(p_human, stub_ref1, stub_eq):
    kw = dict(glucose_mM=5.5, hours=48.0, st0=stub_eq, every_h=1.0)
    control = simulate_hours(p_human, stub_ref1, stub_fast, **kw)
    lipid = simulate_hours(p_human, stub_ref1, stub_fast, env=env_now(1, FFA=1.0), **kw)
    as_stimulus = simulate_hours(p_human, stub_ref1, stub_fast, **kw, stimuli=[
        {"t_hours": 0.0, "kind": "set_param", "name": "env.FFA", "value": 1.0}])
    for name in ("U", "CHOP", "h", "s_ER", "X"):
        np.testing.assert_array_equal(lipid.records[name], as_stimulus.records[name], err_msg=name)
    assert scalar(lipid.at("U", 4.0)) > 1.2 * scalar(control.at("U", 4.0))
    assert scalar(lipid.at("s_ER", 48.0)) < scalar(control.at("s_ER", 48.0))
    assert scalar(lipid.at("h", 48.0)) > scalar(control.at("h", 48.0))
    # cytokines act through priming, SERCA, ROS and identity, not through an immune killing term
    cyto = simulate_hours(p_human, stub_ref1, stub_fast, env=env_now(1, E=0.5), **kw)
    assert scalar(cyto.at("Prime", 0.0)) > scalar(control.at("Prime", 0.0))
    assert scalar(cyto.at("h", 0.0)) == scalar(control.at("h", 0.0))                     # Peff has not moved yet
    assert scalar(cyto.at("h", 48.0)) > scalar(control.at("h", 48.0))
    # lambda_vitro multiplies the hazard and does not feed back on the cell state
    fast_death = simulate_hours(p_human.replace({"slow.lambda_vitro": 8.0}), stub_ref1, stub_fast, **kw)
    np.testing.assert_allclose(fast_death.records["h"], 8.0 * control.records["h"], rtol=1e-4)
    np.testing.assert_allclose(fast_death.records["Peff"], control.records["Peff"], rtol=1e-5)
    np.testing.assert_allclose(fast_death.records["H"][-1], 8.0 * control.records["H"][-1], rtol=1e-4)
    np.testing.assert_allclose(fast_death.at("dead_frac", 48.0), -np.expm1(-fast_death.at("H", 48.0)), rtol=1e-12)


def test_hours_rows_are_independent_and_classes_differ_only_in_number(p_human):
    K = 3
    ref = stub_reference(p_human, K)
    p = p_human.replace({"slow.perk": [1.0, 0.5, 1.0], "slow.bim": [1.0, 1.0, 0.0], "slow.h_max": 0.2})
    kw = dict(glucose_mM=5.5, hours=12.0, stimuli=TG, every_h=0.5)
    batch = simulate_hours(p, ref, stub_fast, **kw)
    assert batch.records["h"].shape == (25, 3, K) and batch.nfev.shape == (3,)
    alone = simulate_hours(p.take([1]), ref, stub_fast, **kw)
    for name in batch.records:
        np.testing.assert_array_equal(batch.records[name][:, 1], alone.records[name][:, 0], err_msg=name)
    # classes share every state except the hazard-dependent ones
    for name in SIGNALS + DAY_STATES + ("Prime", "att", "c_er"):
        np.testing.assert_allclose(np.ptp(batch.records[name], axis=2), 0.0, atol=1e-9, err_msg=name)
    h = batch.records["h"][-1]
    assert np.all(h[:, 0] > h[:, 1]) and np.all(h[:, 1] > h[:, 2])
    dead = batch.records["dead_frac"][-1]
    assert np.all(dead[:, 0] > dead[:, 1]) and np.all(dead[:, 1] > dead[:, 2])
    np.testing.assert_allclose(batch.start.slow.B, np.ones((3, 1)) * ref.w, rtol=1e-15)
    # BIM-null cells are protected; halving PERK changes the response
    assert np.all(h[2] < h[0]) and not np.allclose(batch.records["U"][-1, 1], batch.records["U"][-1, 0])
    # N11 in hours mode: bookkeeping closes
    rec = batch.records
    assert np.max(np.abs(rec["B"] - (rec["B"][0] + rec["births"] - rec["D_cum"]))) < 1e-10
    assert np.all(np.diff(rec["D_cum"], axis=0) >= 0.0) and np.all(np.diff(rec["births"], axis=0) >= 0.0)


def test_hours_iapp_state(p_human):
    on = p_human.replace({"slow.iapp_on": 1.0, "slow.iapp": 3.0})
    ref = stub_reference(p_human.replace({"slow.iapp_on": 1.0}), 1)
    O_ref = scalar(ref.O_ref)
    st = SlowState.reference(1, ref.w, O=O_ref)
    kw = dict(glucose_mM=11.0, hours=96.0, st0=st, every_h=8.0)
    moving = simulate_hours(on, ref, stub_fast, **kw)
    O = moving.records["O"][:, 0, 0]
    assert np.all(np.diff(O) > 0.0) and O[-1] > O_ref                        # nucleation above clearance
    held = simulate_hours(p_human, ref, stub_fast, **kw)
    np.testing.assert_allclose(held.records["O"], O_ref, rtol=1e-12)        # module off: state untouched


# ---------------------------------------------------------------------------------------------------------------------
# with the real Tier R: reference constants (SPEC 4.6) and hours-mode numbers (SPEC 4.3.6, Appendix B.3)
# ---------------------------------------------------------------------------------------------------------------------
def real_reference(p: ParamSet, K: int = 1):
    """(tier_r, Reference) of the wild-type row ``p``: SPEC 4.6 with the fed point from a scalar root find."""
    import betacell.fast.reduced as reduced           # hard import: a broken fast layer must fail, not skip
    tier_r = reduced.tier_r
    ref0 = Reference.build(1, K, **reduced.reference_constants(p))
    mods = ref_mods(1)
    isr = lambda G, inc: scalar(tier_r(np.full((1, 1), G), p, mods, inc, ref0).ISR)
    G_ref, R0, E_G0, S_I, k_I, meal = (p.scalar(f"org.{n}") for n in ("G_fast_ref", "R0", "E_G0", "S_I", "k_I", "meal"))
    k_ren, G_ren, s_ren = (p.scalar(f"org.{n}") for n in ("k_ren", "G_ren", "s_ren"))
    renal = lambda G: k_ren * s_ren * np.logaddexp(0.0, (G - G_ren) / s_ren)
    I_ref = (R0 / G_ref - E_G0 - renal(G_ref) / G_ref) / S_I
    kappa_I = I_ref * k_I / isr(G_ref, 0.0)
    balance = lambda G: (E_G0 + S_I * kappa_I * isr(G, 1.0) / k_I) * G + renal(G) - meal * R0
    G_fed = brentq(balance, G_ref, 20.0, xtol=1e-13)
    points = tier_r(np.array([G_ref, G_fed]).reshape(2, 1, 1), p, mods, INC, ref0)
    constants = slow_reference_constants(points, p, p["org.w_fed"], K)
    ref = Reference.build(1, K, kappa_I=kappa_I, I_ref=I_ref, G_fed_ref=G_fed, **reduced.reference_constants(p),
                          **constants)
    return tier_r, ref


def test_slow_reference_constants_match_spec_4_6(p, profile, runv_reference, printed_close):
    """Regression values of SPEC 4.6 (RUN-V), "to the printed digits, last digit +-1"."""
    tier_r, ref = real_reference(p, 3)
    for name in ("kappa_I", "G_fed_ref", "I_ref", "J_set", "T_ref", "GF_ref", "c_ref", "phiCa_ref", "kap", "att_ref",
                 "CHOP_ref", "R_ref", "Jsyn_ref", "TX_ref", "Prime_ref"):
        printed, digit = runv_reference[profile][name]
        assert printed_close(scalar(getattr(ref, name)), printed, digit), (name, scalar(getattr(ref, name)), printed)
    assert scalar(ref.ROS_ref) == pytest.approx(1.0)
    # the reference individual is a fixed point of the slow algebra with the real fast map (N11: Ubar = 1)
    st = SlowState.reference(1, ref.w)
    G = np.array([p.scalar("org.G_fast_ref"), scalar(ref.G_fed_ref)]).reshape(2, 1, 1)
    alg = cell_algebra(tier_r(G, p, mods_of(st, p), INC, ref), st, p, ref, env_now(1), p["org.w_fed"])
    for name in ("U", "Jsyn", "Bp_inf", "TX", "s_inf", "ROS", "W", "Mh_inf"):
        np.testing.assert_allclose(getattr(alg, name), 1.0, rtol=0, atol=1e-12, err_msg=name)
    np.testing.assert_allclose(alg.gam_inf, 0.0, atol=1e-12)
    np.testing.assert_allclose(alg.rho, alg.h, rtol=1e-12)
    np.testing.assert_allclose(alg.h[0, 1], p.scalar("slow.h0"), rtol=1e-3)


@pytest.fixture(scope="module")
def human(reg_human):
    """Human wild type with the real Tier R: (p, tier_r, Reference K = 1, start state at 5.5 mM)."""
    p = reg_human.defaults()
    tier_r, ref = real_reference(p, 1)
    return p, tier_r, ref, equilibrate_hours(p, ref, tier_r, glucose_mM=5.5)


def test_n05_with_tier_r(human):
    """N05 at 5.5, 11 and 25 mM from the reference slow state, with the printed closed-form values (RUN-V)."""
    p, tier_r, ref, _ = human
    st = SlowState.reference(1, ref.w)
    printed = {5.5: (1.0445, 0.01750, 0.00190), 11.0: (1.3016, 0.03331, 0.00457), 25.0: (1.3804, 0.03948, 0.00578)}
    for glucose, (U, CHOP, R) in printed.items():
        f = tier_r(np.full((1, 1), glucose), p, mods_of(st, p), 0.0, ref)
        alg = cell_algebra(f, st, p, ref, env_now(1), p["org.w_fed"])
        assert scalar(alg.U) == pytest.approx(U, abs=1e-4)
        assert scalar(alg.CHOP) == pytest.approx(CHOP, abs=1e-5)
        assert scalar(alg.R) == pytest.approx(R, abs=1e-5)
        quasi = quasi_steady_signals(st, p, ref, tier_r, glucose_mM=glucose)
        far = HoursState(slow=st.copy(), signals={name: 0.4 * quasi[name] for name in SIGNALS})
        tr = simulate_hours(p, ref, tier_r, glucose_mM=glucose, hours=2000.0, st0=far, frozen=True, every_h=1000.0)
        closed = {"U": alg.U, "Ep": alg.U, "A4": alg.U, "CHOP": alg.CHOP, "x": er.chaperone_activation(alg.U, p),
                  "b": alg.Bp_inf, "R": alg.R, "Peff": alg.Prime}
        for name in SIGNALS:
            assert abs(scalar(tr.end.signals[name]) - scalar(closed[name])) < 1e-6, (glucose, name)


def test_n05_with_tier_r_both_profiles_at_tight_tolerance(p):
    """N05 with integrator tolerances of 1e-10 / 1e-13: the difference is rounding (RUN-V measured 9e-14), so the
    1e-6 of the default tolerances is integrator error, not a difference between the two sets of equations."""
    tier_r, ref = real_reference(p, 1)
    st = SlowState.reference(1, ref.w)
    for glucose in (5.5, 11.0, 25.0):
        f = tier_r(np.full((1, 1), glucose), p, mods_of(st, p), 0.0, ref)
        alg = cell_algebra(f, st, p, ref, env_now(1), p["org.w_fed"])
        closed = {"U": alg.U, "Ep": alg.U, "A4": alg.U, "CHOP": alg.CHOP, "x": er.chaperone_activation(alg.U, p),
                  "b": alg.Bp_inf, "R": alg.R, "Peff": alg.Prime}
        far = HoursState(slow=st.copy(), signals={name: 0.4 * closed[name] for name in SIGNALS})
        tr = simulate_hours(p, ref, tier_r, glucose_mM=glucose, hours=2000.0, st0=far, frozen=True, every_h=1000.0,
                            rtol=1e-10, atol=1e-13)
        for name in SIGNALS:
            assert abs(scalar(tr.end.signals[name]) - scalar(closed[name])) < 1e-10, (glucose, name)


def test_hours_start_state_at_5p5_mM(human):
    """SPEC 4.3.6: the start state is the hours-mode fixed point at 5.5 mM, not the reference individual."""
    p, tier_r, ref, eq = human
    printed = {"U": (1.071, 1e-3), "CHOP": (0.0188, 1e-4), "Peff": (0.244, 1e-3)}
    for name, (value, digit) in printed.items():
        assert scalar(eq.signals[name]) == pytest.approx(value, abs=1.5 * digit), name
    slow = {"Bp": 1.068, "s_ER": 0.978, "X": 1.116, "Mh": 0.966, "C": 0.748, "gamma": 0.047}
    for name, value in slow.items():
        assert scalar(getattr(eq.slow, name)) == pytest.approx(value, abs=1.5e-3), name
    assert scalar(eq.signals["Ep"]) == pytest.approx(scalar(eq.signals["U"]), rel=1e-6)
    assert scalar(eq.signals["b"]) == pytest.approx(scalar(eq.slow.Bp), rel=1e-5)


def test_s01_s02_serca_block_clock(human):
    """S01 / S02 (RUN-V): half-times of the 0-24 h change under thapsigargin and the hazard course."""
    p, tier_r, ref, eq = human
    tr = simulate_hours(p, ref, tier_r, glucose_mM=5.5, hours=96.0, st0=eq, stimuli=TG)
    t50 = {name: scalar(tr.half_time(name, 24.0)) for name in ("Ep", "x", "A4", "CHOP", "b", "Peff", "h")}
    printed = {"Ep": (0.86, 0.02), "x": (2.1, 0.06), "A4": (3.7, 0.06), "CHOP": (6.2, 0.06), "b": (9.5, 0.06),
               "Peff": (9.2, 0.06), "h": (14.0, 0.5)}
    for name, (value, tol) in printed.items():
        assert t50[name] == pytest.approx(value, abs=tol), (name, t50[name])
    assert t50["Ep"] < t50["x"] < t50["A4"] <= t50["CHOP"] < t50["b"] < t50["h"]                  # S01
    assert t50["Ep"] < 1.0 and 3.0 <= t50["CHOP"] <= 10.0                                         # S02
    assert scalar(tr.fold("h", 2.0)) == pytest.approx(1.00, abs=0.01)
    assert scalar(tr.fold("h", 24.0)) == pytest.approx(37.0, abs=1.0)
    assert scalar(tr.fold("h", 96.0)) == pytest.approx(4.6, abs=0.1)
    assert 100.0 * scalar(tr.at("dead_frac", 96.0)) == pytest.approx(0.78, abs=0.01)
    assert scalar(tr.at("c_er", 1.0)) < 20.0                                                      # ER Ca collapsed, uM
    assert np.max(np.abs(tr.records["B"] - (tr.records["B"][0] + tr.records["births"] - tr.records["D_cum"]))) < 1e-10
    assert tr.nfev[0] < 2000


def test_s03_pulse_washout(human):
    """S03 (RUN-V): 2 h thapsigargin, then washout: every marker within 9% of baseline at 24 h."""
    p, tier_r, ref, eq = human
    tr = simulate_hours(p, ref, tier_r, glucose_mM=5.5, hours=24.0, st0=eq, stimuli=[
        *TG, {"t_hours": 2.0, "kind": "set_param", "name": "fast.serca", "value": 1.0}])
    ratio = {name: scalar(tr.fold(name, 24.0)) for name in SIGNALS}
    assert all(abs(r - 1.0) < 0.09 for r in ratio.values()), ratio
    assert max(ratio, key=lambda name: abs(ratio[name] - 1.0)) == "Peff"
    assert ratio["Peff"] == pytest.approx(1.084, abs=0.005) and ratio["R"] == pytest.approx(0.955, abs=0.005)
    assert scalar(tr.fold("U", 2.0)) > 1.5


def test_s06_s07_culture_numbers_at_defaults(human):
    """S06 / S07 at the defaults (RUN-V; both miss their windows, which is for the calibration stage)."""
    p, tier_r, ref, eq = human
    kw = dict(hours=96.0, st0=eq, every_h=0.5)
    control = simulate_hours(p, ref, tier_r, glucose_mM=5.5, **kw)
    dead_control = 100.0 * scalar(control.at("dead_frac", 96.0))
    assert dead_control == pytest.approx(0.052, abs=0.001)
    assert scalar(control.fold("h", 96.0)) == pytest.approx(1.0, abs=1e-3)
    high = simulate_hours(p, ref, tier_r, glucose_mM=25.0, **kw)
    h0 = scalar(control.at("h", 0.0))
    assert scalar(high.at("h", 24.0)) / h0 == pytest.approx(6.7, abs=0.1)
    assert scalar(high.at("h", 96.0)) / h0 == pytest.approx(8.2, abs=0.1)
    dead_high = 100.0 * scalar(high.at("dead_frac", 96.0))
    assert dead_high == pytest.approx(0.35, abs=0.005) and dead_high / dead_control == pytest.approx(6.7, abs=0.1)
    lipid = simulate_hours(p, ref, tier_r, glucose_mM=5.5, env=env_now(1, FFA=1.0), **kw)
    assert scalar(lipid.fold("h", 24.0)) == pytest.approx(1.5, abs=0.05)
    assert scalar(lipid.fold("h", 48.0)) == pytest.approx(1.5, abs=0.05)
    assert scalar(lipid.fold("h", 96.0)) == pytest.approx(1.2, abs=0.05)


def test_s09_bh3_only_and_bax_protect_in_culture(human):
    """S09 in kind: BIM-null, PUMA-null and BAX x0.5 at least halve the death caused by a SERCA block (each
    genotype starts from its own 5.5 mM fixed point)."""
    p, tier_r, ref, _ = human
    kw = dict(glucose_mM=5.5, hours=48.0, stimuli=TG, every_h=1.0)
    dead = lambda q: scalar(simulate_hours(q, ref, tier_r, **kw).at("dead_frac", 48.0))
    wild = dead(p)
    for change in ({"slow.bim": 0.0}, {"slow.puma": 0.0}, {"slow.bax": 0.5}):
        assert dead(p.replace(change)) < 0.5 * wild, change



def test_mouse_profile_hours_mode(reg_mouse):
    """Hours mode on the mouse profile (the RUN-V hours-mode numbers are human only, so this checks behaviour, not
    printed values): 5.5 mM is below the mouse activity threshold, the culture start state is an unloaded cell,
    and a SERCA block gives the S01 order of half-times."""
    p = reg_mouse.defaults()
    tier_r, ref = real_reference(p, 1)
    eq = equilibrate_hours(p, ref, tier_r, glucose_mM=5.5)
    assert scalar(eq.signals["U"]) < 0.9 and scalar(eq.slow.gamma) < -0.05 and scalar(eq.slow.Bp) < 0.9
    control = simulate_hours(p, ref, tier_r, glucose_mM=5.5, hours=24.0, st0=eq, every_h=1.0)
    for name in SIGNALS + DAY_STATES:
        rec = control.records[name][:, 0, 0]
        assert np.max(np.abs(rec - rec[0])) < 5e-4 * max(abs(rec[0]), 1.0), name
    assert scalar(control.at("h", 24.0)) == pytest.approx(p.scalar("slow.h0"), rel=1e-3)
    block = simulate_hours(p, ref, tier_r, glucose_mM=5.5, hours=24.0, st0=eq, stimuli=TG)
    t50 = {name: scalar(block.half_time(name, 24.0)) for name in ("Ep", "x", "A4", "CHOP", "b", "h")}
    assert t50["Ep"] < t50["x"] < t50["A4"] <= t50["CHOP"] < t50["b"] < t50["h"], t50               # S01
    assert scalar(block.fold("U", 24.0)) > 2.0 and scalar(block.fold("CHOP", 24.0)) > 5.0
    assert scalar(block.at("c_er", 1.0)) < 0.05 * scalar(control.at("c_er", 1.0))
    for rec in block.records.values():
        assert np.all(np.isfinite(rec))
