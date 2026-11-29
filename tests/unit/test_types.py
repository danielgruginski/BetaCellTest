"""U0 tests: cross-unit contracts (SPEC 8.3), toy kernel (SPEC 8.4), config, rng and cache."""
from __future__ import annotations

import dataclasses
import importlib
import pickle

import numpy as np
import pandas as pd
import pytest

import betacell
from betacell import cache as cache_mod
from betacell import config as config_mod
from betacell import rng as rng_mod
from betacell.config import (ConfigError, EnsembleConfig, RunConfig, ScreenConfig, config_from_mapping, config_hash,
                             config_to_dict, load_config, run_dir, run_id)
from betacell.engine.toy import (PLANTED_PAIRS, TOY_BRACKET, TOY_BRACKET_IMM, TOY_M0, TOY_M0_IMM, ToyEvaluator,
                                 ToyModel, toy_evaluate, toy_log_mult)
from betacell.types import (CLAMPS, EVAL_FLAG_KEYS, EVAL_STD_KEYS, EVENT_KINDS, FFA_MODES, INC, OP_FASTING, OP_FED,
                            OUTCOME_CLASSES, STANDARD_RECORDS, CellAlg, EnvNow, Environment, EvalResult, Evaluator,
                            Event, FastMods, FastOut, Margin, Reference, SlowState, StepOut, Trajectory, class_nodes)

HANDLES = ("fast.v_GK", "fast.f_ATP", "slow.aox", "slow.q_mph", "slow.f_mis", "slow.fold", "slow.chop", "slow.bim",
           "slow.nrf2", "fast.serca", "num.decoy_1", "num.decoy_2")


def _fields(cls) -> tuple[str, ...]:
    return tuple(f.name for f in dataclasses.fields(cls))


# ---------------------------------------------------------------------------------------------------------------------
# SPEC 8.3: exact names and order
# ---------------------------------------------------------------------------------------------------------------------
def test_namedtuple_contracts_have_the_spec_fields():
    assert FastMods._fields == ("gamma", "m_ox", "s_ER", "C")
    assert FastOut._fields == ("J", "J_raw", "J_m", "o", "PF", "c", "c_er", "GF", "ISR", "Tr", "amp", "eta")
    assert EnvNow._fields == ("S", "FFA", "E")
    assert CellAlg._fields == ("U", "att", "R", "CHOP", "Jsyn", "Bp_inf", "TX", "s_inf", "ROS", "W", "Prime", "h",
                               "rho", "S_id", "gam_inf", "Mh_inf", "tau_Mh", "J_bar", "J_raw_bar", "c_bar")
    assert StepOut._fields[:5] == ("G", "I", "fast", "alg", "Sec11")
    assert StepOut(1, 2, 3, 4, 5).n_fallback is None        # the addition is optional


def test_dataclass_contracts_have_the_spec_fields():
    assert _fields(SlowState) == ("gamma", "C", "Bp", "s_ER", "X", "Mh", "Id", "B", "D_cum", "births", "O", "A1c",
                                  "age")
    assert SlowState.CLASS_FIELDS + SlowState.ROW_FIELDS == _fields(SlowState)
    assert _fields(Reference)[:22] == (
        "kappa_I", "J_th", "K_TJ", "J_set", "T_ref", "GF_ref", "c_ref", "phiCa_ref", "kap", "att_ref", "CHOP_ref",
        "R_ref", "Jsyn_ref", "TX_ref", "ROS_ref", "Sec11_ref", "I_ref", "G_fed_ref", "O_ref", "rho_norm", "z", "w")
    assert Reference.ROW_FIELDS == _fields(Reference)[:19]
    assert _fields(Event) == ("t_years", "kind", "name", "value")
    assert _fields(Environment)[:8] == ("S_target", "ramp_y", "ffa_mode", "FFA", "E", "E_schedule", "events", "age0")
    assert _fields(Trajectory) == ("t_years", "records", "t_dx7", "t_dx11", "final", "flags")
    assert _fields(Margin) == ("M7", "c7", "M11", "c11", "nonmonotone")
    assert _fields(EvalResult) == ("margin", "M_imm", "c_imm", "std", "flags")
    for frozen in (Reference, Event, Environment):
        assert frozen.__dataclass_params__.frozen
    for mutable in (SlowState, Trajectory, Margin, EvalResult):
        assert not mutable.__dataclass_params__.frozen


def test_shared_constants():
    assert (OP_FASTING, OP_FED) == (0, 1)
    assert INC.shape == (2, 1, 1) and INC[OP_FASTING, 0, 0] == 0.0 and INC[OP_FED, 0, 0] == 1.0
    assert not INC.flags.writeable
    assert FFA_MODES == ("off", "const", "obesity")
    assert EVENT_KINDS == ("remove_cells", "set_param", "scale_param")
    assert CLAMPS == ("hazard", "identity", "store", "gamma")
    assert set(OUTCOME_CLASSES) == {"normal", "set_point", "reduced_margin", "secretory_failure", "cell_loss",
                                    "immune_only", "hyperinsulinism"}
    assert len(set(STANDARD_RECORDS)) == len(STANDARD_RECORDS)
    assert {"G_fast", "I_fast", "B", "Id", "C", "Sec11", "h", "rho"} <= set(STANDARD_RECORDS)
    # the evals columns of SPEC 7.9
    assert EVAL_STD_KEYS == ("t_dx7", "t_dx11", "lnF", "F_end", "L_death_30", "L_death_45", "L_death_60", "L_dediff_30",
                             "L_dediff_45", "L_dediff_60", "L_func_30", "L_func_45", "L_func_60", "D_cum",
                             "G_fast_1y", "G_fast_end", "I_fast_1y", "A1c_end", "hypo", "class")
    assert EVAL_FLAG_KEYS == ("clipped", "extrapolated", "nonmonotone", "n_fallback", "invalid")


@pytest.mark.parametrize("K", [1, 3, 7])
def test_class_nodes_are_gauss_hermite(K):
    z, w = class_nodes(K)
    assert z.shape == w.shape == (K,)
    assert w.sum() == pytest.approx(1.0) and np.all(w > 0)
    assert (w * z).sum() == pytest.approx(0.0, abs=1e-12)
    if K > 1:
        assert (w * z ** 2).sum() == pytest.approx(1.0)     # unit variance of the standard normal
    if K >= 3:
        assert (w * z ** 4).sum() == pytest.approx(3.0)     # fourth moment: exact for 3 or more nodes


def test_class_nodes_spec_values():
    z1, w1 = class_nodes(1)
    assert z1.tolist() == [0.0] and w1.tolist() == [1.0]
    z3, w3 = class_nodes(3)
    np.testing.assert_allclose(z3, [-np.sqrt(3), 0.0, np.sqrt(3)])
    np.testing.assert_allclose(w3, [1 / 6, 2 / 3, 1 / 6])
    with pytest.raises(ValueError):
        class_nodes(0)


# ---------------------------------------------------------------------------------------------------------------------
# SlowState, Reference
# ---------------------------------------------------------------------------------------------------------------------
def test_slow_state_reference_and_helpers():
    z, w = class_nodes(3)
    st = SlowState.reference(4, w, B0=[1.0, 0.2, 0.5, 1.0], age0=20.0)
    st.validate()
    assert (st.n, st.k) == (4, 3)
    assert np.all(st.gamma == 0) and np.all(st.D_cum == 0) and np.all(st.births == 0)
    for name in ("C", "Bp", "s_ER", "X", "Mh", "Id"):
        assert np.all(getattr(st, name) == 1.0), name
    np.testing.assert_allclose(st.B.sum(axis=1), [1.0, 0.2, 0.5, 1.0])       # B_k(0) = w_k B0
    np.testing.assert_allclose(st.B[0], w)
    assert st.A1c.shape == (4,) and np.all(np.isnan(st.A1c)) and st.age.tolist() == [20.0] * 4
    # fields are independent arrays
    st.C[0, 0] = 0.5
    assert st.Bp[0, 0] == 1.0 and st.Id[0, 0] == 1.0
    cp = st.copy()
    cp.B[:] = 0.0
    assert st.B.sum() > 0
    sub = st.take([1, 3])
    assert sub.n == 2 and sub.B.sum(axis=1) == pytest.approx([0.2, 1.0])
    sub.age[:] = 99.0
    assert st.age[1] == 20.0
    st.age = st.age.astype(np.float32)
    with pytest.raises(ValueError, match="age"):
        st.validate()
    one = SlowState.reference(2, [1.0])
    assert one.B.shape == (2, 1) and np.all(one.B == 1.0) and np.all(one.O == 0.0)


def test_reference_build_take_repeat_tile():
    ref = Reference.build(n=3, K=3, J_th=0.216, K_TJ=[0.346], kappa_I=[1.0, 2.0, 3.0], rho_norm=1.0, Prime_ref=0.102)
    assert (ref.n, ref.K) == (3, 3)
    assert ref.J_th.shape == (3, 1) and ref.kappa_I[:, 0].tolist() == [1.0, 2.0, 3.0]
    assert ref.rho_norm.shape == (3, 3) and ref.z.shape == (3,) and ref.w.sum() == pytest.approx(1.0)
    assert ref.Prime_ref.shape == (3, 1)
    assert np.all(np.isnan(ref.T_ref)) and ref.T_ref.shape == (3, 1)          # unspecified constants are loud
    with pytest.raises(dataclasses.FrozenInstanceError):
        ref.J_th = None
    with pytest.raises(TypeError, match="unknown Reference fields"):
        Reference.build(n=1, K=1, nonsense=1.0)
    assert ref.take([2, 0]).kappa_I[:, 0].tolist() == [3.0, 1.0]
    assert ref.repeat(2).kappa_I[:, 0].tolist() == [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]
    assert ref.tile(2).kappa_I[:, 0].tolist() == [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
    assert ref.tile(2).rho_norm.shape == (6, 3) and ref.tile(2).Prime_ref.shape == (6, 1)
    bare = Reference.build()
    assert bare.Prime_ref is None and bare.take([0]).Prime_ref is None and (bare.n, bare.K) == (1, 1)


def test_paramset_and_reference_row_operations_stay_aligned(p_human):
    p = p_human.replace({"fast.v_GK": [1.0, 0.7, 0.05]})
    ref = Reference.build(n=3, K=1, kappa_I=[1.0, 2.0, 3.0])
    env = Environment(S_target=[1.0, 2.0, 4.0])
    for op in ("repeat", "tile"):
        pp, rr, ee = getattr(p, op)(4), getattr(ref, op)(4), getattr(env, op)(4)
        assert pp.n == rr.n == ee.n == 12
        np.testing.assert_array_equal(np.round(np.log(pp["fast.v_GK"][:, 0] / 1.0), 6) != 0, rr.kappa_I[:, 0] != 1.0)
        np.testing.assert_array_equal(rr.kappa_I[:, 0], np.log2(ee.S_target) + 1.0)


# ---------------------------------------------------------------------------------------------------------------------
# Event, Environment
# ---------------------------------------------------------------------------------------------------------------------
def test_event_validation():
    ev = Event(t_years=10.0, kind="remove_cells", value=0.5)
    assert ev.name is None and ev == Event.from_mapping({"t_years": 10, "kind": "remove_cells", "value": 0.5})
    clamp = Event(0.0, "scale_param", "fast.gbar_KATP", 0.02)
    assert (clamp.name, clamp.value) == ("fast.gbar_KATP", 0.02)
    with pytest.raises(dataclasses.FrozenInstanceError):
        ev.value = 0.1
    with pytest.raises(ValueError, match="unknown event kind"):
        Event(0.0, "explode", value=1.0)
    with pytest.raises(TypeError, match="keyword"):
        Event(10.0, "remove_cells", 0.5)                    # SPEC 4.5 shorthand: the value must go by keyword
    with pytest.raises(ValueError, match="fraction"):
        Event(0.0, "remove_cells", value=1.5)
    with pytest.raises(ValueError, match="needs a parameter name"):
        Event(0.0, "set_param", value=0.02)
    with pytest.raises(ValueError, match="t_years"):
        Event(-1.0, "remove_cells", value=0.5)
    with pytest.raises(ValueError, match="unknown event keys"):
        Event.from_mapping({"t_years": 0, "kind": "remove_cells", "value": 0.5, "t_hours": 2})


def test_environment_broadcasts_validates_and_is_frozen():
    env = Environment(S_target=2.0 ** np.arange(-1.0, 5.0, 0.5), ramp_y=10.0, ffa_mode="obesity", E=0.0,
                      events=[Event(10.0, "remove_cells", value=0.5)], name="OB")
    assert env.n == 12 and env.S_target.shape == env.FFA.shape == env.E.shape == (12,)
    assert env.S_target.dtype == np.float64 and not env.S_target.flags.writeable
    assert isinstance(env.events, tuple) and env.age0 == 20.0 and env.horizon_y is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        env.ramp_y = 1.0
    one = Environment(S_target=1.0)
    assert one.n == 1 and one.ffa_mode == "off" and one.E_schedule == () and one.events == ()
    sub = env.take([4, 0])
    assert sub.n == 2 and sub.S_target.tolist() == [2.0, 0.5] and sub.ffa_mode == "obesity" and sub.events == env.events
    assert env.repeat(2).n == 24 and env.tile(2).S_target[12] == 0.5
    sched = Environment(S_target=1.0, E=0.0, E_schedule=[(5, 0.2), (10, 0.4)])
    assert sched.E_schedule == ((5.0, 0.2), (10.0, 0.4))
    changed = one.with_changes(S_target=[1.0, 2.0], ffa_mode="const", FFA=0.5)
    assert changed.n == 2 and changed.FFA.tolist() == [0.5, 0.5] and one.n == 1
    for kwargs, message in (
        ({"S_target": 1.0, "ffa_mode": "sometimes"}, "ffa_mode"),
        ({"S_target": [1.0, 2.0], "E": [0.0, 0.1, 0.2]}, "broadcast"),
        ({"S_target": 0.0}, "positive"),
        ({"S_target": float("nan")}, "finite"),
        ({"S_target": 1.0, "E_schedule": [(10, 0.4), (5, 0.2)]}, "ascending"),
        ({"S_target": 1.0, "events": [{"t_years": 0}]}, "Event objects"),
        ({"S_target": 1.0, "ramp_y": 0.0}, "ramp_y"),
    ):
        with pytest.raises((ValueError, TypeError), match=message):
            Environment(**kwargs)


# ---------------------------------------------------------------------------------------------------------------------
# Margin, EvalResult, Trajectory
# ---------------------------------------------------------------------------------------------------------------------
def _result(n: int, offset: float = 0.0) -> EvalResult:
    x = np.arange(n, dtype=float) + offset
    margin = Margin(M7=x, c7=np.zeros(n, np.int8), M11=x + 1, c11=np.ones(n, np.int8), nonmonotone=np.zeros(n, bool))
    return EvalResult(margin=margin, M_imm=-x, c_imm=np.zeros(n, np.int8),
                      std={"t_dx11": x * 2, "class": np.array(["normal"] * n)},
                      flags={"clipped": x > 1, "n_fallback": np.zeros(n, np.int64)})


def test_eval_result_take_concat_to_frame():
    a, b = _result(3), _result(2, offset=10.0)
    assert a.n == 3 and a.margin.n == 3
    t = a.take([2, 2, 0])
    assert t.margin.M11.tolist() == [3.0, 3.0, 1.0] and t.std["t_dx11"].tolist() == [4.0, 4.0, 0.0]
    assert t.flags["clipped"].tolist() == [True, True, False] and t.M_imm.tolist() == [-2.0, -2.0, 0.0]
    cat = EvalResult.concat([a, b])
    assert cat.n == 5 and cat.margin.M7.tolist() == [0.0, 1.0, 2.0, 10.0, 11.0]
    assert cat.margin.c11.dtype == np.int8 and cat.std["class"].shape == (5,)
    frame = cat.to_frame([f"g{i}" for i in range(5)])
    assert isinstance(frame, pd.DataFrame) and len(frame) == 5
    assert list(frame.columns) == ["genotype_id", "M7", "c7", "M11", "c11", "M_imm", "c_imm", "t_dx11", "class",
                                   "clipped", "nonmonotone", "n_fallback"]
    assert frame["genotype_id"].tolist() == ["g0", "g1", "g2", "g3", "g4"] and frame["M11"].tolist()[3] == 11.0
    with pytest.raises(ValueError, match="ids"):
        cat.to_frame(["only one"])
    with pytest.raises(ValueError, match="different std"):
        EvalResult.concat([a, dataclasses.replace(b, std={})])
    with pytest.raises(ValueError):
        EvalResult.concat([])


def test_trajectory_holds_records_and_final_state():
    st = SlowState.reference(2, [1.0])
    traj = Trajectory(t_years=np.array([1.0, 2.0]), records={"G_fast": np.full((2, 2), 5.0)},
                      t_dx7=np.array([np.nan, 9.12]), t_dx11=np.full(2, np.nan), final=st)
    assert traj.flags == {} and traj.records["G_fast"].shape == (2, 2) and traj.final is st


# ---------------------------------------------------------------------------------------------------------------------
# toy kernel (SPEC 8.4: toy_evaluate; develops N13, C01, C02)
# ---------------------------------------------------------------------------------------------------------------------
def _eps(M_ab, M_a, M_b, M_wt):
    return M_ab - M_a - M_b + M_wt


def _rows(names, changes):
    """Log-multiplier rows: one dict {name: x} per row."""
    x = np.zeros((len(changes), len(names)))
    for i, change in enumerate(changes):
        for name, value in change.items():
            x[i, names.index(name)] = value
    return x


def test_toy_evaluate_returns_a_complete_eval_result():
    x = np.zeros((4, len(HANDLES)))
    x[1, 0] = np.log(0.7)
    x[2, 2] = np.log(0.7)
    x[3, :] = -1.5
    res = toy_evaluate(x, HANDLES)
    assert isinstance(res, EvalResult) and isinstance(res.margin, Margin) and res.n == 4
    assert tuple(res.std) == EVAL_STD_KEYS and tuple(res.flags) == EVAL_FLAG_KEYS
    for name in ("M7", "M11"):
        arr = getattr(res.margin, name)
        assert arr.shape == (4,) and arr.dtype == np.float64
        assert np.all((arr >= TOY_BRACKET[0]) & (arr <= TOY_BRACKET[1]))
    assert res.margin.c7.dtype == res.margin.c11.dtype == res.c_imm.dtype == np.int8
    assert res.margin.nonmonotone.dtype == bool and res.M_imm.shape == (4,)
    for key in EVAL_STD_KEYS:
        assert res.std[key].shape == (4,), key
    assert set(res.std["class"]) <= set(OUTCOME_CLASSES) and res.std["hypo"].dtype == bool
    assert not res.flags["invalid"].any() and not res.flags["clipped"].any()
    # wild type: exactly the reference margins, no event
    assert res.margin.M11[0] == TOY_M0 and res.margin.M7[0] == TOY_M0 and res.M_imm[0] == TOY_M0_IMM
    assert res.margin.c11[0] == 0 and np.isnan(res.std["t_dx11"][0]) and res.std["lnF"][0] == 0.0
    assert res.std["class"][0] == "normal"
    frame = res.to_frame(["wt", "a", "b", "all"])
    assert set(EVAL_STD_KEYS) <= set(frame.columns) and set(EVAL_FLAG_KEYS) <= set(frame.columns)
    # a single row may be passed as a vector
    assert toy_evaluate(x[1], HANDLES).margin.M11[0] == res.margin.M11[1]
    with pytest.raises(ValueError, match="shape"):
        toy_evaluate(np.zeros((2, 3)), HANDLES)
    with pytest.raises(ValueError, match="differ"):
        toy_evaluate(x, HANDLES, model=ToyModel.additive(HANDLES[:-1]))


def test_toy_recovers_planted_pair_epistasis_exactly():
    """N13 on the toy kernel: eps_M = M_ab - M_a - M_b + M_wt equals beta_ab x_a x_b for every pair."""
    names = HANDLES[:10]
    model = ToyModel.default(names)
    planted = model.planted_pairs()
    assert planted[("slow.aox", "slow.q_mph")] == PLANTED_PAIRS[("slow.aox", "slow.q_mph")] == -6.0
    assert model.beta("slow.q_mph", "slow.aox") == -6.0 and model.beta("fast.v_GK", "slow.bim") == 0.0
    assert len(planted) >= 4
    xa, xb = np.log(0.9), np.log(0.85)                       # small enough that no margin leaves the bracket
    wt = toy_evaluate(_rows(names, [{}]), names)
    checked_nonzero = 0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            res = toy_evaluate(_rows(names, [{a: xa}, {b: xb}, {a: xa, b: xb}]), names)
            assert not res.margin.c11.any() and not res.margin.c7.any(), (a, b)
            for M, M0 in ((res.margin.M11, wt.margin.M11[0]), (res.margin.M7, wt.margin.M7[0]),
                          (res.M_imm, wt.M_imm[0])):
                assert _eps(M[2], M[0], M[1], M0) == pytest.approx(model.beta(a, b) * xa * xb, abs=1e-12), (a, b)
            checked_nonzero += model.beta(a, b) != 0.0
    assert checked_nonzero == len(planted)


def test_toy_additive_model_has_zero_epistasis_and_custom_models_are_exact():
    names = HANDLES[:6]
    additive = ToyModel.additive(names)
    assert additive.pairs == () and additive.triples == ()
    x = _rows(names, [{}, {names[0]: -0.3}, {names[1]: -0.2}, {names[0]: -0.3, names[1]: -0.2}])
    M = toy_evaluate(x, names, model=additive).margin.M11
    assert _eps(M[3], M[1], M[2], M[0]) == pytest.approx(0.0, abs=1e-14)
    assert M[1] != M[0] and M[2] != M[0]                      # the singles do have effects
    custom = ToyModel.planted(names, pairs={(names[1], names[0]): -2.0}, triples={(names[0], names[1], names[2]): 5.0},
                              linear={names[0]: 1.0, names[2]: -0.5})
    assert custom.beta(names[0], names[1]) == -2.0 and custom.tau(names[2], names[0], names[1]) == 5.0
    M = toy_evaluate(_rows(names, [{names[0]: 0.5, names[1]: 0.5}]), names, model=custom).margin.M11
    assert M[0] == pytest.approx(TOY_M0 + 0.5 - 2.0 * 0.25)   # hand-computed
    with pytest.raises(ValueError, match="distinct"):
        ToyModel.planted(names, pairs={(names[0], names[0]): 1.0})


def test_toy_trigenic_term_is_recovered():
    """tau_abc = M_abc - M_ab - M_ac - M_bc + M_a + M_b + M_c - M_wt (SPEC 7.6) equals the planted third-order term."""
    names = HANDLES[:5]
    a, b, c = names[0], names[2], names[4]
    model = ToyModel.planted(names, pairs={(a, b): 1.5, (b, c): -0.7}, triples={(a, b, c): 2.0},
                             linear={a: 0.4, b: -0.3, c: 0.2})
    xa, xb, xc = 0.3, -0.4, 0.5
    changes = [{}, {a: xa}, {b: xb}, {c: xc}, {a: xa, b: xb}, {a: xa, c: xc}, {b: xb, c: xc}, {a: xa, b: xb, c: xc}]
    M = toy_evaluate(_rows(names, changes), names, model=model).margin.M11
    tau = M[7] - M[4] - M[5] - M[6] + M[1] + M[2] + M[3] - M[0]
    assert tau == pytest.approx(2.0 * xa * xb * xc, abs=1e-12)
    assert _eps(M[4], M[1], M[2], M[0]) == pytest.approx(1.5 * xa * xb, abs=1e-12)
    assert _eps(M[5], M[1], M[3], M[0]) == pytest.approx(0.0, abs=1e-12)


def test_toy_censoring_and_failure_at_the_standard_environment():
    names = HANDLES[:3]
    model = ToyModel.planted(names, linear={names[0]: 1.0})
    x = _rows(names, [{names[0]: -4.0}, {names[0]: 3.0}, {names[0]: -2.0}, {}])
    res = toy_evaluate(x, names, model=model)
    assert res.margin.M11.tolist() == [TOY_BRACKET[0], TOY_BRACKET[1], pytest.approx(0.23), TOY_M0]
    assert res.margin.c11.tolist() == [-1, 1, 0, 0] and res.margin.c7.tolist() == [-1, 1, 0, 0]
    assert res.M_imm[0] == TOY_BRACKET_IMM[0] and res.c_imm.tolist() == [-1, 0, -1, 0]
    # below the STD level (log2 S = 1) the genotype fails at STD: finite event time, lost functional mass
    assert np.isfinite(res.std["t_dx11"][[0, 2]]).all() and np.isnan(res.std["t_dx11"][[1, 3]]).all()
    assert res.std["lnF"][0] < res.std["lnF"][2] < 0.0 <= res.std["lnF"][3]
    assert res.std["class"][0] == "cell_loss" and res.std["class"][3] == "normal"
    assert res.std["L_death_60"][0] > res.std["L_death_30"][0] > 0.0 == res.std["L_death_60"][3]


def test_toy_controls_sham_and_decoy_loci_have_no_effect():
    """C01 / C02 on the toy kernel: sham rows equal the wild type exactly; decoy handles change nothing."""
    x = np.zeros((3, len(HANDLES)))
    x[1, HANDLES.index("num.decoy_1")] = np.log(0.5)
    x[2, HANDLES.index("num.decoy_2")] = np.log(2.0)
    x[2, HANDLES.index("num.decoy_1")] = -1.0
    res = toy_evaluate(x, HANDLES)
    for arr in (res.margin.M7, res.margin.M11, res.M_imm, res.std["lnF"]):
        assert arr[0] == arr[1] == arr[2]
    # a decoy next to a real locus leaves the real locus's result bitwise unchanged
    real = _rows(list(HANDLES), [{"slow.aox": -0.3}, {"slow.aox": -0.3, "num.decoy_1": -0.7}])
    out = toy_evaluate(real, HANDLES)
    assert out.margin.M11[0] == out.margin.M11[1] and out.margin.M7[0] == out.margin.M7[1]


def test_toy_is_batch_independent_bitwise(rng):
    """N07 for the toy kernel: a row is identical alone, in a batch of 7 and in a batch of 2000."""
    names = HANDLES
    x = rng.normal(0.0, 0.4, size=(2000, len(names)))
    x[rng.random(x.shape) < 0.7] = 0.0
    full = toy_evaluate(x, names)
    seven = toy_evaluate(x[:7], names)
    for i in (0, 3, 6):
        alone = toy_evaluate(x[i:i + 1], names)
        for get in (lambda r: r.margin.M7, lambda r: r.margin.M11, lambda r: r.M_imm, lambda r: r.std["lnF"],
                    lambda r: r.std["t_dx11"], lambda r: r.std["G_fast_end"]):
            np.testing.assert_array_equal(get(alone)[0], get(seven)[i])
            np.testing.assert_array_equal(get(alone)[0], get(full)[i])
        assert alone.std["class"][0] == full.std["class"][i]
    shuffled = rng.permutation(2000)
    np.testing.assert_array_equal(toy_evaluate(x[shuffled], names).margin.M11, full.margin.M11[shuffled])


def test_toy_default_model_depends_on_names_not_on_their_order():
    names = HANDLES[:8]
    perm = tuple(reversed(names))
    m1, m2 = ToyModel.default(names), ToyModel.default(perm)
    assert m1.planted_pairs().keys() != set() and ToyModel.default(names) is m1          # cached
    for a in names:
        assert m1.linear["M11"][names.index(a)] == m2.linear["M11"][perm.index(a)]
        for b in names:
            if a != b:
                assert m1.beta(a, b) == m2.beta(a, b)
    sub = ToyModel.default(names[:4])                        # a sub-panel keeps the same coefficients
    assert sub.beta(names[0], names[3]) == m1.beta(names[0], names[3])


def test_toy_immune_mask():
    x = np.zeros((3, len(HANDLES)))
    res = toy_evaluate(x, HANDLES, immune=np.array([True, False, True]))
    assert res.M_imm[0] == TOY_M0_IMM and np.isnan(res.M_imm[1]) and res.c_imm.tolist() == [0, 0, 0]
    assert np.isnan(toy_evaluate(x, HANDLES, immune=False).M_imm).all()


def test_toy_evaluator_implements_the_evaluator_protocol(p_human):
    reg = p_human.registry
    ev = ToyEvaluator()
    assert isinstance(ev, Evaluator)
    p = p_human.replace({"fast.v_GK": [1.0, 0.7, 1.0, 0.7], "slow.chop": [1.0, 1.0, 0.0, 1.0],
                         "fast.gi_tone": [0.0, 0.0, 0.05, 0.0], "num.decoy_3": [1.0, 1.0, 1.0, 2.0]})
    names = reg.gene_handles()
    x = toy_log_mult(p)
    assert x.shape == (4, len(names))
    assert x[0].tolist() == [0.0] * len(names)               # reference genotype -> all zeros
    assert x[1, names.index("fast.v_GK")] == pytest.approx(np.log(0.7))
    assert x[2, names.index("slow.chop")] == pytest.approx(np.log(1e-3))     # a handle set to 0
    assert x[2, names.index("fast.gi_tone")] == pytest.approx(0.05)          # additive handle: the shift itself
    res = ev(p, immune=np.array([True, True, False, False]))
    assert res.n == 4 and res.margin.M11[0] == TOY_M0 and res.margin.M11[1] != TOY_M0
    assert np.isnan(res.M_imm[2:]).all() and np.isfinite(res.M_imm[:2]).all()
    assert np.isnan(ev(p).M_imm).all()                       # default of the protocol: no immune ladder
    # rows with equal parameter vectors (equal row keys) give equal results: deduplication is safe
    q = p.take([1, 1, 3])
    out = ev(q)
    assert q.row_keys()[0] == q.row_keys()[1] and out.margin.M11[0] == out.margin.M11[1]
    assert out.margin.M11[2] == out.margin.M11[0]            # the decoy in row 3 changes nothing
    # restricted to named handles; picklable for worker processes
    small = ToyEvaluator(names=("fast.v_GK", "slow.chop"))
    clone = pickle.loads(pickle.dumps(small))
    np.testing.assert_array_equal(clone(p).margin.M11, small(p).margin.M11)
    with pytest.raises(ValueError, match="differ"):
        ToyEvaluator(names=("fast.v_GK",), model=ToyModel.additive(("slow.chop",)))


# ---------------------------------------------------------------------------------------------------------------------
# package surface
# ---------------------------------------------------------------------------------------------------------------------
def test_subpackages_import():
    for name in ("fast", "slow", "organism", "engine", "genes", "screen", "validation", "calibration", "report"):
        assert importlib.import_module(f"betacell.{name}").__doc__


def test_public_api_is_resolved_lazily():
    assert betacell.toy_evaluate is toy_evaluate
    assert betacell.ParamRegistry is betacell.params.ParamRegistry and betacell.SlowState is SlowState
    assert betacell.__version__ and "tier_r" in dir(betacell) and "simulate" in betacell.__all__
    with pytest.raises(AttributeError):
        betacell.no_such_function
    for name in betacell._LAZY:                              # built: a callable; not built yet: AttributeError
        try:
            assert callable(getattr(betacell, name)), name
        except ImportError:                                  # the module exists but one of its imports does not yet
            continue
        except AttributeError as err:
            assert "not built yet" in str(err), name


# ---------------------------------------------------------------------------------------------------------------------
# config (SPEC 8.5)
# ---------------------------------------------------------------------------------------------------------------------
def test_config_defaults_are_the_spec_values():
    cfg = ScreenConfig()
    assert cfg.run == RunConfig() and cfg.ensemble == EnsembleConfig()
    assert (cfg.run.profile, cfg.run.seed, cfg.run.K, cfg.run.dt) == ("human", 0, None, None)
    assert cfg.ensemble.n_members == 64 and (cfg.ensemble.m11_wt_lo, cfg.ensemble.m11_wt_hi) == (1.5, 4.0)
    assert (cfg.K_nominal, cfg.K_ensemble) == (1, 3) and cfg.panel == "core" and cfg.stages == ("N",)
    assert (cfg.tau, cfg.relevance) == (0.15, 0.25) and cfg.stage_e_eps == 0.1 and cfg.stage_e_random_frac == 0.10
    assert (cfg.p_robust, cfg.class_agreement, cfg.max_censored_frac) == (0.8, 0.8, 0.2)
    assert (cfg.beam_width, cfg.beam_max_order, cfg.n_permutations, cfg.top_hits) == (2000, 6, 200, 50)
    assert cfg.map_levels == (0.7, 1.4) and cfg.triple_random_frac == 0.02 and cfg.overcoupling_frac == 0.05
    assert (cfg.K_confirm, cfg.confirm_dt_factor, cfg.confirm_extra_rounds, cfg.dose_response_points) == (7, 0.5, 2, 9)
    assert (cfg.ensemble.morris_r, cfg.ensemble.sobol_top) == (20, 15)
    assert config_from_mapping({}) == cfg
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.panel = "extended"


def test_config_loads_from_toml_and_round_trips(tmp_path):
    path = tmp_path / "smoke.toml"
    path.write_text(
        '[run]\nname = "smoke"\nprofile = "mouse"\nseed = 7\ndt = 0.5\nparams = {"slow.K_P" = 4, "fast.kappa" = 16.0}\n'
        '[ensemble]\nn_members = 8\nhard_tests = ["O01", "S10"]\n'
        '[screen]\nkernel = "toy"\nloci = ["GCK_lof", "WFS1_lof"]\nstages = ["N", "E"]\nmap_levels = [0.5, 2]\n'
        'workers = 4\n', encoding="utf-8")
    cfg = load_config(path)
    assert cfg.run.name == "smoke" and cfg.run.profile == "mouse" and cfg.run.seed == 7 and cfg.run.dt == 0.5
    assert cfg.run.params == (("fast.kappa", 16.0), ("slow.K_P", 4.0))       # sorted, numbers as float
    assert cfg.ensemble.n_members == 8 and cfg.ensemble.hard_tests == ("O01", "S10")
    assert cfg.kernel == "toy" and cfg.loci == ("GCK_lof", "WFS1_lof") and cfg.stages == ("N", "E")
    assert cfg.map_levels == (0.5, 2.0) and cfg.workers == 4
    as_dict = config_to_dict(cfg)
    assert as_dict["screen"]["loci"] == ["GCK_lof", "WFS1_lof"] and as_dict["run"]["params"][1] == ["slow.K_P", 4.0]
    assert config_from_mapping(as_dict) == cfg
    assert run_id(cfg) == f"{config_hash(cfg)[:12]}-smoke" and run_dir(cfg).name == run_id(cfg)
    assert run_dir(cfg).parent.name == "runs"
    bad = tmp_path / "bad.toml"
    bad.write_text("[run\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_config_hash_ignores_execution_only_fields():
    base = config_from_mapping({"run": {"seed": 1}})
    same = config_from_mapping({"run": {"seed": 1, "out_dir": "/elsewhere"}, "screen": {"workers": 1}})
    other = config_from_mapping({"run": {"seed": 2}})
    assert len(config_hash(base)) == 64 and config_hash(base) == config_hash(same) != config_hash(other)
    assert config_hash(config_from_mapping({"screen": {"tau": 0.2}})) != config_hash(ScreenConfig())
    assert config_hash(config_from_mapping({"ensemble": {"n_members": 8}})) != config_hash(ScreenConfig())


@pytest.mark.parametrize("data, message", [
    ({"runs": {}}, "unknown tables"),
    ({"run": {"colour": 1}}, "unknown keys"),
    ({"screen": {"run": {}}}, "unknown keys"),
    ({"run": {"profile": "rat"}}, "profile"),
    ({"run": {"seed": 1.5}}, "integer"),
    ({"run": {"seed": True}}, "integer"),
    ({"run": {"calibrated": 1}}, "true or false"),
    ({"run": {"name": "a b"}}, "name"),
    ({"run": {"dt": -1.0}}, "positive"),
    ({"run": {"params": [["slow.K_P", 1.0], ["slow.K_P", 2.0]]}}, "twice"),
    ({"run": []}, "must be a table"),
    ({"ensemble": {"n_members": 0}}, "positive"),
    ({"ensemble": {"m11_wt_lo": 5.0}}, "m11_wt_lo"),
    ({"screen": {"kernel": "magic"}}, "kernel"),
    ({"screen": {"stages": ["N", "Z"]}}, "stages"),
    ({"screen": {"stages": []}}, "stages"),
    ({"screen": {"immune": "maybe"}}, "immune"),
    ({"screen": {"p_robust": 1.5}}, "p_robust"),
    ({"screen": {"map_levels": [0.7]}}, "expected 2 items"),
    ({"screen": {"loci": "GCK_lof"}}, "expected a list"),
    ({"screen": {"panel": 3}}, "expected a string"),
    ({"screen": {"tau": "big"}}, "expected a number"),
])
def test_config_rejects_bad_input(data, message):
    with pytest.raises(ConfigError, match=message):
        config_from_mapping(data)


def test_config_constants():
    assert config_mod.STAGES == ("N", "E", "T", "B") and config_mod.KERNELS == ("engine", "toy")
    assert config_mod.IMMUNE_MODES == ("auto", "all", "none")


# ---------------------------------------------------------------------------------------------------------------------
# rng (SPEC 7.5)
# ---------------------------------------------------------------------------------------------------------------------
def test_named_streams_are_deterministic_and_independent():
    assert rng_mod.STREAMS == ("background", "effects", "permutation", "sample")
    a = rng_mod.generator(11, "background").standard_normal(5)
    np.testing.assert_array_equal(a, rng_mod.generator(11, "background").standard_normal(5))
    draws = {
        "name": rng_mod.generator(11, "effects").standard_normal(5),
        "seed": rng_mod.generator(12, "background").standard_normal(5),
        "index": rng_mod.generator(11, "background", 0).standard_normal(5),
        "index2": rng_mod.generator(11, "background", 1).standard_normal(5),
        "nested": rng_mod.generator(11, "background", 0, 1).standard_normal(5),
    }
    seen = [a] + list(draws.values())
    for i in range(len(seen)):
        for j in range(i + 1, len(seen)):
            assert not np.allclose(seen[i], seen[j])
    # the order in which streams are created does not matter (no hidden spawn counter)
    np.testing.assert_array_equal(rng_mod.generator(11, "effects").standard_normal(5), draws["name"])
    assert rng_mod.seed_sequence(11, "sample", 3).spawn_key == (3,)
    s = rng_mod.sobol_seed(11, "background")
    assert isinstance(s, int) and 0 <= s < 2 ** 63 and s == rng_mod.sobol_seed(11, "background")
    assert s != rng_mod.sobol_seed(11, "effects")
    for bad in ((-1, "x"), (1, ""), (1, "x", -2)):
        with pytest.raises(ValueError):
            rng_mod.seed_sequence(*bad)


def test_sobol_seed_drives_scipy_qmc():
    from scipy.stats import qmc

    pts = qmc.Sobol(d=3, scramble=True, seed=rng_mod.sobol_seed(5, "background")).random(8)
    again = qmc.Sobol(d=3, scramble=True, seed=rng_mod.sobol_seed(5, "background")).random(8)
    np.testing.assert_array_equal(pts, again)


# ---------------------------------------------------------------------------------------------------------------------
# cache
# ---------------------------------------------------------------------------------------------------------------------
def test_cache_key_is_canonical():
    arr = np.arange(6.0).reshape(2, 3)
    k1 = cache_mod.cache_key("v1", "human", {"b": 2, "a": 1.5}, [1, 2], arr)
    assert len(k1) == 64 and k1 == cache_mod.cache_key("v1", "human", {"a": 1.5, "b": 2}, (1, 2), arr.copy())
    assert k1 != cache_mod.cache_key("v1", "human", {"a": 1.5, "b": 2}, [2, 1], arr)
    assert k1 != cache_mod.cache_key("v1", "human", {"a": 1.5, "b": 2}, [1, 2], arr.T.copy())
    assert k1 != cache_mod.cache_key("v1", "human", {"a": 1.5, "b": 2}, [1, 2], arr.astype(np.float32))
    assert cache_mod.cache_key(1) != cache_mod.cache_key(True) != cache_mod.cache_key("1")
    assert cache_mod.cache_key(np.float64(2.5)) == cache_mod.cache_key(2.5)
    with pytest.raises(TypeError):
        cache_mod.cache_key(object())


def test_npz_cache_round_trip_and_atomic_write(tmp_path, monkeypatch):
    cache = cache_mod.NpzCache(tmp_path / "c")
    key = cache_mod.cache_key("tierF", 11.0)
    assert key not in cache and cache.get(key) is None
    calls = []

    def compute():
        calls.append(1)
        return {"t_ms": np.linspace(0, 1, 5), "PF": 0.3034, "names": np.array(["V", "n"])}

    first = cache.get_or_compute(key, compute)
    second = cache.get_or_compute(key, compute)
    assert len(calls) == 1 and key in cache
    np.testing.assert_array_equal(first["t_ms"], np.linspace(0, 1, 5))
    assert float(second["PF"]) == 0.3034 and second["names"].tolist() == ["V", "n"]
    assert set(first) == set(second) == {"t_ms", "PF", "names"}
    assert cache.path(key).parent.name == key[:2]
    assert not list((tmp_path / "c").rglob("*.tmp"))        # written to *.tmp, then renamed
    with pytest.raises(ValueError):
        cache.path("../evil")
    assert cache.clear() == 1 and key not in cache
    monkeypatch.setenv("BETACELL_CACHE", str(tmp_path / "env"))
    assert cache_mod.NpzCache().root == tmp_path / "env" == cache_mod.default_cache_dir()
    monkeypatch.delenv("BETACELL_CACHE")
    assert cache_mod.default_cache_dir().name == "betacell"
