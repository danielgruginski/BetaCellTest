"""Hours mode: the slow layer as an ODE system for in-vitro protocols of 0-96 h (SPEC 4.3.6).

Medium glucose is fixed and there is no organism loop: one operating point (``inc = 0``) that lasts all day. The
six signalling variables that days mode holds at quasi-steady state become dynamic, together with the burden::

    dU/dt    = [S_tr att + S_x - kap Phi U] / tau_U_h ,   att = 1/(1 + Ep/K_att)
    dEp/dt   = (perk U - Ep) / tau_E_h                                   eIF2a-P
    dA4/dt   = (Ep - A4) / tau_A4_h                                      ATF4
    dCHOP/dt = (chop hill((1 - a_6) A4 + a_6 a6sig U, K_c, n_c) - CHOP) / tau_CHOP_h
    dx/dt    = (A(U) - x) / tau_x_h                                      XBP1s-like activation
    db/dt    = (bip [1 + beta_B ind (x - A(1))] - b) / tau_b_h           BiP message
    dBp/dt   = (b - Bp) / (24 tau_B)
    dR/dt    = (ire1 hill(U, K_R, 4) - R) / tau_R_h                      IRE1 hyperactivation
    dPeff/dt = (Prime - Peff) / tau_P_h ;   h = lambda_vitro [h0 + exec h_max hill(Peff, K_P,k, n_P)]

All other slow states (``s_ER, X, Mh, C, Id, gamma``, ``O`` if the IAPP module is on, and the cell number with its
bookkeeping) keep their day-scale equations (S6), (S8)-(S12), (S15)-(S17) with time converted to hours. The
per-point quantities replace the daily means of days mode: ``CHOPbar -> CHOP``, ``Rbar -> R``, ``Ubar -> U``,
``attbar -> 1/(1 + Ep/K_att)``, ``Jbar -> J``, ``cbar -> c``, ``W = GF/GF_ref``. The right-hand side is built from
the same equation functions as days mode (:mod:`~betacell.slow.er`, :mod:`~betacell.slow.redox_mito`,
:mod:`~betacell.slow.fate`), so with the day-scale states frozen its steady state IS the days-mode closed form
(test N05). There is no immune killing term in culture; cytokines act through priming, SERCA, ROS and identity.

Start state (SPEC 4.3.6, rule of the validation run): the hours-mode fixed point at the protocol's baseline
glucose with all states dynamic and the hazard switched off, reached by integrating ``num.hours_init_d`` (200)
days from the reference state (:func:`equilibrate_hours`). At 5.5 mM this is not the reference individual.

Time unit: hours for ``t`` and the ``_h`` constants; day-scale rates and the hazard ``h`` are per day and are
divided by 24 inside the right-hand side. Integrator: ``scipy.integrate.solve_ivp(method="LSODA")`` with
``num.hours_rtol`` / ``num.hours_atol`` (1e-6 / 1e-9), one independent integration per row, so a row never
depends on its batch. Intended for one cell or a small batch (0.05-0.2 s per 96 h protocol and row).

The fast map is INJECTED: ``fast_fn(G, p, mods, inc, ref) -> FastOut`` has the signature of
``betacell.fast.reduced.tier_r``. This module imports nothing from the fast or organism layers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import solve_ivp

from ..params import ParamSet
from ..types import EnvNow, Event, FastMods, FastOut, Reference, SlowState
from ..units import D_PER_Y, H_PER_DAY
from . import er, fate, redox_mito

__all__ = [
    "FastFn", "SIGNALS", "DAY_STATES", "NUMBER_STATES", "STATE_NAMES", "DERIVED_NAMES",
    "Stimulus", "HoursState", "HoursTrajectory",
    "quasi_steady_signals", "equilibrate_hours", "simulate_hours",
]

#: Injected fast map with the signature of ``tier_r``: ``(G, p, mods, inc, ref) -> FastOut`` with fields ``(N, K)``.
FastFn = Callable[[np.ndarray, ParamSet, FastMods, float, Reference], FastOut]

#: Dynamic signalling variables of hours mode: burden, eIF2a-P, ATF4, CHOP, XBP1s-like activation, BiP message,
#: IRE1 hyperactivation, lagged priming.
SIGNALS: tuple[str, ...] = ("U", "Ep", "A4", "CHOP", "x", "b", "R", "Peff")
#: Day-scale slow states (fields of :class:`~betacell.types.SlowState`).
DAY_STATES: tuple[str, ...] = ("Bp", "s_ER", "X", "Mh", "C", "Id", "gamma", "O")
#: Cell number with its bookkeeping (S17) and the cumulative hazard ``H = integral of h dt``.
NUMBER_STATES: tuple[str, ...] = ("B", "D_cum", "births", "H")
#: Order of the ODE state vector (per class).
STATE_NAMES: tuple[str, ...] = SIGNALS + DAY_STATES + NUMBER_STATES
#: Recorded algebraic quantities: hazard and replication per day, instantaneous priming, attenuation, yield,
#: TXNIP, ROS, workload, identity stress, fast read-outs, and the dead fraction ``1 - exp(-H)``.
DERIVED_NAMES: tuple[str, ...] = ("h", "rho", "Prime", "att", "Jsyn", "TX", "ROS", "W", "S_id",
                                  "PF", "c", "c_er", "J", "GF", "ISR", "dead_frac")

_INC_CULTURE = 0.0      # no incretin in culture (SPEC 4.3.6: one operating point, inc = 0)
_TIME_MATCH = 1e-9      # output-grid points closer than this fraction of the interval to a segment boundary merge


# ---------------------------------------------------------------------------------------------------------------------
# data classes
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Stimulus:
    """A protocol event at ``t_hours`` after the start of an hours-mode protocol.

    Same kinds as :class:`~betacell.types.Event`: ``set_param`` / ``scale_param`` (drug clamps on parameter
    ``name``, e.g. thapsigargin ``fast.serca = 0.02``; applied from ``t_hours`` on) and ``remove_cells``
    (``B *= 1 - value``). ``data/environments.toml`` writes hours-mode stimuli as ``{t_hours, kind, name, value}``.
    """

    t_hours: float
    kind: str
    name: str | None = None
    value: float = 0.0

    def __post_init__(self) -> None:
        if not float(self.t_hours) >= 0.0:
            raise ValueError("Stimulus.t_hours must be >= 0")
        Event(t_years=0.0, kind=self.kind, name=self.name, value=float(self.value))    # validates kind/name/value

    @classmethod
    def coerce(cls, item: Any) -> "Stimulus":
        """Stimulus from a :class:`Stimulus`, an :class:`~betacell.types.Event` (``t_years`` is converted to
        hours) or a mapping ``{t_hours, kind, name?, value}``."""
        if isinstance(item, cls):
            return item
        if isinstance(item, Event):
            return cls(float(item.t_years) * D_PER_Y * H_PER_DAY, item.kind, item.name, float(item.value))
        if isinstance(item, Mapping):
            extra = set(item) - {"t_hours", "kind", "name", "value"}
            if extra:
                raise ValueError(f"unknown stimulus keys {sorted(extra)}")
            return cls(float(item["t_hours"]), item["kind"], item.get("name"), float(item.get("value", 0.0)))
        raise TypeError(f"cannot read a stimulus from {type(item).__name__}")


@dataclass
class HoursState:
    """Complete state of hours mode: the day-scale :class:`~betacell.types.SlowState` plus the signalling
    variables ``signals[name]`` for the names of :data:`SIGNALS`, each ``(N, K)``."""

    slow: SlowState
    signals: dict[str, np.ndarray]

    def copy(self) -> "HoursState":
        return HoursState(slow=self.slow.copy(), signals={k: np.array(v) for k, v in self.signals.items()})


@dataclass
class HoursTrajectory:
    """Result of :func:`simulate_hours`.

    ``records[name]`` is ``(T, N, K)`` at the times ``t_hours`` ``(T,)`` for every name of :data:`STATE_NAMES`
    and :data:`DERIVED_NAMES` (``h`` and ``rho`` per day; ``dead_frac`` = probability that a cell alive at t = 0
    has died). A stimulus time is recorded with the post-stimulus parameters. ``start`` and ``end`` are the full
    states at the first and last time; ``nfev`` counts right-hand-side calls per row.
    """

    t_hours: np.ndarray
    records: dict[str, np.ndarray]
    start: HoursState
    end: HoursState
    glucose_mM: float
    nfev: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    @property
    def final(self) -> SlowState:
        """Day-scale slow state at the end of the protocol."""
        return self.end.slow

    def at(self, name: str, t_hours: float) -> np.ndarray:
        """Record ``name`` at time ``t_hours`` by linear interpolation between output times, ``(N, K)``."""
        t = self.t_hours
        if not t[0] <= t_hours <= t[-1]:
            raise ValueError(f"t = {t_hours} h is outside the recorded interval [{t[0]}, {t[-1]}] h")
        hi = int(np.clip(np.searchsorted(t, t_hours), 1, t.shape[0] - 1))
        lam = (t_hours - t[hi - 1]) / (t[hi] - t[hi - 1])
        rec = self.records[name]
        return (1.0 - lam) * rec[hi - 1] + lam * rec[hi]

    def fold(self, name: str, t_hours: float, t_ref: float = 0.0) -> np.ndarray:
        """Ratio of record ``name`` at ``t_hours`` to its value at ``t_ref`` (e.g. hazard relative to baseline)."""
        return self.at(name, t_hours) / self.at(name, t_ref)

    def half_time(self, name: str, t_end: float, t_start: float = 0.0) -> np.ndarray:
        """Time in hours after ``t_start`` at which record ``name`` first completes half of its change between
        ``t_start`` and ``t_end`` (tests S01, S02); ``(N, K)``, NaN where the record does not change."""
        y0, y1 = self.at(name, t_start), self.at(name, t_end)
        sel = (self.t_hours >= t_start) & (self.t_hours <= t_end)
        t, rec = self.t_hours[sel], self.records[name][sel]
        out = np.full(y0.shape, np.nan)
        for idx in np.ndindex(*y0.shape):
            change = y1[idx] - y0[idx]
            if not np.isfinite(change) or abs(change) <= 1e-12 * max(abs(y0[idx]), abs(y1[idx]), 1e-300):
                continue
            frac = (rec[(slice(None),) + idx] - y0[idx]) / change
            reached = np.flatnonzero(frac >= 0.5)
            if reached.size == 0:
                continue
            j = int(reached[0])
            if j == 0:
                out[idx] = 0.0
            else:
                lam = (0.5 - frac[j - 1]) / (frac[j] - frac[j - 1])
                out[idx] = t[j - 1] + lam * (t[j] - t[j - 1]) - t_start
        return out


# ---------------------------------------------------------------------------------------------------------------------
# right-hand side
# ---------------------------------------------------------------------------------------------------------------------
def _environment(p: ParamSet, env: EnvNow | None, row: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Lipid load ``FFA`` and cytokine level ``cyt`` of the culture, each ``(N, 1)``.

    From ``env`` if given (row ``row`` of it), else constant from the parameter set:
    ``FFA = clip(env.FFA + env.FFA_add, 0, 1)``, ``cyt = env.E + env.E_add`` (SPEC 4.5).
    """
    if env is None:
        return np.clip(p["env.FFA"] + p["env.FFA_add"], 0.0, 1.0), p["env.E"] + p["env.E_add"]
    FFA = np.asarray(env.FFA, dtype=np.float64).reshape(-1, 1)
    cyt = np.asarray(env.E, dtype=np.float64).reshape(-1, 1)
    if row is not None:
        FFA, cyt = FFA[min(row, FFA.shape[0] - 1)].reshape(1, 1), cyt[min(row, cyt.shape[0] - 1)].reshape(1, 1)
    return FFA, cyt


def _rates(s: Mapping[str, np.ndarray], G: float, p: ParamSet, ref: Reference, fast_fn: FastFn, FFA: ArrayLike,
           cyt: ArrayLike, age: ArrayLike, *, frozen: bool, number_on: bool
           ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Time derivatives (per HOUR) of every state of :data:`STATE_NAMES` and the algebraic quantities of
    :data:`DERIVED_NAMES` at state ``s`` (arrays ``(R, K)``), medium glucose ``G`` (mM).

    ``frozen`` holds the day-scale states (:data:`DAY_STATES`) constant; ``number_on = False`` switches the
    hazard's effect off (cell number, bookkeeping and cumulative hazard are held).
    """
    U, Ep, A4, CHOP, R = s["U"], s["Ep"], s["A4"], s["CHOP"], s["R"]
    X, Mh, C, Id = s["X"], s["Mh"], s["C"], s["Id"]
    shape = U.shape

    mods = FastMods(gamma=s["gamma"], m_ox=Mh * p["fast.mt"], s_ER=s["s_ER"], C=C)
    f = fast_fn(np.full(shape, float(G)), p, mods, _INC_CULTURE, ref)

    # signalling (SPEC 4.3.6)
    J0 = er.synthesis_load(f.Tr, p, ref.T_ref)
    Phi = er.clearance_capacity(f.c_er, s["Bp"], X, p, ref.phiCa_ref)
    S_tr, S_x = er.burden_inputs(J0, FFA, p)
    att = er.attenuation(Ep, p)
    upr = er.upr_outputs(U, p, A4=A4)
    O_excess = redox_mito.iapp_excess(s["O"], p, ref.O_ref)
    TX = redox_mito.txnip(f.J, CHOP, R, p, ref.J_set, ref.TX_ref)
    Prime = fate.priming(CHOP, R, TX, X, f.c, att, cyt, O_excess, p, ref.c_ref, ref.att_ref)
    h = p["slow.lambda_vitro"] * (p["slow.h0"] + fate.stress_hazard(s["Peff"], p, ref.z))      # 1/day

    # day-scale quantities with the per-point substitutions
    Jsyn = er.folded_yield(J0, att, R, upr.phix, p) / ref.Jsyn_ref
    W = f.GF / ref.GF_ref
    ROS = redox_mito.ros(f.J_raw, Mh, Jsyn, TX, X, FFA, cyt, O_excess, p, ref.J_set, ref.ROS_ref)
    S_id = fate.identity_stress(X, U, f.J, cyt, p, ref.J_set)
    rho = fate.replication(W, CHOP, age, p, ref.rho_norm, ref.CHOP_ref)                          # 1/day

    rate: dict[str, np.ndarray] = {
        "U": (S_tr * att + S_x - ref.kap * Phi * U) / p["slow.tau_U_h"],
        "Ep": (er.perk_output(p) * U - Ep) / p["slow.tau_E_h"],
        "A4": (Ep - A4) / p["slow.tau_A4_h"],
        "CHOP": (upr.CHOP - CHOP) / p["slow.tau_CHOP_h"],
        "x": (er.chaperone_activation(U, p) - s["x"]) / p["slow.tau_x_h"],
        "b": (er.bp_from_activation(s["x"], p) - s["b"]) / p["slow.tau_b_h"],
        "R": (upr.R - R) / p["slow.tau_R_h"],
        "Peff": (Prime - s["Peff"]) / p["slow.tau_P_h"],
    }
    zero = np.zeros(shape)
    if frozen:
        rate.update({name: zero for name in DAY_STATES})
    else:
        s_inf = redox_mito.serca_target(CHOP, X, FFA, cyt, p, ref.CHOP_ref)
        Mh_inf, tau_Mh = redox_mito.mito_target(X, p)
        r_id, d_id = fate.identity_rates(S_id, p)
        O_inf, tau_O = redox_mito.iapp_target(W, p)
        s_frac = p["slow.s_frac"]
        rate.update({
            "Bp": (s["b"] - s["Bp"]) / (H_PER_DAY * p["slow.tau_B"]),
            "s_ER": (s_inf - s["s_ER"]) / (H_PER_DAY * p["slow.tau_s"]),
            "X": (ROS - X) / (H_PER_DAY * p["slow.tau_X"]),
            "Mh": (Mh_inf - Mh) / (H_PER_DAY * tau_Mh),
            "C": (Jsyn - s_frac * W - (1.0 - s_frac) * C) / (H_PER_DAY * p["slow.tau_C"]),
            "Id": (r_id * (1.0 - Id) - d_id * Id) / H_PER_DAY,
            "gamma": (fate.gamma_target(f.J_raw, p, ref.J_set) - s["gamma"]) / (H_PER_DAY * p["slow.tau_g"]),
            "O": np.where(p["slow.iapp_on"] > 0.0, (O_inf - s["O"]) / (H_PER_DAY * tau_O), 0.0),
        })
    if number_on:
        B = s["B"]
        rate.update({"B": (rho - h) * B / H_PER_DAY, "D_cum": h * B / H_PER_DAY, "births": rho * B / H_PER_DAY,
                     "H": h / H_PER_DAY})
    else:
        rate.update({name: zero for name in NUMBER_STATES})

    derived = {"h": h, "rho": rho, "Prime": Prime, "att": att, "Jsyn": Jsyn, "TX": TX, "ROS": ROS, "W": W,
               "S_id": S_id, "PF": f.PF, "c": f.c, "c_er": f.c_er, "J": f.J, "GF": f.GF, "ISR": f.ISR,
               "dead_frac": -np.expm1(-s["H"])}
    return rate, derived


def _unpack(y: np.ndarray, K: int) -> dict[str, np.ndarray]:
    """State vector of one row -> ``{name: (1, K)}``. The vector is class-major (all states of class 0, then
    class 1 ...): classes do not interact in culture, so the Jacobian is block diagonal, i.e. banded."""
    blocks = np.asarray(y, dtype=np.float64).reshape(K, 1, len(STATE_NAMES))
    return dict(zip(STATE_NAMES, blocks.transpose(2, 1, 0)))


def _pack(values: Mapping[str, np.ndarray], K: int) -> np.ndarray:
    """Inverse of :func:`_unpack` (arrays broadcastable to ``(1, K)``)."""
    out = np.empty((K, 1, len(STATE_NAMES)))
    for j, name in enumerate(STATE_NAMES):
        out[:, :, j] = np.transpose(values[name])
    return out.ravel()


def _integrate(y0: np.ndarray, t0: float, t1: float, t_eval: np.ndarray | None, G: float, p: ParamSet,
               ref: Reference, fast_fn: FastFn, FFA: np.ndarray, cyt: np.ndarray, age: np.ndarray, K: int, *,
               frozen: bool, number_on: bool, rtol: float, atol: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Integrate one row from ``t0`` to ``t1`` hours. Returns the state vectors at ``t_eval`` as columns
    ``(K n_state, T)``, the state vector at ``t1`` and the number of right-hand-side calls."""
    def fun(_t: float, y: np.ndarray) -> np.ndarray:
        rate, _ = _rates(_unpack(y, K), G, p, ref, fast_fn, FFA, cyt, age, frozen=frozen, number_on=number_on)
        return _pack(rate, K)

    times = np.array([t1]) if t_eval is None else np.append(t_eval, t1)
    band = len(STATE_NAMES) - 1 if K > 1 else None       # block-diagonal Jacobian: one block per class
    sol = solve_ivp(fun, (t0, t1), y0, method="LSODA", rtol=rtol, atol=atol, t_eval=times, lband=band, uband=band)
    if not sol.success or not np.all(np.isfinite(sol.y)):      # LSODA reports success on a NaN right-hand side
        raise RuntimeError(f"hours-mode integration failed between {t0} and {t1} h: {sol.message}")
    Y = sol.y[:, :-1]
    if Y.shape[1] and times[0] == t0:
        Y[:, 0] = y0                                        # the start vector itself, not its interpolant
    return Y, sol.y[:, -1], int(sol.nfev)


# ---------------------------------------------------------------------------------------------------------------------
# start states
# ---------------------------------------------------------------------------------------------------------------------
def _slow_dict(st: SlowState, row: int) -> dict[str, np.ndarray]:
    return {name: np.array(getattr(st, name)[row:row + 1]) for name in DAY_STATES + ("B", "D_cum", "births")}


def _class_count(ref: Reference) -> int:
    return int(np.shape(ref.z)[0])


def _match_rows(p: ParamSet, ref: Reference) -> Reference:
    if ref.n == p.n:
        return ref
    if ref.n == 1:
        return ref.tile(p.n)
    raise ValueError(f"Reference has {ref.n} rows, the parameter set {p.n}")


def quasi_steady_signals(st: SlowState, p: ParamSet, ref: Reference, fast_fn: FastFn, *, glucose_mM: float,
                         env: EnvNow | None = None) -> dict[str, np.ndarray]:
    """Signalling variables at quasi-steady state for a given slow state and medium glucose: the days-mode closed
    forms (S3), (S4), (S7), (S13) at one operating point. Each ``(N, K)``.

    ``U`` from the balance, ``Ep = A4 = perk U``, ``CHOP`` and ``R`` from (S4), ``x = A(U)``, ``b = Bp_inf``,
    ``Peff = Prime``. This is the steady state of hours mode while the day-scale states are held (test N05) and
    the default signalling state for a start from a bare :class:`~betacell.types.SlowState`.
    """
    ref = _match_rows(p, ref)
    FFA, cyt = _environment(p, env)
    shape = np.shape(st.B)
    f = fast_fn(np.full(shape, float(glucose_mM)), p,
                FastMods(gamma=st.gamma, m_ox=st.Mh * p["fast.mt"], s_ER=st.s_ER, C=st.C), _INC_CULTURE, ref)
    J0 = er.synthesis_load(f.Tr, p, ref.T_ref)
    Phi = er.clearance_capacity(f.c_er, st.Bp, st.X, p, ref.phiCa_ref)
    balance = er.er_balance(J0, Phi, FFA, p, ref.kap)
    upr = er.upr_outputs(balance.U, p)
    Ep = er.perk_output(p) * balance.U
    x = er.chaperone_activation(balance.U, p)
    O_excess = redox_mito.iapp_excess(st.O, p, ref.O_ref)
    TX = redox_mito.txnip(f.J, upr.CHOP, upr.R, p, ref.J_set, ref.TX_ref)
    Prime = fate.priming(upr.CHOP, upr.R, TX, st.X, f.c, balance.att, cyt, O_excess, p, ref.c_ref, ref.att_ref)
    values = {"U": balance.U, "Ep": Ep, "A4": Ep, "CHOP": upr.CHOP, "x": x, "b": er.bp_from_activation(x, p),
              "R": upr.R, "Peff": Prime}
    return {name: np.array(np.broadcast_to(values[name], shape)) for name in SIGNALS}


def _reference_state(p: ParamSet, ref: Reference) -> SlowState:
    O_ref = np.where(np.isfinite(ref.O_ref), ref.O_ref, 0.0)
    return SlowState.reference(p.n, ref.w, B0=p["init.B0"], age0=p["init.age0"], O=O_ref)


def _row_vector(state: HoursState, row: int, K: int) -> np.ndarray:
    values = _slow_dict(state.slow, row)
    values.update({name: np.asarray(state.signals[name], dtype=np.float64)[row:row + 1] for name in SIGNALS})
    values["H"] = np.zeros((1, K))
    return _pack(values, K)


def _state_from_vectors(vectors: Sequence[np.ndarray], K: int, age: np.ndarray) -> HoursState:
    """Stack per-row state vectors into an :class:`HoursState` (``A1c`` stays NaN: there is no organism)."""
    rows = [_unpack(v, K) for v in vectors]
    cat = lambda name: np.concatenate([r[name] for r in rows], axis=0)
    slow = SlowState(**{name: cat(name) for name in SlowState.CLASS_FIELDS},
                     A1c=np.full(len(rows), np.nan), age=np.array(age, dtype=np.float64))
    return HoursState(slow=slow, signals={name: cat(name) for name in SIGNALS})


def equilibrate_hours(p: ParamSet, ref: Reference, fast_fn: FastFn, *, glucose_mM: float,
                      days: float | None = None, env: EnvNow | None = None, rtol: float | None = None,
                      atol: float | None = None) -> HoursState:
    """Start state of an hours-mode protocol (SPEC 4.3.6): the fixed point of hours mode at the baseline glucose.

    Integrates ``days`` (default ``num.hours_init_d`` = 200 d) from the reference state with ALL states dynamic
    and the hazard switched off (cell number and bookkeeping stay at ``B_k = w_k B0``, 0, 0), for the given
    parameters (the genotype, before any drug clamp) and culture environment. At 5.5 mM (human defaults):
    ``U`` 1.071, ``CHOP`` 0.0188, ``Bp`` 1.068, ``s_ER`` 0.978, ``X`` 1.116, ``Mh`` 0.966, ``C`` 0.748,
    ``gamma`` +0.047, ``Prime`` 0.244 (RUN-V). Pass the result as ``st0`` to reuse it across protocols.
    """
    ref = _match_rows(p, ref)
    K = _class_count(ref)
    days = p.scalar("num.hours_init_d") if days is None else float(days)
    rtol = p.scalar("num.hours_rtol") if rtol is None else float(rtol)
    atol = p.scalar("num.hours_atol") if atol is None else float(atol)
    slow0 = _reference_state(p, ref)
    start = HoursState(slow=slow0, signals=quasi_steady_signals(slow0, p, ref, fast_fn, glucose_mM=glucose_mM,
                                                                env=env))
    finals = []
    for i in range(p.n):
        p_i, ref_i = p.take([i]), ref.take([i])
        FFA, cyt = _environment(p_i, env, i)
        _, y_end, _ = _integrate(_row_vector(start, i, K), 0.0, days * H_PER_DAY, None, glucose_mM, p_i, ref_i,
                                 fast_fn, FFA, cyt, slow0.age[i:i + 1, None], K, frozen=False, number_on=False,
                                 rtol=rtol, atol=atol)
        finals.append(y_end)
    return _state_from_vectors(finals, K, slow0.age)


# ---------------------------------------------------------------------------------------------------------------------
# protocol
# ---------------------------------------------------------------------------------------------------------------------
def _output_times(hours: float, every_h: float, cuts: np.ndarray) -> np.ndarray:
    """Output times: the grid ``0, every_h, 2 every_h, ... < hours`` plus the segment boundaries ``cuts`` (start,
    stimulus times, end). A grid point that coincides with a boundary up to rounding (``6 * 0.05 =
    0.30000000000000004`` next to a stimulus at 0.3 h) is dropped, so the times are strictly increasing and no
    interval is degenerate."""
    grid = every_h * np.arange(int(np.ceil(hours / every_h)))
    apart = np.min(np.abs(grid[:, None] - cuts[None, :]), axis=1) > _TIME_MATCH * every_h
    return np.sort(np.concatenate([grid[apart], cuts]))


def _apply_stimulus(stim: Stimulus, p: ParamSet, y: np.ndarray, K: int) -> tuple[ParamSet, np.ndarray]:
    if stim.kind == "set_param":
        return p.replace({stim.name: stim.value}), y
    if stim.kind == "scale_param":
        return p.scale({stim.name: stim.value}), y
    s = _unpack(y, K)                                    # remove_cells
    s["B"] = s["B"] * (1.0 - stim.value)
    return p, _pack(s, K)


def simulate_hours(p: ParamSet, ref: Reference, fast_fn: FastFn, *, glucose_mM: float, hours: float,
                   stimuli: Sequence[Event | Stimulus | Mapping[str, Any]] = (),
                   st0: SlowState | HoursState | None = None, env: EnvNow | None = None,
                   baseline_mM: float | None = None, frozen: bool = False, every_h: float = 0.05,
                   rtol: float | None = None, atol: float | None = None) -> HoursTrajectory:
    """Simulate an in-vitro protocol in hours mode (SPEC 4.3.6).

    Parameters
    ----------
    p : parameters, one row per cell (genotype); ``ref`` its reference constants (one row, or one per row of
        ``p``). Classes: ``K = len(ref.z)``; they differ only in the hazard half-point.
    fast_fn : the fast map, ``fast_fn(G, p, mods, inc, ref) -> FastOut`` (pass ``tier_r``).
    glucose_mM : medium glucose during the protocol, mM. ``hours`` : protocol length.
    stimuli : protocol events, sorted by time internally: :class:`Stimulus`, mappings ``{t_hours, kind, name,
        value}`` (the format of ``data/environments.toml``) or :class:`~betacell.types.Event` (``t_years``
        converted to hours). ``set_param`` / ``scale_param`` change ``p`` from their time on (thapsigargin:
        ``fast.serca = 0.02``; tunicamycin-like: ``slow.S_ext``; palmitate-like: ``env.FFA = 1``);
        ``remove_cells`` scales ``B``.
    st0 : start state. ``None``: :func:`equilibrate_hours` at ``baseline_mM`` (default ``glucose_mM``) with the
        unstimulated ``p``. A :class:`~betacell.types.SlowState`: that state with the signalling variables at
        quasi-steady state at ``baseline_mM``. An :class:`HoursState`: used as given.
    env : lipid load and cytokine level DURING the protocol (``EnvNow.FFA``, ``EnvNow.E``; ``S`` is unused).
        Default: constant from ``p`` (``env.FFA + env.FFA_add`` clipped to [0, 1], ``env.E + env.E_add``). The
        equilibration of the start state always uses the values of ``p``, so ``env`` is an exposure that starts
        at t = 0.
    baseline_mM : glucose of the start state, for protocols that switch glucose at t = 0 (25 mM from a 5.5 mM
        culture).
    frozen : hold the day-scale states (N05: the steady state then equals the days-mode closed forms).
    every_h : output interval in hours; stimulus times and the end are always output times.
    rtol, atol : LSODA tolerances; default ``num.hours_rtol``, ``num.hours_atol``.

    Returns
    -------
    HoursTrajectory with records ``(T, N, K)``. Rows are integrated one at a time, so a row's result does not
    depend on the batch. Raises ``RuntimeError`` if the integrator fails.
    """
    hours = float(hours)
    if not hours > 0.0:
        raise ValueError("hours must be positive")
    if not every_h > 0.0:
        raise ValueError("every_h must be positive")
    ref = _match_rows(p, ref)
    K = _class_count(ref)
    rtol = p.scalar("num.hours_rtol") if rtol is None else float(rtol)
    atol = p.scalar("num.hours_atol") if atol is None else float(atol)
    plan = sorted((Stimulus.coerce(item) for item in stimuli), key=lambda stim: stim.t_hours)
    if plan and plan[-1].t_hours >= hours:
        raise ValueError(f"stimulus at {plan[-1].t_hours} h is not before the end of the protocol ({hours} h)")

    baseline = float(glucose_mM) if baseline_mM is None else float(baseline_mM)
    if st0 is None:
        start = equilibrate_hours(p, ref, fast_fn, glucose_mM=baseline, rtol=rtol, atol=atol)
    elif isinstance(st0, HoursState):
        start = st0.copy()
    else:
        start = HoursState(slow=st0.copy(), signals=quasi_steady_signals(st0, p, ref, fast_fn, glucose_mM=baseline))
    if start.slow.n != p.n or start.slow.k != K:
        raise ValueError(f"start state is {start.slow.B.shape}, expected ({p.n}, {K})")

    # segments [t_a, t_b) between stimulus times, and the output grid
    cuts = np.unique(np.array([0.0, hours] + [stim.t_hours for stim in plan]))
    t_out = _output_times(hours, every_h, cuts)
    n_t = t_out.shape[0]
    names = STATE_NAMES + DERIVED_NAMES
    records = {name: np.empty((n_t, p.n, K)) for name in names}
    nfev = np.zeros(p.n, dtype=np.int64)
    finals = []

    for i in range(p.n):
        p_i, ref_i = p.take([i]), ref.take([i])
        age = start.slow.age[i:i + 1, None]
        y = _row_vector(start, i, K)
        for t_a, t_b in zip(cuts[:-1], cuts[1:]):
            for stim in plan:
                if stim.t_hours == t_a:
                    p_i, y = _apply_stimulus(stim, p_i, y, K)
            FFA, cyt = _environment(p_i, env, i)
            last = t_b == cuts[-1]
            sel = (t_out >= t_a) & ((t_out <= t_b) if last else (t_out < t_b))
            t_seg = t_out[sel]
            inner = t_seg[t_seg < t_b]
            Y, y_end, calls = _integrate(y, t_a, t_b, inner, glucose_mM, p_i, ref_i, fast_fn, FFA, cyt, age, K,
                                         frozen=frozen, number_on=True, rtol=rtol, atol=atol)
            nfev[i] += calls
            if last:
                Y = np.concatenate([Y, y_end[:, None]], axis=1)
            # records of the segment: one vectorised evaluation with the output times as rows
            n_seg = t_seg.shape[0]
            rows = np.zeros(n_seg, dtype=np.intp)
            s = dict(zip(STATE_NAMES, Y.reshape(K, len(STATE_NAMES), n_seg).transpose(1, 2, 0)))
            _, derived = _rates(s, glucose_mM, p_i.take(rows), ref_i.take(rows), fast_fn, FFA, cyt, age,
                                frozen=frozen, number_on=True)
            for name in STATE_NAMES:
                records[name][sel, i, :] = s[name]
            for name in DERIVED_NAMES:
                records[name][sel, i, :] = derived[name]
            y = y_end
        finals.append(y)

    end = _state_from_vectors(finals, K, start.slow.age + hours / (H_PER_DAY * D_PER_Y))
    return HoursTrajectory(t_hours=t_out, records=records, start=start, end=end, glucose_mM=float(glucose_mM),
                           nfev=nfev)
