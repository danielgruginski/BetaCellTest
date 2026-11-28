"""The ``days``-mode kernel (SPEC 4.7): :func:`init_state` and :func:`step`.

One step advances all ``N`` trajectories and ``K`` classes by ``dt`` days on the fixed time grid:

1. organism solve: glucose at the two daily operating points from (O1)-(O2) with the current slow state (Newton,
   per-row bisection fall-back; ``organism.glucose.solve_glucose`` over a closure on Tier R);
2. algebraic slow quantities at the old state (``slow.cell.cell_algebra``);
3. the LINEARLY IMPLICIT step of the adaptation ``gamma``: the organism solve is repeated once with
   ``gamma + num.gamma_eps`` to get the slope of the adaptation target with respect to ``gamma`` itself, and
   ``gamma <- clip(gamma + a (gam_inf - gamma)/(1 - a slope), +-gam_max)`` with ``a = 1 - exp(-dt/tau_g)``.
   Without it the reference individual oscillates at steps of 2 days or more (tests N03, N04);
4. the other states from the quantities of step 2: exact exponential relaxation for ``Bp``, ``s_ER``, ``X``,
   ``Mh``, ``Id``; the LINEARLY IMPLICIT, positivity-preserving store update
   ``C <- max((C + a Jsyn)/(1 + a (s_frac W/C + 1 - s_frac)), C_floor)``, ``a = dt/tau_C``; the exact integral
   of the step for cell number with the bookkeeping states ``D_cum`` and ``births``; HbA1c relaxation; age;
5. secretory capacity ``Sec11`` at the standard challenge with the new state (one Tier R call).

Events, the ``dx7`` / ``dx11`` counters and records belong to ``engine.simulate``; :func:`check_invariants` is the
per-step guard of SPEC 7.7.

Switches for the numerical tests: ``num.implicit_gamma = 0`` gives the explicit ``gamma`` update and
``num.implicit_store = 0`` the explicit Euler store update (both are wrong at 5-day steps; SPEC 4.7, 11.3 risk 9).

Batch independence (test N07): every operation is elementwise in the trajectory axis; the solver's fall-back is
chosen per row and evaluated on the failing rows only, which gives the same bits as evaluating the whole batch.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..fast.reduced import tier_r
from ..organism.glucose import GlucoseSolution, glucose_supply, initial_glucose, make_insulin_fn, solve_glucose
from ..organism.readouts import a1c_step, secretory_capacity
from ..params import ParamSet
from ..slow import fate, redox_mito
from ..slow.cell import cell_algebra, daily_mean
from ..slow.er import SharedColumns
from ..types import CLAMPS, EnvNow, FastMods, Reference, SlowState, StepOut
from ..units import D_PER_Y

__all__ = ["init_state", "step", "StepPlan", "check_invariants", "STACK_FD_CELLS"]

#: Up to this many cells (rows x classes) the two points of each finite-difference slope of the organism solve
#: are evaluated in one Tier R call (``solve_glucose(stack_fd=True)``): fewer, larger calls are cheaper while
#: Python overhead dominates and make no difference in the result.
STACK_FD_CELLS: int = 4096


def init_state(p: ParamSet, ref: Reference, K: int) -> SlowState:
    """Reference slow state of ``p.n`` trajectories and ``K`` classes (SPEC 4.3, 4.8).

    ``gamma = 0``; ``C = Bp = s_ER = X = Mh = Id = 1``; ``B_k = w_k init.B0``; ``D_cum = births = 0``;
    ``O = O_ref``; ``A1c`` not yet initialised (NaN: the first step sets it to its steady value); ``age =
    init.age0``. ``K`` must be the class count of ``ref``.
    """
    if K != ref.K:
        raise ValueError(f"K = {K} but the Reference was calibrated for K = {ref.K}")
    if ref.n not in (1, p.n):
        raise ValueError(f"Reference has {ref.n} rows for {p.n} parameter rows")
    return SlowState.reference(p.n, ref.w, B0=p["init.B0"], age0=p["init.age0"], O=ref.O_ref)


def _validate_clamps(clamps: Sequence[str]) -> frozenset[str]:
    unknown = set(clamps) - set(CLAMPS)
    if unknown:
        raise ValueError(f"unknown clamps {sorted(unknown)}; known: {CLAMPS}")
    return frozenset(clamps)


class StepPlan:
    """Everything of one kernel step that does not change from step to step: parameters, reference, step size,
    clamps and the constants derived from them (decay factors, glucose supply). ``engine.simulate`` builds one per
    parameter set and calls :meth:`advance` every step; :func:`step` is the one-off form.
    """

    def __init__(self, p: ParamSet, ref: Reference, dt: float, clamps: Sequence[str] = ()) -> None:
        if not dt > 0.0:
            raise ValueError("dt must be positive")
        if ref.n not in (1, p.n):
            raise ValueError(f"Reference has {ref.n} rows for {p.n} parameter rows")
        self.p, self.ref, self.dt = p, ref, float(dt)
        self.clamps = _validate_clamps(clamps)
        q = self.q = SharedColumns(p)
        self.R = glucose_supply(p)
        self.w_fed = q["org.w_fed"]
        self.mt = q["fast.mt"]
        self.G_sec11 = q["org.G_sec11"]
        self.implicit_gamma = p.scalar("num.implicit_gamma") > 0.0
        self.implicit_store = p.scalar("num.implicit_store") > 0.0
        self.gamma_eps = p.scalar("num.gamma_eps")
        self.gamma_gain = 1.0 - np.exp(-self.dt / q["slow.tau_g"])            # a of SPEC 4.7 step 3
        self.keep_Bp = np.exp(-self.dt / q["slow.tau_B"])
        self.keep_s = np.exp(-self.dt / q["slow.tau_s"])
        self.keep_X = np.exp(-self.dt / q["slow.tau_X"])
        self.store_gain = self.dt / q["slow.tau_C"]                           # a of the store update
        self.stack_fd = p.n * ref.K <= STACK_FD_CELLS
        self.iapp_on = q["slow.iapp_on"] > 0.0
        self.any_iapp = bool(np.any(self.iapp_on))

    # ---- step 1: organism solve
    def _solve(self, mods: FastMods, st: SlowState, S: np.ndarray, G_init: np.ndarray) -> GlucoseSolution:
        """Root of (O1)-(O2) for the slow state ``st`` seen through the modifiers ``mods``."""
        p, ref = self.p, self.ref
        insulin_fn = make_insulin_fn(lambda G, inc: tier_r(G, p, mods, inc, ref), st.B, st.Id, ref.kappa_I, p)

        def restrict(rows: np.ndarray):
            p_r = p.take(rows)
            ref_r = ref if ref.n == 1 else Reference.build(rows.shape[0], ref.K, J_th=ref.J_th[rows],
                                                           K_TJ=ref.K_TJ[rows], kappa_I=ref.kappa_I[rows])
            mods_r = FastMods(*(m[rows] for m in mods))
            return make_insulin_fn(lambda G, inc: tier_r(G, p_r, mods_r, inc, ref_r), st.B[rows], st.Id[rows],
                                   ref_r.kappa_I, p_r)

        return solve_glucose(insulin_fn, p, S, self.R, G_init, restrict=restrict, stack_fd=self.stack_fd)

    def advance(self, st: SlowState, env_now: EnvNow, G_prev: np.ndarray | None = None, *,
                gamma_next: np.ndarray | None = None) -> StepOut:
        """One step of SPEC 4.7 (steps 1-5); mutates ``st`` in place and returns the :class:`StepOut`.

        ``gamma_next`` ``(N, K)`` is the prescribed ``gamma`` at the end of the step under the ``gamma`` clamp
        (the wild-type path); without it the clamp holds ``gamma`` at its current value.
        """
        p, q, ref, dt = self.p, self.q, self.ref, self.dt
        clamps = self.clamps
        if G_prev is None:
            G_prev = initial_glucose(p, ref.G_fed_ref)

        # 1. organism solve at the current slow state
        mods = FastMods(gamma=st.gamma, m_ox=st.Mh * self.mt, s_ER=st.s_ER, C=st.C)
        sol = self._solve(mods, st, env_now.S, G_prev)
        n_fallback = sol.n_fallback

        # 2. algebraic slow quantities at the old state
        alg = cell_algebra(sol.aux, st, p, ref, env_now, self.w_fed)
        if "hazard" in clamps:                              # counterfactual: death at the baseline rate only
            alg = alg._replace(h=np.array(np.broadcast_to(p["slow.h0"], alg.h.shape)))

        # 3. adaptation
        if "gamma" not in clamps:
            gain = self.gamma_gain
            if self.implicit_gamma:
                shifted = FastMods(gamma=st.gamma + self.gamma_eps, m_ox=mods.m_ox, s_ER=mods.s_ER, C=mods.C)
                sol_eps = self._solve(shifted, st, env_now.S, sol.G)
                n_fallback = n_fallback + sol_eps.n_fallback
                gam_inf_eps = fate.gamma_target(daily_mean(sol_eps.aux.J_raw, self.w_fed), q, ref.J_set)
                slope = np.minimum((gam_inf_eps - alg.gam_inf) / self.gamma_eps, 0.0)
                gam_max = q["slow.gam_max"]
                gamma = np.clip(st.gamma + gain * (alg.gam_inf - st.gamma) / (1.0 - gain * slope), -gam_max, gam_max)
            else:
                gamma = st.gamma + gain * (alg.gam_inf - st.gamma)
        else:
            gamma = st.gamma if gamma_next is None else np.array(gamma_next, dtype=np.float64)

        # 4. the other states, all from the quantities of step 2
        Bp = alg.Bp_inf + (st.Bp - alg.Bp_inf) * self.keep_Bp
        s_ER = alg.s_inf + (st.s_ER - alg.s_inf) * self.keep_s
        X = alg.ROS + (st.X - alg.ROS) * self.keep_X
        Mh = alg.Mh_inf + (st.Mh - alg.Mh_inf) * np.exp(-dt / alg.tau_Mh)
        if "identity" not in clamps:
            r, d = fate.identity_rates(alg.S_id, q)
            Id_inf = r / (r + d)
            st.Id = Id_inf + (st.Id - Id_inf) * np.exp(-dt * (r + d))
        if "store" not in clamps:
            a, s_frac = self.store_gain, q["slow.s_frac"]
            if self.implicit_store:
                C = (st.C + a * alg.Jsyn) / (1.0 + a * (s_frac * alg.W / st.C + (1.0 - s_frac)))
            else:
                C = st.C + a * (alg.Jsyn - s_frac * alg.W - (1.0 - s_frac) * st.C)
            st.C = np.maximum(C, q["num.C_floor"])
        st.B, st.D_cum, st.births = fate.number_update(st.B, st.D_cum, st.births, alg.rho, alg.h, dt, q)
        if self.any_iapp:
            O_inf, tau_O = redox_mito.iapp_target(alg.W, q)
            st.O = np.where(self.iapp_on, O_inf + (st.O - O_inf) * np.exp(-dt / tau_O), st.O)
        st.gamma, st.Bp, st.s_ER, st.X, st.Mh = gamma, Bp, s_ER, X, Mh
        st.A1c = a1c_step(st.A1c, sol.G, p, dt)
        st.age = st.age + dt / D_PER_Y

        # 5. capacity at the standard challenge with the new state
        new_mods = FastMods(gamma=st.gamma, m_ox=st.Mh * self.mt, s_ER=st.s_ER, C=st.C)
        ISR11 = tier_r(self.G_sec11, p, new_mods, 0.0, ref).ISR
        Sec11 = secretory_capacity(st.B, st.Id, ISR11, ref.Sec11_ref)
        return StepOut(G=sol.G, I=sol.I, fast=sol.aux, alg=alg, Sec11=Sec11, n_fallback=n_fallback)


def step(p: ParamSet, ref: Reference, st: SlowState, env_now: EnvNow, dt: float, G_prev: np.ndarray | None = None,
         *, clamps: Sequence[str] = ()) -> StepOut:
    """One step of ``days`` mode for all ``N`` trajectories and ``K`` classes (SPEC 4.7). Mutates ``st`` in place.

    Parameters
    ----------
    p : composed parameters, ``N`` rows.
    ref : reference constants of the members (``N`` rows, or one row for all).
    st : slow state at the start of the step; holds the state at the end of the step on return.
    env_now : environment at the start of the step (``organism.environment.env_at``), each ``(N, 1)``.
    dt : step in days.
    G_prev : glucose ``(2, N)`` of the previous step (warm start); None on the first step of a trajectory
        (start from ``(G_fast_ref, G_fed_ref)``, Appendix B.2).
    clamps : counterfactual clamps of SPEC 7.7: ``"hazard"`` (death at ``h0`` only), ``"identity"`` (``Id`` not
        updated), ``"store"`` (``C`` not updated), ``"gamma"`` (``gamma`` held; ``simulate`` prescribes the
        wild-type path through ``StepPlan.advance(gamma_next=...)``).

    Returns
    -------
    StepOut: glucose and insulin ``(2, N)`` solved at the OLD state, the Tier R output at that solution
    ``(2, N, K)``, the algebraic slow quantities at the old state, ``Sec11`` ``(N,)`` at the NEW state and the
    number of bisection fall-backs of the step per row (both solves).
    """
    return StepPlan(p, ref, dt, clamps).advance(st, env_now, G_prev)


def check_invariants(st: SlowState, out: StepOut, p: ParamSet) -> np.ndarray:
    """State invariants of SPEC 7.7 after a step, bool ``(N,)``: True where every invariant holds.

    ``0 <= Id <= 1``; ``C >= 0``; ``0 <= Mh <= 1``; ``U`` and ``X`` finite and below ``num.inv_max``; ``PF`` in
    ``[0, 1]``; glucose in ``[num.G_lo, num.G_hi]``; plasma insulin and cell number finite. A NaN anywhere fails
    its comparison. A trajectory that ever violates one is marked ``invalid`` and never scored.
    """
    inv_max = p.scalar("num.inv_max")
    per_class = ((st.Id >= 0.0) & (st.Id <= 1.0) & (st.C >= 0.0) & (st.Mh >= 0.0) & (st.Mh <= 1.0)
                 & (np.abs(out.alg.U) < inv_max) & (np.abs(st.X) < inv_max) & np.isfinite(st.B))
    PF = out.fast.PF
    fast_ok = ((PF >= 0.0) & (PF <= 1.0)).all(axis=(0, 2))
    G_ok = ((out.G >= p.scalar("num.G_lo")) & (out.G <= p.scalar("num.G_hi")) & np.isfinite(out.I)).all(axis=0)
    return per_class.all(axis=1) & fast_ok & G_ok
