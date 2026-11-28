"""Lifetime simulation in ``days`` mode (SPEC 4.7, 5.2): :func:`simulate`.

Runs the kernel step on a uniform time grid that is fixed before the run and identical for every row of the batch
(``num.dt``: 5 days human, 0.5 day mouse), applies the scheduled events, keeps the sustained-duration counters of
the events ``dx7`` and ``dx11`` (SPEC 5.2), checks the state invariants of SPEC 7.7 on every step and records the
requested quantities.

Time convention: step ``i`` starts at ``t = i dt`` (the environment and the events of that time are applied
there) and ends at ``t + dt``; records carry the END time of their step and hold the state after the step together
with the glucose solved during it. An event time (``t_dx7``, ``t_dx11``) is the START of the first run of
``org.sustain_d`` consecutive days on which the event's condition held, in years since ``t = 0``.

A row's result never depends on the other rows of its batch (test N07): the grid is shared, every operation is
elementwise in the trajectory axis, and large batches are cut into blocks only for cache efficiency.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..organism.environment import apply_events, env_at, event_schedule, horizon_years
from ..organism.readouts import (advance_sustained, cell_number, class_mean, dx7_condition, dx11_condition,
                                 functional_mass)
from ..params import ParamSet
from ..types import (CLAMPS, OP_FASTING, OP_FED, STANDARD_RECORDS, CellAlg, Environment, EnvNow, Reference,
                     SlowState, StepOut, Trajectory)
from ..units import D_PER_Y
from .kernel import StepPlan, check_invariants, init_state
from .reference import match_rows, wild_type_rows

__all__ = ["simulate", "record_times", "BLOCK_ROWS"]

#: Rows integrated together. Larger batches are cut into blocks of this size: per-row cost is flat from about
#: 1000 rows on and rises again once the step's temporaries leave the cache (Appendix B.2). Results do not depend
#: on it (batch independence).
BLOCK_ROWS: int = 4096

_STATE_RECORDS = ("gamma", "C", "Bp", "s_ER", "X", "Mh", "Id", "O")
_ALG_RECORDS = ("U", "att", "R", "CHOP", "Jsyn", "TX", "ROS", "W", "Prime", "h", "rho", "S_id", "c_bar", "J_bar",
                "J_raw_bar")
_EXTENSIVE = ("B", "D_cum", "births")
_PER_CLASS = frozenset(_STATE_RECORDS + _ALG_RECORDS + _EXTENSIVE + ("PF_fast", "PF_fed"))


def _record_steps(n_steps: int, every: int) -> np.ndarray:
    """Indices of the recorded steps: the first step, every ``every``-th step end, and the last step."""
    steps = set(range(every - 1, n_steps, every))
    steps.update((0, n_steps - 1))
    return np.array(sorted(steps), dtype=np.int64)


def record_times(years: float, dt: float, record_every_d: float) -> np.ndarray:
    """Record times in years (``Trajectory.t_years``) of a run: the end of the first step, then every multiple of
    ``record_every_d`` days, then the end of the last step."""
    n_steps = int(round(years * D_PER_Y / dt))
    every = max(1, int(round(record_every_d / dt)))
    return (_record_steps(n_steps, every) + 1) * dt / D_PER_Y


def _check_record_names(record: Sequence[str]) -> tuple[str, ...]:
    names = tuple(record)
    for name in names:
        base = name[:-2] if name.endswith("_k") else name
        if base not in STANDARD_RECORDS or (name.endswith("_k") and base not in _PER_CLASS):
            raise ValueError(f"unknown record {name!r}; known: {STANDARD_RECORDS} (suffix _k = per class)")
    return names


def _class_array(base: str, st: SlowState, alg: CellAlg, out: StepOut) -> np.ndarray:
    """The per-class array ``(N, K)`` behind a record name."""
    if base in _STATE_RECORDS or base in _EXTENSIVE:
        return getattr(st, base)
    if base in _ALG_RECORDS:
        return getattr(alg, base)
    return out.fast.PF[OP_FASTING if base == "PF_fast" else OP_FED]


def _snapshot(name: str, st: SlowState, out: StepOut, env_now: EnvNow, p: ParamSet) -> np.ndarray:
    """One record at the end of a step: ``(N,)``, or ``(N, K)`` for a ``_k`` name (types.STANDARD_RECORDS)."""
    if name.endswith("_k"):
        return np.array(_class_array(name[:-2], st, out.alg, out))
    if name in ("G_fast", "G_fed"):
        return out.G[OP_FASTING if name == "G_fast" else OP_FED]
    if name in ("I_fast", "I_fed"):
        return out.I[OP_FASTING if name == "I_fast" else OP_FED]
    if name in ("S", "FFA", "E"):
        return np.array(getattr(env_now, name)[:, 0])
    if name in ("A1c", "age"):
        return np.array(getattr(st, name))
    if name == "Sec11":
        return out.Sec11
    if name == "B":
        return cell_number(st.B)
    if name == "F":
        return functional_mass(st.B, st.Id)
    if name in ("D_cum", "births"):
        return getattr(st, name).sum(axis=-1)
    return class_mean(_class_array(name, st, out.alg, out), st.B)


def _run_block(p: ParamSet, env: Environment, ref: Reference, n_steps: int, dt: float, record: tuple[str, ...],
               rec_steps: np.ndarray, clamps: frozenset[str], gamma_path: np.ndarray | None = None) -> Trajectory:
    """Integrate one block of rows. ``gamma_path`` ``(n_steps, N, K)`` prescribes ``gamma`` at the end of every
    step under the ``gamma`` clamp."""
    n, K = p.n, ref.K
    st = init_state(p, ref, K)
    st.age = np.full(n, env.age0)                           # the Environment fixes the starting age (SPEC 4.5)
    schedule = event_schedule(env, dt)
    plan = StepPlan(p, ref, dt, sorted(clamps))
    G_ren_ref = None if ref.wt is None else ref.wt["org.G_ren"][:, 0]
    t7, t11 = np.full(n, np.nan), np.full(n, np.nan)
    run7, run11 = np.zeros(n), np.zeros(n)
    invalid = np.zeros(n, dtype=bool)
    n_fallback = np.zeros(n, dtype=np.int64)
    wanted = set(rec_steps.tolist())
    records: dict[str, list[np.ndarray]] = {name: [] for name in record}
    G = None
    for i in range(n_steps):
        t = i * dt
        if i in schedule:                                   # step 0: events scheduled at t
            p_new = apply_events(schedule[i], p, st)
            if p_new is not p:
                p = p_new
                plan = StepPlan(p, ref, dt, sorted(clamps))
        env_now = env_at(env, t, p)
        out = plan.advance(st, env_now, G, gamma_next=None if gamma_path is None else gamma_path[i])
        G = out.G
        t_end = t + dt
        fasting = G[OP_FASTING]
        run7, t7 = advance_sustained(run7, t7, dx7_condition(fasting, st.A1c, p), t_end, dt, p)
        run11, t11 = advance_sustained(run11, t11, dx11_condition(fasting, out.Sec11, p, G_ren_ref), t_end, dt, p)
        invalid |= ~check_invariants(st, out, p)
        n_fallback += out.n_fallback
        if i in wanted:
            for name in record:
                records[name].append(_snapshot(name, st, out, env_now, p))
    stacked = {name: (np.stack(values) if values else np.empty((0, n))) for name, values in records.items()}
    return Trajectory(t_years=(rec_steps + 1) * dt / D_PER_Y, records=stacked, t_dx7=t7, t_dx11=t11, final=st,
                      flags={"invalid": invalid, "n_fallback": n_fallback})


def _concat_trajectories(parts: Sequence[Trajectory]) -> Trajectory:
    if len(parts) == 1:
        return parts[0]
    first = parts[0]
    final = SlowState(**{name: np.concatenate([getattr(tr.final, name) for tr in parts])
                         for name in SlowState.CLASS_FIELDS + SlowState.ROW_FIELDS})
    return Trajectory(t_years=first.t_years,
                      records={k: np.concatenate([tr.records[k] for tr in parts], axis=1) for k in first.records},
                      t_dx7=np.concatenate([tr.t_dx7 for tr in parts]),
                      t_dx11=np.concatenate([tr.t_dx11 for tr in parts]), final=final,
                      flags={k: np.concatenate([tr.flags[k] for tr in parts]) for k in first.flags})


def simulate(p: ParamSet, env: Environment, *, ref: Reference, years: float | None = None, dt: float | None = None,
             K: int | None = None, record: Sequence[str] = (), record_every_d: float | None = None,
             clamps: Sequence[str] = ()) -> Trajectory:
    """Simulate ``N`` trajectories in ``days`` mode from the reference state (SPEC 4.7, 8.4).

    Parameters
    ----------
    p : composed parameters. ``N`` rows, or one row for an environment of ``N`` rows.
    env : environment of the run (``organism.environment.load_scenario`` ...), ``N`` rows or one row. Its
        ``S_target``, ``ramp_y``, ``ffa_mode``, ``FFA``, ``E``, ``E_schedule``, events and starting age ``age0``
        are authoritative; the gene handles ``env.S_mult``, ``env.FFA_add``, ``env.E_add``, ``init.B0`` come from
        ``p``.
    ref : reference constants of the members (``N`` rows or one row), from ``calibrate_reference`` on the
        WILD-TYPE parameters.
    years : simulated time; default the scenario's horizon, else ``num.horizon_y``.
    dt : step in days; default ``num.dt``. Event times are snapped to the grid.
    K : number of heterogeneity classes; default (and required to equal) the ``K`` of ``ref``.
    record : names from ``types.STANDARD_RECORDS`` (suffix ``_k`` for the per-class array) to store in
        ``Trajectory.records``.
    record_every_d : record interval in days (default ``num.record_every_d``); the first and the last step are
        always recorded (see :func:`record_times`).
    clamps : counterfactual clamps of SPEC 7.7, any of ``"hazard"`` (hazard held at ``h0``), ``"identity"``
        (``Id`` held at 1), ``"store"`` (``C`` held at 1), ``"gamma"`` (``gamma`` follows the path of the member's
        unclamped wild type in the same environment, which is simulated first; needs ``ref.wt``).

    Returns
    -------
    Trajectory: record times and records, ``t_dx7`` / ``t_dx11`` ``(N,)`` (NaN = no event), the final
    ``SlowState`` and the flags ``invalid`` (a state invariant of SPEC 7.7 was violated on some step) and
    ``n_fallback`` (bisection fall-backs of the organism solve, summed over the run).
    """
    clamp_set = frozenset(clamps)
    unknown = clamp_set - set(CLAMPS)
    if unknown:
        raise ValueError(f"unknown clamps {sorted(unknown)}; known: {CLAMPS}")
    if p.n != env.n and 1 not in (p.n, env.n):
        raise ValueError(f"ParamSet has {p.n} rows, Environment {env.n}")
    n = max(p.n, env.n)
    if p.n != n:
        p = p.tile(n)
    if env.n != n:
        env = env.take(np.zeros(n, dtype=np.int64))
    ref = match_rows(ref, n)
    if K is not None and K != ref.K:
        raise ValueError(f"K = {K} but the Reference was calibrated for K = {ref.K}")
    dt = p.scalar("num.dt") if dt is None else float(dt)
    years = horizon_years(env, p) if years is None else float(years)
    n_steps = int(round(years * D_PER_Y / dt))
    if n_steps < 1:
        raise ValueError(f"{years} years at dt = {dt} days is less than one step")
    every = max(1, int(round((p.scalar("num.record_every_d") if record_every_d is None else record_every_d) / dt)))
    rec_steps = _record_steps(n_steps, every)
    names = _check_record_names(record)

    parts: list[Trajectory] = []
    for start in range(0, n, BLOCK_ROWS):
        rows = np.arange(start, min(start + BLOCK_ROWS, n))
        p_b, env_b, ref_b = (p, env, ref) if rows.shape[0] == n else (p.take(rows), env.take(rows), ref.take(rows))
        gamma_path = None
        if "gamma" in clamp_set:                            # the unclamped wild type of each row, same environment
            wild = _run_block(wild_type_rows(p_b, ref_b), env_b, ref_b, n_steps, dt, ("gamma_k",),
                              np.arange(n_steps), frozenset())
            gamma_path = wild.records["gamma_k"]
        parts.append(_run_block(p_b, env_b, ref_b, n_steps, dt, names, rec_steps, clamp_set, gamma_path))
    return _concat_trajectories(parts)
