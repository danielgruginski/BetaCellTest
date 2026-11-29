"""Protocols of the fast-layer acceptance tests F01-F28, F08F, F09F and AUD (SPEC 9.2).

Each protocol measures the metrics of one test for one model (``R`` = Tier R, the reduced map of record; ``F`` =
Tier F, the published ODE reference; ``R-vs-F`` = the sign-concordance audit) and returns ``{metric: value}`` for
the rows of ``data/validation/targets.yaml``. Pass ranges, tiers and splits are data; nothing here judges.

**Tier R** rows are evaluated at the reference slow state (``gamma = 0``, ``m_ox = s_ER = C = 1``) of the
profile's wild type. Drugs are the clamps of ``data/environments.toml`` (SPEC 4.5).

**Tier F** rows share runs. A run is a :class:`TierFJob` (a piecewise-constant glucose protocol with drug clamps,
the windows to average and an optional binned trace); its result is stored in the content-addressed cache
(``betacell.cache``; key = resolved constants of every segment, protocol, numerics, model version), so a level is
integrated once however many tests read it, in any process and for either profile (the Tier F constants do not
depend on the profile). Jobs that are not cached run in parallel (``options["workers"]``, default 4 processes).
Tier F protocols are registered ``slow``: the scoreboard runs them only with ``include_slow=True``.

Conventions of the Tier F protocols (SPEC 4.2; durations from the registry, ``num.tierF_*``):

* *level*: 60 min at 3 mM from the file's initial conditions, then 80 min at the level, last 30 min averaged
  (the protocol of the regression table). The staircase is the 17 levels of that table, each from the same
  equilibrated state.
* *step with a drug*: 60 min at 3 mM, then 40 min at the test's glucose with the drug clamp; "basal" is the
  last 30 min before the step, "response" the 40 min after it (protocols at 16.7 mM are limited to 40 min after
  the step: F6P has no steady state above 13 mM).

Definitions that the SPEC leaves open are stated in the docstring of the protocol that needs them and are
``ASSUMED``: the spike threshold (F07), the fast-mode scan of ``g_KCa`` (F06), the half-maximal rise times and
the Ca-channel block (F13), the phases of the secretory response (F17), the length of the KCl pulse (F22).
"""
from __future__ import annotations

import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import curve_fit

from ..cache import NpzCache, cache_key
from ..fast import audit as _audit
from ..fast.iom17 import (activity_threshold, initial_state, simulate_tier_f, summarize, tier_f_constants)
from ..fast.protocols import Clamp, Protocol, Segment, drug_clamp, step
from ..fast.reduced import reference_constants, reference_mods, threshold_open_fraction, tier_r
from ..organism.environment import drug_event
from ..params import ParamRegistry, ParamSet, model_version
from ..types import FastOut, Reference
from ..units import MS_PER_MIN, MS_PER_S
from .registry import Measurement, ProtocolContext, protocol

__all__ = ["STAIRCASE_MM", "TierFJob", "TierFRun", "run_tier_f_job", "tier_f_runs", "cached_map", "level_job", "BASAL", "RESPONSE",
           "tier_r_reference", "tier_r_threshold", "hill_fit", "audit_report"]

# ---------------------------------------------------------------------------------------------------------------------
# glucose levels and settings named by the tests of SPEC 9.2 (protocol definitions, not model constants)
# ---------------------------------------------------------------------------------------------------------------------
G_BASAL = 3.0           #: basal glucose of the secretion and pharmacology tests, mM
G_STIM = 16.7           #: stimulatory glucose of F15-F25, mM
G_MID = 11.0            #: glucose of F06, F11-F13, F24, F27, mM
G_HIGH = 25.0           #: glucose of F05, mM
PF_ACTIVE = 0.05        #: active fraction above which a level counts as active (F02, SPEC 4.2 point 4)
PF_CLAMP = 0.7          #: depolarisation clamp of F23 ("PF clamped to 0.7")
F_ATP_F28 = 1.7         #: fold change of the ATP half-inhibition in F28

#: Glucose levels of the Tier F staircase: the rows of the regression table of SPEC 4.2.
STAIRCASE_MM: tuple[float, ...] = (3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 13.0, 15.0, 16.7,
                                   20.0, 25.0)
#: Levels below the staircase that single tests read (F08F: 0 mM; F01: 1 mM).
_LOW_LEVELS: tuple[float, ...] = (0.0, 1.0)

_R_GRID_STEP = 0.05                 # resolution of the Tier R threshold search, mM
_R_GRID = (1.0, 30.0)               # glucose range of the Tier R threshold search and of the Hill fit, mM
_HILL_POINTS = 59                   # 1..30 mM in steps of 0.5 mM (the grid of Appendix B)
_HILL_START = (0.01, 1.0, 8.0, 4.0)  # start of the fit: basal, span, EC50 (mM), Hill coefficient

# Tier F analysis conventions (ASSUMED; see the protocols that use them)
_SPIKE_ONSET_FRACTION = 0.05        # spike threshold: upstroke rate reaches this fraction of its maximum (F07)
_SPIKE_LOOKBACK_MS = 2000.0         # ... searched from this long before the crossing of V_active
_GKCA_SCAN = (0.25, 0.5, 2.0, 4.0)  # fold changes of fastF.g_KCa tried for the fast bursting mode (F06)
_KCL_MIN = 10.0                     # length of the KCl pulse (F22), min
_FIRST_PHASE_MIN = 10.0             # first phase of secretion: the first 10 min after the step (F17)
_NADIR_BY_MIN = 20.0                # the nadir is looked for between the first-phase peak and this time (F17)
_SECOND_PHASE_MIN = (30.0, 40.0)    # second phase: 30-40 min after the step (F17)
_SAMPLE_S = 60.0                    # sampling interval of the secretion trace (perifusion fractions; F17)
_TRACE_S = 1.0                      # bin of the traces used for rise times and peaks (F13, F22)

#: Index of the two summarised windows of every Tier F job: before the step, and the read-out window after it.
BASAL, RESPONSE = 0, 1


# ---------------------------------------------------------------------------------------------------------------------
# Tier R helpers
# ---------------------------------------------------------------------------------------------------------------------
def tier_r_reference(p: ParamSet) -> Reference:
    """The two reference constants Tier R reads (``J_th``, ``K_TJ``; SPEC 4.6 step 1) for a wild-type set."""
    return Reference.build(p.n, 1, **reference_constants(p))


def _tier_r(p: ParamSet, ref: Reference, glucose: Any, *, inc: float = 0.0, pf_clamp: float | None = None) -> FastOut:
    """Tier R at the reference slow state for one parameter row; fields ``(len(glucose), 1)``."""
    if p.n != 1:
        raise ValueError("fast-layer protocols evaluate one cell: p must have one row")
    G = np.atleast_1d(np.asarray(glucose, dtype=np.float64)).reshape(-1, 1)
    return tier_r(G, p, reference_mods(1, 1), inc, ref, pf_clamp=pf_clamp)


def _value(out: FastOut, name: str, index: int = 0) -> float:
    return float(getattr(out, name)[index, 0])


def _with_drug(p: ParamSet, drug: str) -> ParamSet:
    """``p`` under the Tier R clamp of a drug of ``data/environments.toml`` (SPEC 4.5)."""
    event = drug_event(drug)
    return p.replace({event.name: event.value}) if event.kind == "set_param" else p.scale({event.name: event.value})


def tier_r_threshold(p: ParamSet, ref: Reference) -> float:
    """Tier R activity threshold (F02, F03): the lowest glucose on a 0.05 mM grid from 1 to 30 mM above which
    ``PF > 0.05`` at every higher grid point (the metric of SPEC 4.2 point 4); NaN if 30 mM is not active."""
    grid = np.round(np.arange(_R_GRID[0], _R_GRID[1] + 0.5 * _R_GRID_STEP, _R_GRID_STEP), 6)
    return activity_threshold(grid, _tier_r(p, ref, grid).PF[:, 0], PF_ACTIVE)


def hill_fit(p: ParamSet, ref: Reference) -> dict[str, float]:
    """Hill fit of the Tier R granule flux ``GF(G) = b + m G^n / (EC50^n + G^n)`` on 1..30 mM in steps of 0.5 mM
    (F15, F16; the fit of Appendix B): ``{"basal", "span", "EC50", "n", "max"}`` with ``max = b + m``."""
    G = np.linspace(_R_GRID[0], _R_GRID[1], _HILL_POINTS)
    GF = _tier_r(p, ref, G).GF[:, 0]

    def curve(g: np.ndarray, b: float, m: float, ec50: float, n: float) -> np.ndarray:
        return b + m * g ** n / (ec50 ** n + g ** n)

    (b, m, ec50, n), _ = curve_fit(curve, G, GF, p0=_HILL_START)
    return {"basal": float(b), "span": float(m), "EC50": float(ec50), "n": float(n), "max": float(b + m)}


def _model(ctx: ProtocolContext, profile: str | None = None) -> tuple[ParamSet, Reference]:
    """Wild-type parameters and Tier R reference constants of ``profile`` (default: the context's)."""
    registry = ctx.registry() if profile in (None, ctx.profile) else ParamRegistry.load(profile, calibrated=ctx.calibrated)
    p = registry.defaults()
    return p, tier_r_reference(p)


# ---------------------------------------------------------------------------------------------------------------------
# Tier R protocols
# ---------------------------------------------------------------------------------------------------------------------
@protocol("F02", model="R", profiles=("mouse",))
def f02_threshold_r(ctx: ProtocolContext) -> dict[str, Any]:
    """F02 (Tier R, mouse): glucose threshold of electrical activity."""
    return {"threshold_mM": tier_r_threshold(*_model(ctx))}


@protocol("F03", model="R", profiles=("human",))
def f03_threshold_human(ctx: ProtocolContext) -> dict[str, Any]:
    """F03 (Tier R, human): threshold, and its distance below the mouse threshold of F02."""
    human, mouse = tier_r_threshold(*_model(ctx)), tier_r_threshold(*_model(ctx, "mouse"))
    return {"threshold_mM": human, "threshold_below_mouse_mM": mouse - human}


def _pf_metrics(pf: Mapping[float, float]) -> dict[str, Any]:
    """Rows of F04 from ``{glucose: PF}`` at 7, 8, 9, 11, 15 mM."""
    series = [pf[g] for g in (7.0, 9.0, 11.0, 15.0)]
    return {"PF_increasing_7_9_11_15": bool(all(b > a for a, b in zip(series, series[1:]))),
            "PF_7mM": pf[7.0], "PF_8mM": pf[8.0], "PF_11mM": pf[11.0]}


@protocol("F04", model="R", profiles=("mouse",))
def f04_active_fraction_r(ctx: ProtocolContext) -> dict[str, Any]:
    """F04 (Tier R): active fraction at 7, 8, 9, 11, 15 mM."""
    levels = (7.0, 8.0, 9.0, 11.0, 15.0)
    out = _tier_r(*_model(ctx), levels)
    return _pf_metrics({g: _value(out, "PF", i) for i, g in enumerate(levels)})


@protocol("F05", model="R", profiles=("mouse",))
def f05_continuous_r(ctx: ProtocolContext) -> dict[str, Any]:
    """F05 (Tier R): active fraction at 25 mM (continuous activity)."""
    return {"PF_25mM": _value(_tier_r(*_model(ctx), G_HIGH), "PF")}


@protocol("F08", model="R", profiles=("mouse",))
def f08_katp_zero_glucose_r(ctx: ProtocolContext) -> dict[str, Any]:
    """F08 (Tier R): K(ATP) conductance at 0 mM, ``fast.gbar_KATP_nS * gbar_KATP * o(0)``."""
    p, ref = _model(ctx)
    return {"gKATP_0mM_nS": p.scalar("fast.gbar_KATP_nS") * p.scalar("fast.gbar_KATP") * _value(_tier_r(p, ref, 0.0), "o")}


@protocol("F09", model="R", profiles=("mouse",))
def f09_katp_at_threshold_r(ctx: ProtocolContext) -> dict[str, Any]:
    """F09 (Tier R): the threshold conductance ``o_th`` of (R4) relative to the open fraction at 0 mM."""
    p, ref = _model(ctx)
    return {"gKATP_threshold_over_max": float(threshold_open_fraction(p, ref)[0, 0]) / _value(_tier_r(p, ref, 0.0), "o")}


@protocol("F11", model="R")
def f11_mean_calcium(ctx: ProtocolContext) -> dict[str, Any]:
    """F11 (Tier R): mean cytosolic Ca at 3 mM, its fold at 11 and 15 mM, and its maximum over 11-15 mM."""
    p, ref = _model(ctx)
    high = np.arange(11.0, 15.0 + 0.25, 0.5)
    basal = _value(_tier_r(p, ref, G_BASAL), "c")
    c = _tier_r(p, ref, high).c[:, 0]
    return {"Ca_3mM_uM": basal, "Ca_fold_11mM": float(c[0]) / basal, "Ca_fold_15mM": float(c[-1]) / basal,
            "Ca_max_11_to_15mM_uM": float(c.max())}


@protocol("F12", model="R")
def f12_er_calcium(ctx: ProtocolContext) -> dict[str, Any]:
    """F12 (Tier R): ER Ca at 11 mM and its excess over 3 mM."""
    out = _tier_r(*_model(ctx), (G_BASAL, G_MID))
    return {"CaER_11mM_uM": _value(out, "c_er", 1), "CaER_11_minus_3mM_uM": _value(out, "c_er", 1) - _value(out, "c_er", 0)}


@protocol("F15", model="R", profiles=("mouse",))
def f15_dose_response_mouse(ctx: ProtocolContext) -> dict[str, Any]:
    """F15 (Tier R, mouse): Hill fit of the granule flux and the stimulated / basal ratio."""
    p, ref = _model(ctx)
    fit = hill_fit(p, ref)
    out = _tier_r(p, ref, (G_BASAL, G_STIM))
    return {"GF_EC50_mM": fit["EC50"], "GF_hill_n": fit["n"], "GF_16p7_over_3mM": _value(out, "GF", 1) / _value(out, "GF", 0)}


@protocol("F16", model="R", profiles=("human",))
def f16_dose_response_human(ctx: ProtocolContext) -> dict[str, Any]:
    """F16 (Tier R, human): Hill fit, EC50 against the mouse profile, fitted maximal rate relative to mouse."""
    human, mouse = hill_fit(*_model(ctx)), hill_fit(*_model(ctx, "mouse"))
    at_stim = _value(_tier_r(*_model(ctx), G_STIM), "GF") / _value(_tier_r(*_model(ctx, "mouse"), G_STIM), "GF")
    return {"GF_EC50_mM": human["EC50"], "GF_EC50_below_mouse_mM": mouse["EC50"] - human["EC50"],
            "GF_hill_n": human["n"],
            "GF_max_over_mouse": Measurement(human["max"] / mouse["max"],
                                             f"fitted maxima {human['max']:.3f} / {mouse['max']:.3f} granules/min/cell; "
                                             f"the ratio at 16.7 mM is {at_stim:.3f} by the unit choice of isr_scale")}


@protocol("F18", model="R")
def f18_sustained_secretion(ctx: ProtocolContext) -> dict[str, Any]:
    """F18 (Tier R): granule flux at 16.7 mM, granules/min/cell."""
    return {"GF_16p7mM": _value(_tier_r(*_model(ctx), G_STIM), "GF")}


@protocol("F20", model="R")
def f20_diazoxide_r(ctx: ProtocolContext) -> dict[str, Any]:
    """F20 (Tier R): secretion at 16.7 mM with diazoxide relative to basal secretion at 3 mM."""
    p, ref = _model(ctx)
    return {"secretion_over_basal": _value(_tier_r(_with_drug(p, "diazoxide"), ref, G_STIM), "GF")
            / _value(_tier_r(p, ref, G_BASAL), "GF")}


@protocol("F21", model="R")
def f21_sulfonylurea_r(ctx: ProtocolContext) -> dict[str, Any]:
    """F21 (Tier R): sulfonylurea at 3 mM: active fraction, secretion against basal and against 16.7 mM."""
    p, ref = _model(ctx)
    drug = _tier_r(_with_drug(p, "sulfonylurea"), ref, G_BASAL)
    control = _tier_r(p, ref, (G_BASAL, G_STIM))
    return {"PF_3mM_drug": _value(drug, "PF"), "secretion_over_basal": _value(drug, "GF") / _value(control, "GF", 0),
            "secretion_over_16p7mM": _value(drug, "GF") / _value(control, "GF", 1)}


@protocol("F23", model="R")
def f23_amplification(ctx: ProtocolContext) -> dict[str, Any]:
    """F23 (Tier R): diazoxide with the active fraction clamped to 0.7 (high K): secretion at 16.7 over 3 mM,
    i.e. the metabolic amplification at fixed Ca."""
    p, ref = _model(ctx)
    out = _tier_r(_with_drug(p, "diazoxide"), ref, (G_BASAL, G_STIM), pf_clamp=PF_CLAMP)
    return {"secretion_16p7_over_3mM": _value(out, "GF", 1) / _value(out, "GF", 0)}


@protocol("F24", model="R")
def f24_thapsigargin_r(ctx: ProtocolContext) -> dict[str, Any]:
    """F24 (Tier R): thapsigargin at 11 mM: ER Ca and cytosolic Ca relative to control."""
    p, ref = _model(ctx)
    drug, control = _tier_r(_with_drug(p, "thapsigargin"), ref, G_MID), _tier_r(p, ref, G_MID)
    return {"CaER_over_control": _value(drug, "c_er") / _value(control, "c_er"),
            "Ca_over_control": _value(drug, "c") / _value(control, "c")}


@protocol("F25", model="R", profiles=("mouse",))
def f25_nifedipine_r(ctx: ProtocolContext) -> dict[str, Any]:
    """F25 (Tier R): secretion at 16.7 mM with nifedipine relative to control."""
    p, ref = _model(ctx)
    return {"secretion_over_control": _value(_tier_r(_with_drug(p, "nifedipine"), ref, G_STIM), "GF")
            / _value(_tier_r(p, ref, G_STIM), "GF")}


@protocol("F27", model="R")
def f27_incretin(ctx: ProtocolContext) -> dict[str, Any]:
    """F27 (Tier R): secretion with the incretin state on (``inc = 1``) over off, at 11 and 3 mM."""
    p, ref = _model(ctx)
    levels = (G_BASAL, G_MID)
    on, off = _tier_r(p, ref, levels, inc=1.0), _tier_r(p, ref, levels)
    return {"incretin_fold_3mM": _value(on, "GF", 0) / _value(off, "GF", 0),
            "incretin_fold_11mM": _value(on, "GF", 1) / _value(off, "GF", 1)}


@protocol("F28", model="R", profiles=("mouse",))
def f28_threshold_shift(ctx: ProtocolContext) -> dict[str, Any]:
    """F28 (Tier R): shift of the activity threshold with ``fast.f_ATP`` x1.7."""
    p, ref = _model(ctx)
    return {"threshold_shift_mM": tier_r_threshold(p.scale({"fast.f_ATP": F_ATP_F28}), ref) - tier_r_threshold(p, ref)}


# ---------------------------------------------------------------------------------------------------------------------
# Tier F: jobs, cache, parallel execution
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TierFJob:
    """One Tier F run and what to keep of it.

    ``segments`` is the protocol (glucose, minutes, drug clamps) from the file's initial conditions; ``mods``
    are multipliers on constants for the whole run; ``windows`` are ``(from, to)`` minutes of protocol time, each
    summarised with ``iom17.summarize``; ``trace`` is a ``(from, to)`` window whose time course is kept as means
    over bins of ``trace_bin_s`` seconds (``V``, ``c``, ``ATP_ADP``, ``ISR``).
    """

    name: str
    segments: tuple[Segment, ...]
    windows: tuple[tuple[float, float], ...]
    secretion: str = "published"
    mods: tuple[tuple[str, float], ...] = ()
    trace: tuple[float, float] | None = None
    trace_bin_s: float = _TRACE_S

    @property
    def protocol(self) -> Protocol:
        return Protocol(self.segments, name=self.name)


class TierFRun:
    """Stored result of a :class:`TierFJob`: window summaries and the binned trace."""

    def __init__(self, arrays: Mapping[str, np.ndarray]) -> None:
        self._arrays = arrays

    def w(self, window: int, key: str) -> float:
        """Summary ``key`` (a key of ``iom17.summarize``, or ``spike_threshold_mV``) of window ``window``."""
        return float(self._arrays[f"w{window}__{key}"])

    def trace(self, name: str) -> np.ndarray:
        """Binned trace ``t_min`` (bin centres, protocol minutes), ``V``, ``c``, ``ATP_ADP`` or ``ISR``."""
        return np.asarray(self._arrays[f"trace__{name}"], dtype=np.float64)


def _spike_threshold(t_ms: np.ndarray, V: np.ndarray, V_active: float, gap_ms: float) -> float:
    """Spike threshold (F07; ``ASSUMED`` definition): the potential at which the upstroke of the first spike of a
    burst reaches 5% of its maximal rate of rise, searched from 2 s before the spike crosses ``V_active``; median
    over the bursts of the window. NaN without a burst."""
    active = V > V_active
    change = np.diff(active.astype(np.int8))
    ups, downs = np.flatnonzero(change > 0), np.flatnonzero(change < 0)
    found = []
    for up in ups:
        before = downs[downs < up]
        silent_since = t_ms[before[-1]] if before.size else t_ms[0]
        if t_ms[up] - silent_since <= gap_ms:
            continue                                        # a spike inside a burst
        after = downs[downs > up]
        stop = int(after[0]) + 1 if after.size else V.shape[0]
        peak = up + int(np.argmax(V[up:stop]))
        start = int(np.searchsorted(t_ms, t_ms[up] - _SPIKE_LOOKBACK_MS))
        if peak - start < 3:
            continue
        rate = np.gradient(V[start:peak + 1], t_ms[start:peak + 1])
        onset = int(np.argmax(rate >= _SPIKE_ONSET_FRACTION * rate.max()))
        found.append(float(V[start + onset]))
    return float(np.median(found)) if found else float("nan")


def _binned(t_ms: np.ndarray, x: np.ndarray, edges_ms: np.ndarray) -> np.ndarray:
    """Time averages of ``x`` over the bins ``edges_ms`` (trapezoid rule on the solver's points)."""
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (x[1:] + x[:-1]) * np.diff(t_ms))])
    return np.diff(np.interp(edges_ms, t_ms, cum)) / np.diff(edges_ms)


def run_tier_f_job(pF: ParamSet, job: TierFJob) -> dict[str, np.ndarray]:
    """Integrate ``job`` and return its stored result (the arrays behind :class:`TierFRun`)."""
    starts = [w[0] for w in job.windows] + ([job.trace[0]] if job.trace else [])
    res = simulate_tier_f(pF, job.protocol, secretion=job.secretion, mods=dict(job.mods), record_from_min=min(starts))
    gap_ms = res.burst_gap_s * MS_PER_S
    out: dict[str, np.ndarray] = {}
    for i, window in enumerate(job.windows):
        for key, value in summarize(res, window).items():
            out[f"w{i}__{key}"] = np.float64(value)
        a, b = (int(np.searchsorted(res.t_ms, t * MS_PER_MIN, side=side)) for t, side in zip(window, ("left", "right")))
        out[f"w{i}__spike_threshold_mV"] = np.float64(_spike_threshold(res.t_ms[a:b], res["V"][a:b], res.V_active, gap_ms))
    if job.trace is not None:
        t0, t1 = (t * MS_PER_MIN for t in job.trace)
        bin_ms = job.trace_bin_s * MS_PER_S
        edges = t0 + bin_ms * np.arange(int(round((t1 - t0) / bin_ms)) + 1)
        a, b = int(np.searchsorted(res.t_ms, t0, side="left")), int(np.searchsorted(res.t_ms, t1, side="right"))
        t = res.t_ms[a:b]
        alg = res.algebraic(a, b)
        out["trace__t_min"] = 0.5 * (edges[1:] + edges[:-1]) / MS_PER_MIN
        out["trace__V"] = _binned(t, res["V"][a:b], edges)
        out["trace__c"] = _binned(t, res["c"][a:b], edges)
        out["trace__ATP_ADP"] = _binned(t, alg["ATP"] / res["ADP"][a:b], edges)
        out["trace__ISR"] = _binned(t, alg["ISR"], edges)
    return out


def _job_key(pF: ParamSet, job: TierFJob) -> str:
    """Cache key of a job: everything its result depends on."""
    segments = [(seg.minutes, tier_f_constants(pF, seg.glucose_mM, secretion=job.secretion, mods=dict(job.mods),
                                               clamps=seg.clamps)) for seg in job.segments]
    return cache_key("tierF-job/1", model_version(), segments, initial_state(pF), _numerics(pF),
                     [list(w) for w in job.windows], None if job.trace is None else list(job.trace), job.trace_bin_s)


def _numerics(pF: ParamSet) -> dict[str, float]:
    return {name: pF.scalar(name) for name in ("num.tierF_rtol", "num.tierF_atol", "num.tierF_max_step_ms",
                                               "num.tierF_V_active", "num.tierF_burst_gap_s")}


def _level_key(pF: ParamSet, spec: _audit.LevelSpec) -> str:
    """Cache key of an audit level (``fast.audit.run_level``)."""
    clamps = tuple(Clamp("set_param", name, value) for name, value in spec.set)
    constants = [tier_f_constants(pF, g, mods=dict(spec.scale), clamps=clamps)
                 for g in (pF.scalar("num.tierF_G_basal"), spec.glucose_mM)]
    durations = {name: pF.scalar(name) for name in ("num.tierF_equil_min", "num.tierF_level_min", "num.tierF_window_min")}
    return cache_key("tierF-audit-level/1", model_version(), constants, initial_state(pF), _numerics(pF), durations)


def _call(job: tuple[Callable[[ParamSet, Any], Mapping[str, Any]], ParamSet, Any]) -> dict[str, np.ndarray]:
    fn, pF, item = job
    return {key: np.asarray(value, dtype=np.float64) for key, value in fn(pF, item).items()}


def cached_map(fn: Callable[[ParamSet, Any], Mapping[str, Any]], pF: ParamSet, items: Sequence[Any],
               key_fn: Callable[[ParamSet, Any], str], *, workers: int = 4,
               cache: NpzCache | None = None) -> list[dict[str, np.ndarray]]:
    """``fn(pF, item)`` for every item through the content-addressed cache; misses run in ``workers`` spawned
    processes (``fn`` must be a module-level function). Items with equal keys are computed once."""
    cache = NpzCache() if cache is None else cache
    keys = [key_fn(pF, item) for item in items]
    missing: dict[str, Any] = {}
    for key, item in zip(keys, items):
        if key not in cache and key not in missing:
            missing[key] = item
    if missing:
        jobs = [(fn, pF, item) for item in missing.values()]
        n_proc = min(max(int(workers), 1), len(jobs), os.cpu_count() or 1)
        if n_proc <= 1:
            results = [_call(job) for job in jobs]
        else:
            with ProcessPoolExecutor(max_workers=n_proc, mp_context=multiprocessing.get_context("spawn")) as pool:
                results = list(pool.map(_call, jobs))
        for key, result in zip(missing, results):
            cache.put(key, result)
    return [cache.get(key) for key in keys]


def _options(ctx: ProtocolContext) -> tuple[int, NpzCache]:
    """Worker count and cache of a run: ``options["workers"]`` (default 4), ``options["cache_dir"]``."""
    root = ctx.options.get("cache_dir")
    return int(ctx.options.get("workers", 4)), NpzCache(root) if root is not None else NpzCache()


def tier_f_runs(ctx: ProtocolContext, jobs: Sequence[TierFJob]) -> list[TierFRun]:
    """Results of ``jobs`` for the context's Tier F constants (cached; misses in parallel)."""
    workers, cache = _options(ctx)
    return [TierFRun(arrays) for arrays in cached_map(run_tier_f_job, ctx.params(), jobs, _job_key,
                                                       workers=workers, cache=cache)]


# ---------------------------------------------------------------------------------------------------------------------
# Tier F: the shared runs
# ---------------------------------------------------------------------------------------------------------------------
def level_job(pF: ParamSet, glucose_mM: float, *, drug: str | None = None, mods: Mapping[str, float] | None = None,
              name: str = "") -> TierFJob:
    """The level protocol of SPEC 4.2: equilibration at 3 mM, 80 min at ``glucose_mM`` (with ``drug`` during the
    level). Windows: ``BASAL`` = last 30 min of the equilibration, ``RESPONSE`` = last 30 min of the level."""
    proto = step(pF.scalar("num.tierF_G_basal"), glucose_mM, pF, post_min=pF.scalar("num.tierF_level_min"))
    window = pF.scalar("num.tierF_window_min")
    if drug is not None:
        proto = proto.with_clamp(drug_clamp(drug), from_min=proto.boundaries_min[1])
    return TierFJob(name or f"level {glucose_mM:g} mM", proto.segments, (proto.window(0, window), proto.window(1, window)),
                    mods=tuple(sorted((mods or {}).items())))


def _step_job(pF: ParamSet, glucose_mM: float, name: str, *, drug: str | None = None, post_min: float | None = None,
              secretion: str = "published", trace_bin_s: float | None = None) -> TierFJob:
    """A step from 3 mM with an optional drug from the step on. Windows: ``BASAL`` = last 30 min before the step,
    ``RESPONSE`` = the whole period after the step. ``post_min`` defaults to ``num.tierF_step_max_min`` (40 min). With
    ``trace_bin_s`` the trace runs from 5 min before the step to the end."""
    post = pF.scalar("num.tierF_step_max_min") if post_min is None else float(post_min)
    proto = step(pF.scalar("num.tierF_G_basal"), glucose_mM, pF, post_min=post)
    t_step = proto.boundaries_min[1]
    if drug is not None:
        proto = proto.with_clamp(drug_clamp(drug), from_min=t_step)
    trace = None if trace_bin_s is None else (t_step - 5.0, proto.total_min)
    return TierFJob(name, proto.segments, (proto.window(0, pF.scalar("num.tierF_window_min")), proto.window(1)),
                    secretion=secretion, trace=trace, trace_bin_s=_TRACE_S if trace_bin_s is None else trace_bin_s)


def _staircase(ctx: ProtocolContext) -> dict[float, TierFRun]:
    """``{glucose: run}`` for the staircase of SPEC 4.2 and the two low levels (one parallel batch)."""
    pF = ctx.params()
    levels = _LOW_LEVELS + STAIRCASE_MM
    return dict(zip(levels, tier_f_runs(ctx, [level_job(pF, g) for g in levels])))


def _pharmacology_jobs(pF: ParamSet) -> dict[str, TierFJob]:
    """The step and drug runs of F06, F13, F17, F20-F25 by name."""
    level_min = pF.scalar("num.tierF_level_min")
    blocked = step(pF.scalar("num.tierF_G_basal"), G_MID, pF, post_min=level_min).with_clamp(
        Clamp("set_param", "fastF.g_Ca", 0.0))
    window = pF.scalar("num.tierF_window_min")
    jobs = {
        "step11": _step_job(pF, G_MID, "step 3 -> 11 mM", post_min=level_min, trace_bin_s=_TRACE_S),
        "step11_blocked": TierFJob("step 3 -> 11 mM, Ca channels blocked", blocked.segments,
                                   (blocked.window(0, window), blocked.window(1, window))),
        "gsis": _step_job(pF, G_STIM, "step 3 -> 16.7 mM (gsis)", secretion="gsis", trace_bin_s=_SAMPLE_S),
        "control": _step_job(pF, G_STIM, "step 3 -> 16.7 mM"),
        "diazoxide": _step_job(pF, G_STIM, "step 3 -> 16.7 mM + diazoxide", drug="diazoxide"),
        "nifedipine": _step_job(pF, G_STIM, "step 3 -> 16.7 mM + nifedipine", drug="nifedipine"),
        "sulfonylurea": _step_job(pF, G_BASAL, "3 mM + sulfonylurea", drug="sulfonylurea"),
        "kcl": _step_job(pF, G_BASAL, "3 mM + KCl", drug="kcl", post_min=_KCL_MIN, trace_bin_s=_TRACE_S),
        "thapsigargin": level_job(pF, G_MID, drug="thapsigargin", name="11 mM + thapsigargin"),
    }
    for fold in _GKCA_SCAN:
        jobs[f"gKCa x{fold:g}"] = level_job(pF, G_MID, mods={"g_KCa": fold}, name=f"11 mM, g_KCa x{fold:g}")
    return jobs


def _pharmacology(ctx: ProtocolContext) -> dict[str, TierFRun]:
    """``{name: run}`` of :func:`_pharmacology_jobs` (one parallel batch, shared by the pharmacology tests)."""
    jobs = _pharmacology_jobs(ctx.params())
    return dict(zip(jobs, tier_f_runs(ctx, list(jobs.values()))))


# ---------------------------------------------------------------------------------------------------------------------
# Tier F protocols
# ---------------------------------------------------------------------------------------------------------------------
@protocol("F01", model="F", profiles=("mouse",), slow=True)
def f01_silent_at_basal(ctx: ProtocolContext) -> dict[str, Any]:
    """F01 (Tier F): mean potential and number of spikes over the last 30 min of the level protocol at 3 and
    1 mM (the 3 mM value is the row of the regression table of SPEC 4.2)."""
    runs = _staircase(ctx)
    return {"V_mean_3mM_mV": runs[3.0].w(RESPONSE, "V_mean"), "n_spikes_3mM": runs[3.0].w(RESPONSE, "n_spikes"),
            "V_mean_1mM_mV": runs[1.0].w(RESPONSE, "V_mean"), "n_spikes_1mM": runs[1.0].w(RESPONSE, "n_spikes")}


def _staircase_threshold(runs: Mapping[float, TierFRun]) -> float:
    return activity_threshold(STAIRCASE_MM, [runs[g].w(RESPONSE, "PF") for g in STAIRCASE_MM], PF_ACTIVE)


@protocol("F02", model="F", profiles=("mouse",), slow=True)
def f02_threshold_f(ctx: ProtocolContext) -> dict[str, Any]:
    """F02 (Tier F): lowest staircase level above which ``PF > 0.05`` at every higher level."""
    runs = _staircase(ctx)
    pf = ", ".join(f"{g:g}: {runs[g].w(RESPONSE, 'PF'):.3f}" for g in STAIRCASE_MM)
    return {"threshold_mM": Measurement(_staircase_threshold(runs), f"PF by level (mM): {pf}")}


@protocol("F04", model="F", profiles=("mouse",), slow=True)
def f04_active_fraction_f(ctx: ProtocolContext) -> dict[str, Any]:
    """F04 (Tier F): active fraction at 7, 8, 9, 11, 15 mM of the staircase."""
    runs = _staircase(ctx)
    return _pf_metrics({g: runs[g].w(RESPONSE, "PF") for g in (7.0, 8.0, 9.0, 11.0, 15.0)})


@protocol("F05", model="F", profiles=("mouse",), slow=True)
def f05_continuous_f(ctx: ProtocolContext) -> dict[str, Any]:
    """F05 (Tier F; registered expected failure): active fraction at 25 mM."""
    return {"PF_25mM": _staircase(ctx)[G_HIGH].w(RESPONSE, "PF")}


@protocol("F06", model="F", profiles=("mouse",), slow=True)
def f06_burst_period(ctx: ProtocolContext) -> dict[str, Any]:
    """F06 (Tier F): burst period at 11 mM with the published constants (slow, glycolytic mode), and in the fast
    mode "switchable by ``g_KCa``": ``fastF.g_KCa`` is scaled by 0.25, 0.5, 2 and 4 (``ASSUMED`` scan) and the
    shortest burst period found is reported, so the row fails if no scanned value reaches the fast mode."""
    slow = _staircase(ctx)[G_MID].w(RESPONSE, "period_s")
    runs = _pharmacology(ctx)
    periods = {fold: runs[f"gKCa x{fold:g}"].w(RESPONSE, "period_s") for fold in _GKCA_SCAN}
    finite = [v for v in periods.values() if math.isfinite(v)]
    note = "period by g_KCa fold: " + ", ".join(f"x{fold:g}: {v:.0f} s" for fold, v in periods.items())
    return {"period_slow_s": slow, "period_fast_s": Measurement(min(finite) if finite else None, note)}


@protocol("F07", model="F", profiles=("mouse",), slow=True)
def f07_spike_shape(ctx: ProtocolContext) -> dict[str, Any]:
    """F07 (Tier F): spike threshold and spike peak at 11 mM. Peak = highest potential of the window; threshold
    = potential at which the upstroke of the first spike of a burst reaches 5% of its maximal rate of rise
    (``ASSUMED`` definition, median over the bursts of the window)."""
    run = _staircase(ctx)[G_MID]
    return {"spike_threshold_mV": run.w(RESPONSE, "spike_threshold_mV"), "spike_peak_mV": run.w(RESPONSE, "V_max")}


@protocol("F08F", model="F", profiles=("mouse",), slow=True)
def f08f_katp_zero_glucose(ctx: ProtocolContext) -> dict[str, Any]:
    """F08F (Tier F; registered expected failure): mean K(ATP) conductance at 0 mM, nS."""
    return {"gKATP_0mM_nS": _staircase(ctx)[0.0].w(RESPONSE, "g_KATP") / 1000.0}


@protocol("F09F", model="F", profiles=("mouse",), slow=True)
def f09f_katp_at_threshold(ctx: ProtocolContext) -> dict[str, Any]:
    """F09F (Tier F; registered expected failure): mean K(ATP) conductance at the Tier F threshold level (F02)
    relative to that at 0 mM."""
    runs = _staircase(ctx)
    threshold = _staircase_threshold(runs)
    if not math.isfinite(threshold):
        return {"gKATP_threshold_over_max": Measurement(None, "Tier F has no activity threshold on the staircase")}
    return {"gKATP_threshold_over_max": Measurement(runs[threshold].w(RESPONSE, "g_KATP") / runs[0.0].w(RESPONSE, "g_KATP"),
                                                    f"threshold level {threshold:g} mM")}


def _first_rise(t: np.ndarray, x: np.ndarray, t_step: float, baseline: float) -> float:
    """Time (same unit as ``t``, after ``t_step``) at which ``x`` first rises through the half-maximal level
    ``baseline + 0.5 (max after the step - baseline)``: the first point at or above the level that follows a point
    below it; 0 if ``x`` is never below the level after the step. NaN if there is no rise."""
    after = t >= t_step
    ta, xa = t[after], x[after]
    peak = float(xa.max())
    if not peak > baseline:
        return float("nan")
    above = xa >= baseline + 0.5 * (peak - baseline)
    below = np.flatnonzero(~above)
    if below.size == 0:
        return 0.0
    crossing = np.flatnonzero(above[below[0]:])
    return float(ta[below[0] + crossing[0]] - t_step) if crossing.size else float("nan")


@protocol("F13", model="F", slow=True)
def f13_atp_leads_calcium(ctx: ProtocolContext) -> dict[str, Any]:
    """F13 (Tier F): step 3 -> 11 mM.

    ``t_Ca_rise_minus_t_ATP_ADP_rise_s``: for cytosolic Ca and for ATP/ADP (1-s means), the time after the step
    at which the signal first rises through the level half-way between its mean over the last 30 min before the
    step and its maximum after the step; Ca minus ATP/ADP. The published model oscillates below threshold at
    3 mM (ATP/ADP 1.97-2.15) and its mean ATP/ADP does not rise with glucose (SPEC 4.2 point 5), so the "rise"
    measured here is the oscillation upstroke that triggers the first burst.

    ``dATP_ADP_Ca_blocked``: the same protocol with ``fastF.g_Ca = 0`` throughout (blocked before and after the
    step): mean ATP/ADP over the last 30 min at 11 mM minus the last 30 min at 3 mM.
    """
    pF = ctx.params()
    runs = _pharmacology(ctx)
    run, blocked = runs["step11"], runs["step11_blocked"]
    t_step = pF.scalar("num.tierF_equil_min")
    t = run.trace("t_min")
    t_ca = _first_rise(t, run.trace("c"), t_step, run.w(BASAL, "c_mean")) * 60.0
    t_ar = _first_rise(t, run.trace("ATP_ADP"), t_step, run.w(BASAL, "ATP_ADP")) * 60.0
    change = blocked.w(RESPONSE, "ATP_ADP") - blocked.w(BASAL, "ATP_ADP")
    return {
        "t_Ca_rise_minus_t_ATP_ADP_rise_s": Measurement(
            t_ca - t_ar, f"half-maximal rise after the step: Ca {t_ca:.0f} s, ATP/ADP {t_ar:.0f} s; mean ATP/ADP "
                         f"{run.w(BASAL, 'ATP_ADP'):.3f} at 3 mM, {run.w(RESPONSE, 'ATP_ADP'):.3f} over the 80 min at 11 mM"),
        "dATP_ADP_Ca_blocked": Measurement(
            change, f"g_Ca = 0 throughout: ATP/ADP {blocked.w(BASAL, 'ATP_ADP'):.4f} at 3 mM, {blocked.w(RESPONSE, 'ATP_ADP'):.4f} "
                    f"at 11 mM; cytosolic Ca {blocked.w(RESPONSE, 'c_mean'):.1e} uM (PDH flux needs Ca)"),
    }


@protocol("F17", model="F", profiles=("mouse",), slow=True)
def f17_biphasic_secretion(ctx: ProtocolContext) -> dict[str, Any]:
    """F17 (Tier F, ``secretion="gsis"``): step 3 -> 16.7 mM for 40 min; ``ISR_F`` sampled as 1-min means.

    ``ASSUMED`` reading of the phases: first-phase peak = the highest sample within the first 10 min after the
    step; nadir = the lowest sample between that peak and 20 min; second phase = mean over 30-40 min; basal = mean
    over the last 30 min before the step. Times are bin centres, minutes after the step. A response that keeps
    rising puts the "peak" at the end of the first phase and fails the peak-time window.
    """
    pF = ctx.params()
    run = _pharmacology(ctx)["gsis"]
    t = run.trace("t_min") - pF.scalar("num.tierF_equil_min")
    isr = run.trace("ISR")
    first = np.flatnonzero((t > 0.0) & (t <= _FIRST_PHASE_MIN))
    peak = int(first[np.argmax(isr[first])])
    later = np.flatnonzero((t > t[peak]) & (t <= _NADIR_BY_MIN))
    nadir = int(later[np.argmin(isr[later])])
    second = float(isr[(t > _SECOND_PHASE_MIN[0]) & (t <= _SECOND_PHASE_MIN[1])].mean())
    basal = run.w(BASAL, "ISR")
    samples = ", ".join(f"{v:.0f}" for v in isr[(t > 0.0) & (t <= _NADIR_BY_MIN)])
    return {
        "t_first_peak_min": Measurement(float(t[peak]), f"ISR_F by minute 1..20 after the step: {samples}"),
        "t_nadir_min": float(t[nadir]),
        "nadir_over_peak": float(isr[nadir] / isr[peak]),
        "second_phase_over_basal": Measurement(second / basal, f"basal {basal:.1f}, 30-40 min {second:.1f}"),
    }


@protocol("F20", model="F", slow=True)
def f20_diazoxide_f(ctx: ProtocolContext) -> dict[str, Any]:
    """F20 (Tier F): mean ``ISR_F`` over the 40 min at 16.7 mM with diazoxide (``k_tt`` x10) over basal."""
    run = _pharmacology(ctx)["diazoxide"]
    return {"secretion_over_basal": run.w(RESPONSE, "ISR") / run.w(BASAL, "ISR")}


@protocol("F21", model="F", slow=True)
def f21_sulfonylurea_f(ctx: ProtocolContext) -> dict[str, Any]:
    """F21 (Tier F): 40 min at 3 mM with the sulfonylurea clamp: active fraction, mean ``ISR_F`` over basal and
    over the 40-min response to 16.7 mM without drug."""
    runs = _pharmacology(ctx)
    drug, control = runs["sulfonylurea"], runs["control"]
    return {"PF_3mM_drug": drug.w(RESPONSE, "PF"), "secretion_over_basal": drug.w(RESPONSE, "ISR") / drug.w(BASAL, "ISR"),
            "secretion_over_16p7mM": Measurement(drug.w(RESPONSE, "ISR") / control.w(RESPONSE, "ISR"),
                                                 f"ISR_F {drug.w(RESPONSE, 'ISR'):.0f} with the drug at 3 mM, "
                                                 f"{control.w(RESPONSE, 'ISR'):.0f} at 16.7 mM (PF {control.w(RESPONSE, 'PF'):.2f})")}


@protocol("F22", model="F", slow=True)
def f22_kcl(ctx: ProtocolContext) -> dict[str, Any]:
    """F22 (Tier F): 10 min of KCl 30 mM (``K_o = 30``) at 3 mM (``ASSUMED`` pulse length): mean potential and
    mean Ca of the pulse (Ca relative to basal), and ``ISR_F`` at the end of the pulse relative to its peak
    (1-s means). The published set does not bound Ca under sustained depolarisation (``iom17`` module notes)."""
    pF = ctx.params()
    run = _pharmacology(ctx)["kcl"]
    t = run.trace("t_min") - pF.scalar("num.tierF_equil_min")
    isr = run.trace("ISR")[t > 0.0]
    return {"V_mean_mV": run.w(RESPONSE, "V_mean"),
            "Ca_over_basal": Measurement(run.w(RESPONSE, "c_mean") / run.w(BASAL, "c_mean"),
                                         f"cytosolic Ca reaches {run.w(RESPONSE, 'c_max'):.0f} uM within the pulse (unbounded)"),
            "secretion_late_over_peak": float(isr[-1] / isr.max())}


@protocol("F24", model="F", slow=True)
def f24_thapsigargin_f(ctx: ProtocolContext) -> dict[str, Any]:
    """F24 (Tier F): level protocol at 11 mM with thapsigargin (``nu_SERCA`` x0.02) during the level: ER Ca and
    cytosolic Ca over the last 30 min relative to the control level."""
    drug, control = _pharmacology(ctx)["thapsigargin"], _staircase(ctx)[G_MID]
    return {"CaER_over_control": drug.w(RESPONSE, "c_er_mean") / control.w(RESPONSE, "c_er_mean"),
            "Ca_over_control": drug.w(RESPONSE, "c_mean") / control.w(RESPONSE, "c_mean")}


@protocol("F25", model="F", profiles=("mouse",), slow=True)
def f25_nifedipine_f(ctx: ProtocolContext) -> dict[str, Any]:
    """F25 (Tier F): mean ``ISR_F`` over the 40 min at 16.7 mM with nifedipine (``g_Ca`` x0.1) over control."""
    runs = _pharmacology(ctx)
    return {"secretion_over_control": runs["nifedipine"].w(RESPONSE, "ISR") / runs["control"].w(RESPONSE, "ISR")}


# ---------------------------------------------------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------------------------------------------------
def audit_report(ctx: ProtocolContext) -> _audit.AuditReport:
    """The sign-concordance audit of SPEC 4.2 for the context's profile, with cached Tier F levels."""
    p, ref = _model(ctx)
    workers, cache = _options(ctx)

    def levels(pF: ParamSet, specs: Sequence[_audit.LevelSpec]) -> list[dict[str, float]]:
        return [{key: float(value) for key, value in arrays.items()}
                for arrays in cached_map(_audit.run_level, pF, specs, _level_key, workers=workers, cache=cache)]

    return _audit.sign_concordance(p, ref, level_runner=levels)


@protocol("AUD", model="R-vs-F", profiles=("mouse",), slow=True)
def aud_sign_concordance(ctx: ProtocolContext) -> dict[str, Any]:
    """AUD: number of (handle, glucose, read-out) comparisons whose signs differ between Tier R and Tier F
    (``fast/audit.py``; signs in {-1, 0, +1}, so a response that only one tier has counts)."""
    report = audit_report(ctx)

    def listing(kind: str) -> str:
        handles = report.discordant_handles((kind,))
        return "; ".join(f"{handle.split('.', 1)[1]} [{', '.join(labels)}]" for handle, labels in handles.items()) or "none"

    note = (f"{report.n_checked} comparisons; opposite direction {len(report.opposite)}: {listing('opposite')}. "
            f"Tier F moves, Tier R silent {len(report.of('r_silent'))}: {listing('r_silent')}. "
            f"Tier R moves, Tier F silent {len(report.of('f_silent'))}: {listing('f_silent')}")
    return {"n_sign_mismatches": Measurement(report.n_sign_mismatches, note)}
