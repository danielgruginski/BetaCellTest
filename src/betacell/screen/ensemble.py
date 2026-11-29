"""Background ensembles of "virtual individuals" and robustness of calls (SPEC 7.7): :func:`build_ensemble`.

**Background.** Every registry parameter with ``ensemble: true`` gets a lognormal prior centred on its registry
value, with a geometric SD set by its provenance tag (``SRC-FILE`` 1.15, ``SNIPPET`` / ``DERIVED`` 1.3,
``RECALLED`` / ``ASSUMED`` / ``CAL`` 1.5; the registry may override) and truncated to the parameter's hard bounds
(a draw is mapped through the quantile function of the truncated prior, so no probability mass piles up on a
bound). Candidates come from a scrambled Sobol design (named stream ``"background"``) in blocks of
:data:`DESIGN_BLOCK` points; inside a block every column is re-paired with the candidates by its own permutation,
as ``genes/sampling.py`` does for the effect sizes (SPEC 6.5): at 98 dimensions the raw design has pairs of
columns that move together (measured on blocks of 256 points, seeds 0-2: 24-31 of the 4753 pairs of constants
with ``|r| > 0.3``, largest 0.42-0.47; with the re-pairing none, largest 0.22-0.23, rms 0.062-0.063 as for
independent draws).

**Acceptance filter.** Each candidate is passed through ``calibrate_reference`` and kept only if its wild type
passes the wild-type hard tests named in ``EnsembleConfig.hard_tests`` (human: F03, F11, F16, O01, O02, O03, S05,
S10) and ``m11_wt_lo < M11_wt < m11_wt_hi``. The pass ranges are read from ``data/validation/targets.yaml``; this
module holds the member-level measurement of each metric and no range. Which rows are enforced is stated by
:func:`acceptance_rows`. The algebraic tests (Tier R dose-responses, the reference state) are measured for every
candidate, the demand-ladder tests (O02, O03, S05, S10, the ``M11`` window) only for candidates that pass the
algebraic ones; :attr:`Ensemble.stats` reports both stages, the acceptance rate and what each constraint rejects.

**Members.** Member ``i`` is the ``i``-th accepted candidate in design order, so an ensemble of 8 members is the
first 8 members of the ensemble of 64 with the same seed. The gene effect sizes of SPEC 6.5 are drawn with the
same run seed (:meth:`Ensemble.effect_draws`: one score per allele and member, reused for every genotype of the
member), and every genotype of a member is compared with that member's own wild type
(:func:`evaluate_backgrounds`; ``Reference.wt``).

**Robust calls** (SPEC 7.7 items 3-4): :func:`robust_call` gives ``P_syn``, ``P_res`` (relevance floor), the modal
class and its share, the sign stability and the censored share of one set over a group of members - the rule of
``screen.epistasis.summarize``, usable on any subset of members (``screen/sensitivity.py`` splits the members to
find calls that hang on one assumption).
"""
from __future__ import annotations

import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Mapping, Sequence

import multiprocessing
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from .. import rng as _rng
from ..cache import NpzCache, cache_key
from ..config import EnsembleConfig, ScreenConfig
from ..params import ParamRegistry, ParamSet, model_version

__all__ = [
    "DESIGN_BLOCK", "STREAM", "EnsembleError", "BackgroundPriors", "AcceptanceRow", "Ensemble", "RobustCall",
    "BackgroundEval",
    "unit_design", "background_params", "acceptance_rows", "static_metrics", "dynamic_metrics",
    "assess_wild_type", "build_ensemble", "ensemble_for_config", "robust_call", "evaluate_backgrounds",
]

#: Named random stream of the background design (SPEC 7.5).
STREAM: str = "background"
#: Candidates per block of the design: a power of two, so that every block is a balanced Sobol net. The design
#: does not depend on how many blocks a build needs (numerics, ``ASSUMED``).
DESIGN_BLOCK: int = 256
_PAIRING_SUBSTREAM = 1                  # sub-stream of "background" that pairs the columns with the candidates
_U_EPS = 1.0e-12
#: Bump when the measurement of an acceptance metric changes (part of the cache key of :func:`build_ensemble`).
_ASSESS_VERSION = "u10-1"

# Protocol grids of the member-level acceptance tests (protocol definitions of SPEC 9.2 / Appendix B, not model
# constants): the Tier R staircase of the validation prototype (0.05 mM steps from 1 to 30 mM; threshold = lowest
# level above which PF > 0.05 at every higher level, SPEC 4.2 point 4) and its Hill fit of GF on 1, 1.5 .. 30 mM.
_STAIR_MM: np.ndarray = np.round(np.arange(1.0, 30.0 + 1e-9, 0.05), 10)
_FIT_EVERY = 10
_PF_ACTIVE = 0.05
_G_BASAL, _G_STIM_LO, _G_STIM_HI, _G_MAX = 3.0, 11.0, 15.0, 16.7
_DEM, _LEVEL_REF, _LEVEL_STD = "DEM", 0.0, 1.0
_O02_GLUCOSE_LEVELS = (0.5, 1.0)                    # S_target 1.41 and 2 (targets.yaml: O02)
_O02_SLOPE_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0)       # S_target 1 .. 4
_LADDER_RECORDS = ("G_fast", "I_fast", "B", "Bp", "h", "rho")
_MOUSE_S05_SCENARIO, _S05_DEMAND = "M-REF", 2.0
_MODELS = ("R", "days")
_STATIC, _DYNAMIC = "static", "dynamic"
_STATIC_METRICS = ("threshold_mM", "threshold_below_mouse_mM", "Ca_3mM_uM", "Ca_fold_11mM", "Ca_fold_15mM",
                   "Ca_max_11_to_15mM_uM", "GF_EC50_mM", "GF_hill_n", "GF_16p7_over_3mM", "GF_EC50_below_mouse_mM",
                   "GF_max_over_mouse", "G_fast_mM", "I_fast_uU_ml", "HOMA_IR", "HOMA_B_pct")
_DYNAMIC_METRICS = ("G_fast_max_S_le_2_mM", "dlnI_dlnS", "M7", "M11", "Bp_end", "hazard_fold_end", "no_event",
                    "rho_per_day", "h_per_day", "abs_mass_drift_pct_per_y")
_REFERENCE_CHECK, _VALID_CHECK, _WINDOW_CHECK = "reference", "valid", "M11_window"


class EnsembleError(RuntimeError):
    """The ensemble cannot be built as asked (too few accepted members, an acceptance row without a measurement)."""


# ---------------------------------------------------------------------------------------------------------------------
# priors and design
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class BackgroundPriors:
    """Truncated lognormal priors of the ensemble constants (SPEC 7.7 item 1).

    ``median`` is the registry value of the profile, ``ln_gsd`` the log of the geometric SD (tag default or
    registry override, times ``EnsembleConfig.gsd_scale``), ``lo`` / ``hi`` the hard bounds, ``tags`` the
    provenance tag of each constant. All arrays ``(d,)`` in the order of ``names``.
    """

    names: tuple[str, ...]
    median: np.ndarray
    ln_gsd: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    tags: tuple[str, ...]

    @classmethod
    def from_registry(cls, registry: ParamRegistry, *, gsd_scale: float = 1.0,
                      names: Sequence[str] | None = None) -> "BackgroundPriors":
        """Priors of the registry's ensemble parameters (or of ``names``, which must all be among them)."""
        if gsd_scale < 0.0:
            raise ValueError("gsd_scale must be >= 0")
        ensemble = registry.ensemble_names()
        chosen = ensemble if names is None else tuple(names)
        unknown = set(chosen) - set(ensemble)
        if unknown:
            raise EnsembleError(f"not ensemble parameters of the registry: {sorted(unknown)}")
        specs = [registry[n] for n in chosen]
        return cls(names=chosen, median=np.array([s.default for s in specs]),
                   ln_gsd=np.array([np.log(s.prior_gsd) * gsd_scale for s in specs]),
                   lo=np.array([s.lo for s in specs]), hi=np.array([s.hi for s in specs]),
                   tags=tuple(s.provenance.tag.value for s in specs))

    @property
    def d(self) -> int:
        return len(self.names)

    def _z_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Standard-normal scores of the hard bounds (``-inf`` for a lower bound of 0)."""
        s = np.where(self.ln_gsd > 0.0, self.ln_gsd, 1.0)
        with np.errstate(divide="ignore"):
            a = (np.log(np.maximum(self.lo, 0.0)) - np.log(self.median)) / s
        b = (np.log(self.hi) - np.log(self.median)) / s
        return a, b

    def ppf(self, u: np.ndarray) -> np.ndarray:
        """Quantile function: unit scores ``(n, d)`` -> parameter values ``(n, d)`` inside the hard bounds.

        ``value = median exp(ln_gsd z)`` with ``z`` the standard-normal quantile of ``F(a) + u (F(b) - F(a))``,
        ``a``, ``b`` the scores of the bounds. A constant with ``ln_gsd = 0`` stays at its median.
        """
        u = np.atleast_2d(np.asarray(u, dtype=np.float64))
        if u.shape[1] != self.d:
            raise ValueError(f"unit scores must have {self.d} columns, got {u.shape[1]}")
        a, b = self._z_bounds()
        Fa, Fb = ndtr(a), ndtr(b)
        z = ndtri(np.clip(Fa + u * (Fb - Fa), _U_EPS, 1.0 - _U_EPS))
        values = self.median * np.exp(self.ln_gsd * z)
        return np.where(self.ln_gsd > 0.0, np.clip(values, self.lo, self.hi), self.median)

    def cdf(self, values: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`ppf`: parameter values -> unit scores (0.5 for a constant with ``ln_gsd = 0``)."""
        values = np.atleast_2d(np.asarray(values, dtype=np.float64))
        a, b = self._z_bounds()
        Fa, Fb = ndtr(a), ndtr(b)
        s = np.where(self.ln_gsd > 0.0, self.ln_gsd, 1.0)
        z = (np.log(values) - np.log(self.median)) / s
        return np.where(self.ln_gsd > 0.0, (ndtr(z) - Fa) / (Fb - Fa), 0.5)

    def to_frame(self) -> pd.DataFrame:
        """One row per constant: name, tag, median, gsd, lo, hi and the central 90% interval of the prior."""
        q = self.ppf(np.tile(np.array([[0.05], [0.95]]), (1, self.d)))
        return pd.DataFrame({"name": list(self.names), "tag": list(self.tags), "median": self.median,
                             "gsd": np.exp(self.ln_gsd), "lo": self.lo, "hi": self.hi, "q05": q[0], "q95": q[1]})


def unit_design(d: int, seed: int, start: int, count: int, *, decorrelate: bool = True) -> np.ndarray:
    """Rows ``start .. start + count - 1`` of the background design in the unit cube, ``(count, d)``.

    Scrambled Sobol points of the stream ``"background"`` of ``seed``. With ``decorrelate`` (default) the design
    is cut into blocks of :data:`DESIGN_BLOCK` points and every column is permuted inside its block (sub-stream
    ``(1, block)``): each constant keeps its stratified scores, only the pairing between constants changes. Row
    ``i`` depends on ``(d, seed, i)`` alone, never on ``start`` or ``count``.
    """
    if d < 1 or start < 0 or count < 0:
        raise ValueError("d must be >= 1, start and count >= 0")
    out = np.empty((count, d))
    first_block, last_block = start // DESIGN_BLOCK, (start + count - 1) // DESIGN_BLOCK
    for block in range(first_block, last_block + 1 if count else first_block):
        engine = qmc.Sobol(d=d, scramble=True, seed=_rng.sobol_seed(int(seed), STREAM))
        if block:
            engine.fast_forward(block * DESIGN_BLOCK)
        points = engine.random(DESIGN_BLOCK)
        if decorrelate:
            points = _rng.generator(int(seed), STREAM, _PAIRING_SUBSTREAM, block).permuted(points, axis=0)
        lo = max(start, block * DESIGN_BLOCK)
        hi = min(start + count, (block + 1) * DESIGN_BLOCK)
        out[lo - start:hi - start] = points[lo - block * DESIGN_BLOCK:hi - block * DESIGN_BLOCK]
    return np.clip(out, _U_EPS, 1.0 - _U_EPS)


def background_params(registry: ParamRegistry, priors: BackgroundPriors, values: np.ndarray,
                      overrides: Mapping[str, float] | None = None) -> ParamSet:
    """Wild-type parameter rows of candidates: the registry defaults with the sampled constants ``values``
    ``(n, d)`` and the run-level ``overrides`` (they win over a sampled value)."""
    values = np.atleast_2d(np.asarray(values, dtype=np.float64))
    p = registry.defaults().replace({name: values[:, j] for j, name in enumerate(priors.names)})
    return p.replace(dict(overrides)) if overrides else p


# ---------------------------------------------------------------------------------------------------------------------
# acceptance rows (data: targets.yaml)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AcceptanceRow:
    """One row of the acceptance filter: a target row of ``targets.yaml`` (``target`` is None for the three
    checks that are not acceptance tests: ``reference``, ``valid``, ``M11_window``)."""

    key: str                #: ``Target.key`` (``"F03/human/R/threshold_mM"``) or the name of the extra check
    test: str               #: test id (``"F03"``) or ``"ensemble"``
    metric: str             #: metric measured for the member
    stage: str              #: ``"static"`` (algebraic, every candidate) or ``"dynamic"`` (demand ladder)
    enforced: bool          #: a failing member is rejected; False = measured and reported only
    target: Any = None      #: the ``validation.registry.Target``


def acceptance_rows(profile: str, hard_tests: Sequence[str], *, soft: bool = False, targets: Any = None,
                    without_rows: list[str] | None = None) -> tuple[AcceptanceRow, ...]:
    """Rows of the acceptance filter for ``profile`` (SPEC 7.7 item 1).

    ``hard_tests`` are test ids; ``"A|B"`` means whichever of the alternatives has rows for the profile
    (``"F02|F03"``: F02 is the mouse test, F03 the human one). Of each such test the Tier R and ``days`` rows of
    the profile with a pass range are measured. A row is **enforced** if its tier is ``hard`` / ``hard-q``. A test
    that has no hard row in the profile (F16, the human dose-response test, is ``soft`` as a whole) contributes
    the rows whose metric is hard in one of its alternatives (F15: the EC50 window is hard, the Hill coefficient
    is soft). The remaining rows are measured and reported, and enforced only with ``soft=True``.

    An entry without any Tier R or ``days`` row for the profile (O01-O03 and S10 are human tests) raises, unless
    the caller passes the list ``without_rows``: the entry is then appended to it and left out, so that the
    caller can report it (``Ensemble.stats["tests_without_rows"]``).
    """
    from ..validation.registry import load_targets

    full = load_targets() if targets is None else targets
    rows: list[AcceptanceRow] = []
    for entry in hard_tests:
        alternatives = [t.strip() for t in str(entry).split("|") if t.strip()]
        per_test = {}
        for test_id in alternatives:
            if test_id not in full:
                raise EnsembleError(f"acceptance test {test_id!r} is not a test of the targets file")
            per_test[test_id] = full.rows(test_id)
        chosen = {t: [r for r in rs if r.applies(profile) and r.model in _MODELS and r.has_range]
                  for t, rs in per_test.items()}
        chosen = {t: rs for t, rs in chosen.items() if rs}
        if not chosen:
            if without_rows is None:
                raise EnsembleError(f"acceptance test(s) {entry!r} have no Tier R or days-mode row for profile "
                                    f"{profile!r}")
            without_rows.append(str(entry))
            continue
        hard_elsewhere = {r.metric for rs in per_test.values() for r in rs if r.is_hard}
        for test_id, test_rows in chosen.items():
            has_hard = any(r.is_hard for r in test_rows)
            for row in test_rows:
                if row.metric in _STATIC_METRICS:
                    stage = _STATIC
                elif row.metric in _DYNAMIC_METRICS:
                    stage = _DYNAMIC
                else:
                    raise EnsembleError(f"acceptance row {row.key}: no member-level measurement of metric "
                                        f"{row.metric!r} exists in screen/ensemble.py")
                enforced = soft or row.is_hard or (not has_hard and row.metric in hard_elsewhere)
                rows.append(AcceptanceRow(row.key, test_id, row.metric, stage, enforced, row))
    keys = [r.key for r in rows]
    if len(set(keys)) != len(keys):
        raise EnsembleError("an acceptance test is listed twice in hard_tests")
    return tuple(rows)


# ---------------------------------------------------------------------------------------------------------------------
# member-level measurements
# ---------------------------------------------------------------------------------------------------------------------
def _hill4(G: np.ndarray, base: float, top: float, ec50: float, n: float) -> np.ndarray:
    return base + top * G ** n / (ec50 ** n + G ** n)


def _hill_fit(G: np.ndarray, gf: np.ndarray) -> tuple[float, float, float]:
    """Four-parameter Hill fit ``base + top G^n/(EC50^n + G^n)`` (the fit of the validation prototype):
    ``(EC50, n, base + top)``; NaN where the fit does not converge."""
    lo, hi = float(gf.min()), float(gf.max())
    if not np.isfinite(hi) or hi <= lo:
        return (np.nan, np.nan, np.nan)
    half = float(G[int(np.argmax(gf >= 0.5 * (lo + hi)))])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            po, _ = curve_fit(_hill4, G, gf, p0=[lo, hi - lo, half, 4.0], maxfev=4000)
    except (RuntimeError, ValueError):
        return (np.nan, np.nan, np.nan)
    return (float(po[2]), float(po[3]), float(po[0] + po[1]))


def _staircase(p: ParamSet, ref: Any) -> dict[str, np.ndarray]:
    """Tier R at the reference modifiers on the staircase grid: ``PF``, ``c``, ``GF`` as ``(n, L)``."""
    from ..fast.reduced import reference_mods, tier_r

    mods = reference_mods(p.n, 1)
    out = {name: np.empty((p.n, _STAIR_MM.shape[0])) for name in ("PF", "c", "GF")}
    for level, G in enumerate(_STAIR_MM):
        fast = tier_r(np.full((p.n, 1), G), p, mods, 0.0, ref)
        for name in out:
            out[name][:, level] = getattr(fast, name)[:, 0]
    return out


def _dose_response(p: ParamSet, ref: Any) -> dict[str, np.ndarray]:
    """Threshold, Ca and secretion metrics of the Tier R staircase (F02 / F03, F11, F15 / F16) per row."""
    stair = _staircase(p, ref)
    at = lambda G: int(np.argmin(np.abs(_STAIR_MM - G)))
    active = stair["PF"] > _PF_ACTIVE
    stays = np.logical_and.accumulate(active[:, ::-1], axis=1)[:, ::-1]            # active at every higher level
    threshold = np.where(stays.any(axis=1), _STAIR_MM[stays.argmax(axis=1)], np.nan)
    c = stair["c"]
    fits = np.array([_hill_fit(_STAIR_MM[::_FIT_EVERY], row[::_FIT_EVERY]) for row in stair["GF"]]).reshape(-1, 3)
    return {
        "threshold_mM": threshold, "Ca_3mM_uM": c[:, at(_G_BASAL)],
        "Ca_fold_11mM": c[:, at(_G_STIM_LO)] / c[:, at(_G_BASAL)],
        "Ca_fold_15mM": c[:, at(_G_STIM_HI)] / c[:, at(_G_BASAL)],
        "Ca_max_11_to_15mM_uM": c[:, at(_G_STIM_LO):at(_G_STIM_HI) + 1].max(axis=1),
        "GF_EC50_mM": fits[:, 0], "GF_hill_n": fits[:, 1], "GF_max": fits[:, 2],
        "GF_16p7_over_3mM": stair["GF"][:, at(_G_MAX)] / stair["GF"][:, at(_G_BASAL)],
    }


@lru_cache(maxsize=4)
def _mouse_nominal(calibrated: bool) -> dict[str, float]:
    """Dose-response metrics of the nominal mouse profile: the comparison values of the cross-species rows
    (F03 "at least 1.5 mM below mouse", F16 "EC50 at least 2 mM below mouse", "maximal rate 0.2-0.6 of mouse").
    An ensemble member has no mouse counterpart, so these rows compare it with the nominal mouse."""
    from ..engine.reference import calibrate_reference

    p = ParamRegistry.load("mouse", calibrated=calibrated).defaults()
    return {k: float(v[0]) for k, v in _dose_response(p, calibrate_reference(p, 1)).items()}


def static_metrics(p: ParamSet, ref: Any) -> dict[str, np.ndarray]:
    """Algebraic acceptance metrics of wild-type rows ``p`` with their reference ``ref``, each ``(n,)``:
    the Tier R staircase (threshold; Ca at 3, 11, 15 mM; Hill fit of ``GF``), the cross-species differences
    against the nominal mouse (human profile only) and the reference steady state (O01)."""
    from ..organism.readouts import homa

    out = _dose_response(p, ref)
    if p.profile == "human":
        mouse = _mouse_nominal(bool(p.registry.calibrated))
        out["threshold_below_mouse_mM"] = mouse["threshold_mM"] - out["threshold_mM"]
        out["GF_EC50_below_mouse_mM"] = mouse["GF_EC50_mM"] - out["GF_EC50_mM"]
        out["GF_max_over_mouse"] = out["GF_max"] / mouse["GF_max"]
    G_fast = p["org.G_fast_ref"][:, 0]
    I_fast = np.asarray(ref.I_ref)[:, 0]
    index = homa(G_fast, I_fast, p)
    out.update({"G_fast_mM": np.array(G_fast), "I_fast_uU_ml": I_fast, "HOMA_IR": np.asarray(index.ir),
                "HOMA_B_pct": np.asarray(index.b)})
    out.pop("GF_max")
    return out


def _reference_hazard(p: ParamSet, ref: Any) -> np.ndarray:
    """Number-weighted hazard of the reference individual, 1/day: ``SUM_k w_k rho_norm,k rho0`` (SPEC 4.6
    step 7), ``(n,)``."""
    return (np.asarray(ref.rho_norm) * np.asarray(ref.w)[None, :]).sum(axis=1) * p["slow.rho0"][:, 0]


def _dynamic_human(p: ParamSet, ref: Any, K: int) -> dict[str, np.ndarray]:
    """Demand-ladder metrics (O02, O03, S05, S10) and margins of human wild-type rows."""
    from ..engine.margins import ladder_margins

    res = ladder_margins(p, ref, _DEM, K=K, record=_LADDER_RECORDS)
    end = {name: res.records[name][-1] for name in _LADDER_RECORDS}                 # (n, L) at the horizon
    first = {name: res.records[name][0] for name in ("h", "rho")}
    i_ref, i_std = res.level_index(_LEVEL_REF), res.level_index(_LEVEL_STD)
    levels = np.array([res.level_index(v) for v in _O02_SLOPE_LEVELS])
    ln_S = np.log(2.0) * np.asarray(_O02_SLOPE_LEVELS)
    with np.errstate(divide="ignore"):
        ln_I = np.log(np.maximum(end["I_fast"][:, levels], np.finfo(float).tiny))
    centred = ln_S - ln_S.mean()
    slope = (ln_I * centred).sum(axis=1) / (centred ** 2).sum()
    years = float(res.t_years[-1])
    no_event = np.isnan(res.t_event["dx7"][:, i_std]) & np.isnan(res.t_event["dx11"][:, i_std])
    return {
        "G_fast_max_S_le_2_mM": end["G_fast"][:, [res.level_index(v) for v in _O02_GLUCOSE_LEVELS]].max(axis=1),
        "dlnI_dlnS": slope,
        "M7": res.margin["dx7"], "c7": res.censor["dx7"].astype(float),
        "M11": res.margin["dx11"], "c11": res.censor["dx11"].astype(float),
        "Bp_end": end["Bp"][:, i_std], "hazard_fold_end": end["h"][:, i_std] / _reference_hazard(p, ref),
        "no_event": no_event.astype(float),
        "rho_per_day": first["rho"][:, i_ref], "h_per_day": first["h"][:, i_ref],
        "abs_mass_drift_pct_per_y": 100.0 * np.abs(end["B"][:, i_ref] - p["init.B0"][:, 0]) / years,
        "invalid": res.invalid.astype(float),
        "nonmonotone": (res.nonmonotone["dx7"] | res.nonmonotone["dx11"]).astype(float),
    }


def _dynamic_mouse(p: ParamSet, ref: Any, K: int) -> dict[str, np.ndarray]:
    """S05 for mouse wild-type rows: the mouse reference scenario with ``S_target = 2``. The mouse profile has
    no demand ladder (SPEC 8.4.1), so no margin is measured and the ``M11`` window does not apply."""
    from ..engine.simulate import simulate
    from ..organism.environment import load_scenario

    env = load_scenario(_MOUSE_S05_SCENARIO, "mouse", p.n, registry=p.registry)
    env = env.with_changes(S_target=np.full(p.n, _S05_DEMAND))
    tr = simulate(p, env, ref=ref, K=K, record=("Bp", "h"))
    nan = np.full(p.n, np.nan)
    return {"Bp_end": tr.records["Bp"][-1], "hazard_fold_end": tr.records["h"][-1] / _reference_hazard(p, ref),
            "no_event": (np.isnan(tr.t_dx7) & np.isnan(tr.t_dx11)).astype(float),
            "M7": nan, "c7": nan.copy(), "M11": nan.copy(), "c11": nan.copy(),
            "invalid": tr.flags["invalid"].astype(float), "nonmonotone": np.zeros(p.n)}


def dynamic_metrics(p: ParamSet, K: int) -> dict[str, np.ndarray]:
    """Simulation-based acceptance metrics of wild-type rows ``p`` (each ``(n,)``): for the human profile the
    demand ladder with its margins (12 trajectories per row plus the bisection), for the mouse profile one run
    at twice the demand. A row's metrics do not depend on the other rows (batch independence of the kernel)."""
    from ..engine.reference import calibrate_reference

    ref = calibrate_reference(p, K)
    return _dynamic_human(p, ref, K) if p.profile == "human" else _dynamic_mouse(p, ref, K)


def _dynamic_task(p: ParamSet, K: int) -> dict[str, np.ndarray]:
    """Worker entry point of :func:`assess_wild_type`."""
    return dynamic_metrics(p, K)


def _safe_reference(p: ParamSet, K: int) -> tuple[Any, np.ndarray]:
    """``calibrate_reference`` for rows that may be infeasible: (reference of the feasible rows, bool mask of
    the feasible rows). A row for which the reference normalisation raises (no positive insulin at the reference
    glucose, a non-finite constant) is a rejected candidate, not an error of the build."""
    from ..engine.reference import calibrate_reference

    try:
        return calibrate_reference(p, K), np.ones(p.n, dtype=bool)
    except ValueError:
        ok = np.zeros(p.n, dtype=bool)
        for i in range(p.n):
            try:
                calibrate_reference(p.take([i]), K)
                ok[i] = True
            except ValueError:
                pass
        return (calibrate_reference(p.take(ok), K) if ok.any() else None), ok


def _pool(workers: int) -> ProcessPoolExecutor:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):       # SPEC 7.5
        os.environ.setdefault(var, "1")
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))


def _map_rows(task: Callable[..., dict[str, np.ndarray]], p: ParamSet, args: tuple, workers: int,
              ) -> dict[str, np.ndarray]:
    """``task(p, *args)`` over row chunks in ``workers`` processes, results concatenated in row order. The
    results equal those of one call (the kernel is batch independent)."""
    if workers <= 1 or p.n < 2 * workers:
        return task(p, *args)
    chunks = [c for c in np.array_split(np.arange(p.n), workers) if c.size]
    with _pool(len(chunks)) as pool:
        parts = list(pool.map(task, [p.take(c) for c in chunks], *[[a] * len(chunks) for a in args]))
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def assess_wild_type(p: ParamSet, K: int, rows: Sequence[AcceptanceRow], *, m11_window: tuple[float, float],
                     workers: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure and judge the wild-type rows ``p`` (candidates of an ensemble): ``(metrics, checks)``.

    ``metrics``: one row per candidate, one float column per measured metric (NaN = not measured: a dynamic
    metric of a candidate that failed an enforced algebraic row, or any metric of a candidate without a
    reference). ``checks``: bool columns, one per acceptance row key plus ``reference`` (the reference
    normalisation exists), ``valid`` (no invariant violated on the ladder) and ``M11_window``
    (``lo < M11_wt < hi``, uncensored; human profile); a check that was not measured is False, and
    ``metrics.notna()`` tells the two apart.
    """
    n = p.n
    static_rows = [r for r in rows if r.stage == _STATIC and r.target is not None]
    dynamic_rows = [r for r in rows if r.stage == _DYNAMIC and r.target is not None]
    metrics = pd.DataFrame(index=np.arange(n), dtype=np.float64)
    checks = pd.DataFrame(index=np.arange(n))

    ref, feasible = _safe_reference(p, K)
    checks[_REFERENCE_CHECK] = feasible
    measured: dict[str, np.ndarray] = {}
    if feasible.any():
        for name, values in static_metrics(p.take(feasible), ref).items():
            measured[name] = np.full(n, np.nan)
            measured[name][feasible] = values
    passed = feasible.copy()
    for row in static_rows:
        values = measured.get(row.metric, np.full(n, np.nan))
        ok = np.array([row.target.check(v) is True for v in values])
        checks[row.key] = ok
        if row.enforced:
            passed &= ok

    dynamic = np.flatnonzero(passed)
    if dynamic.size:
        for name, values in _map_rows(_dynamic_task, p.take(dynamic), (K,), workers).items():
            measured[name] = np.full(n, np.nan)
            measured[name][dynamic] = values
    for row in dynamic_rows:
        values = measured.get(row.metric, np.full(n, np.nan))
        checks[row.key] = np.array([row.target.check(v) is True for v in values])
    invalid = measured.get("invalid", np.full(n, np.nan))
    checks[_VALID_CHECK] = invalid == 0.0
    if p.profile == "human":
        M11 = measured.get("M11", np.full(n, np.nan))
        c11 = measured.get("c11", np.full(n, np.nan))
        checks[_WINDOW_CHECK] = (M11 > m11_window[0]) & (M11 < m11_window[1]) & (c11 == 0.0)
    for name, values in measured.items():
        metrics[name] = values
    return metrics, checks


# ---------------------------------------------------------------------------------------------------------------------
# the ensemble
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(eq=False)
class Ensemble:
    """Accepted background members with the record of the candidates they were filtered from (SPEC 7.7, 8.4).

    ``params``: wild-type rows of the accepted members (row ``i`` = member ``i``). ``accepted``: bool per
    assessed candidate, in design order. ``candidates`` / ``metrics`` / ``checks``: one row per assessed
    candidate (sampled constants; measured acceptance metrics; pass flag per acceptance row). ``M_wt``: per
    member ``M7``, ``c7``, ``M11``, ``c11`` of the wild type at ``K`` classes (NaN for the mouse profile).
    ``rows``: the acceptance rows; ``stats``: :meth:`acceptance_stats` as a JSON-ready dict.
    """

    profile: str
    seed: int
    K: int
    params: ParamSet
    accepted: np.ndarray
    M_wt: pd.DataFrame
    candidates: pd.DataFrame
    metrics: pd.DataFrame
    checks: pd.DataFrame
    priors: BackgroundPriors
    rows: tuple[AcceptanceRow, ...]
    stats: dict[str, Any]
    calibrated: bool = True
    _ref: Any = field(default=None, repr=False)

    @property
    def n(self) -> int:
        """Number of accepted members."""
        return self.params.n

    @property
    def ref(self) -> Any:
        """``calibrate_reference(params, K)``: the reference constants of the members (computed once)."""
        if self._ref is None:
            from ..engine.reference import calibrate_reference

            self._ref = calibrate_reference(self.params, self.K)
        return self._ref

    @property
    def member_candidates(self) -> np.ndarray:
        """Design index of each member's candidate, ``(n,)``."""
        return np.flatnonzero(self.accepted)[:self.n]

    @property
    def values(self) -> pd.DataFrame:
        """Sampled constants of the members: one row per member, one column per ensemble constant."""
        return self.candidates.iloc[self.member_candidates].reset_index(drop=True)

    def effect_draws(self, catalog: Any, *, decorrelate: bool = True) -> Any:
        """Effect-size draws of SPEC 6.5 for the members: ``sample_effect_draws(catalog, n, seed, profile)``, the
        draws the screen runner uses for the same run seed (one score per allele and member, reused for every
        genotype of the member: common random numbers)."""
        from ..genes.sampling import sample_effect_draws

        return sample_effect_draws(catalog, self.n, self.seed, self.profile, decorrelate=decorrelate)

    def to_frame(self) -> pd.DataFrame:
        """Every assessed candidate: ``candidate, member_id`` (-1 = rejected), ``accepted``, the sampled
        constants and the measured metrics (the ``members`` table of SPEC 7.9 before the screen adds the
        margins; rejected candidates included)."""
        member = np.full(len(self.accepted), -1, dtype=np.int64)
        member[self.member_candidates] = np.arange(self.n)
        head = pd.DataFrame({"candidate": np.arange(len(self.accepted)), "member_id": member,
                             "accepted": member >= 0})
        return pd.concat([head, self.candidates.reset_index(drop=True), self.metrics.reset_index(drop=True)], axis=1)

    def acceptance_stats(self) -> pd.DataFrame:
        """Per constraint: ``n_measured`` candidates it was judged on, ``n_fail`` of them, ``fail_rate``, and
        ``n_sole``: candidates for which it is the only failing ENFORCED constraint of its stage. Dynamic
        constraints are judged only on candidates that pass the enforced algebraic ones."""
        return _stats_frame(self.checks, self.metrics, self.rows)


def _extra_rows(profile: str) -> tuple[AcceptanceRow, ...]:
    extra = [AcceptanceRow(_REFERENCE_CHECK, "ensemble", _REFERENCE_CHECK, _STATIC, True),
             AcceptanceRow(_VALID_CHECK, "ensemble", "invalid", _DYNAMIC, True)]
    if profile == "human":
        extra.append(AcceptanceRow(_WINDOW_CHECK, "ensemble", "M11", _DYNAMIC, True))
    return tuple(extra)


def _measured_mask(checks: pd.DataFrame, metrics: pd.DataFrame, rows: Sequence[AcceptanceRow]) -> pd.DataFrame:
    """Bool frame like ``checks``: the row was judged for the candidate (its metric was measured)."""
    out = pd.DataFrame(index=checks.index)
    for row in rows:
        if row.key == _REFERENCE_CHECK:
            out[row.key] = True
        elif row.metric in metrics.columns:
            out[row.key] = metrics[row.metric].notna().to_numpy()
        else:
            out[row.key] = False
    return out


def _stats_frame(checks: pd.DataFrame, metrics: pd.DataFrame, rows: Sequence[AcceptanceRow]) -> pd.DataFrame:
    measured = _measured_mask(checks, metrics, rows)
    records = []
    for stage in (_STATIC, _DYNAMIC):
        stage_rows = [r for r in rows if r.stage == stage]
        enforced = [r.key for r in stage_rows if r.enforced]
        fails = (~checks[enforced].to_numpy(dtype=bool)) & measured[enforced].to_numpy(dtype=bool)
        n_failing = fails.sum(axis=1)
        for row in stage_rows:
            judged = measured[row.key].to_numpy(dtype=bool)
            fail = judged & ~checks[row.key].to_numpy(dtype=bool)
            sole = fail & (n_failing == 1) if row.enforced else np.zeros_like(fail)
            n_judged = int(judged.sum())
            records.append({"constraint": row.key, "test": row.test, "stage": stage, "enforced": row.enforced,
                            "range": "" if row.target is None else row.target.range_text,
                            "n_measured": n_judged, "n_fail": int(fail.sum()),
                            "fail_rate": float(fail.sum() / n_judged) if n_judged else float("nan"),
                            "n_sole": int(sole.sum())})
    return pd.DataFrame(records)


def _accepted_mask(checks: pd.DataFrame, rows: Sequence[AcceptanceRow]) -> np.ndarray:
    return checks[[r.key for r in rows if r.enforced]].to_numpy(dtype=bool).all(axis=1)


def _summary_stats(checks: pd.DataFrame, metrics: pd.DataFrame, rows: Sequence[AcceptanceRow], n_wanted: int,
                   wall: Mapping[str, float], without_rows: Sequence[str] = ()) -> dict[str, Any]:
    accepted = _accepted_mask(checks, rows)
    static_keys = [r.key for r in rows if r.enforced and r.stage == _STATIC]
    static_pass = checks[static_keys].to_numpy(dtype=bool).all(axis=1)
    frame = _stats_frame(checks, metrics, rows)
    enforced = frame[frame["enforced"]]
    soft = [r.key for r in rows if not r.enforced]
    n = int(len(checks))
    with_soft = accepted & checks[soft].to_numpy(dtype=bool).all(axis=1) if soft else accepted
    worst = {}
    for stage in (_STATIC, _DYNAMIC):
        part = enforced[enforced["stage"] == stage].sort_values(["n_fail", "constraint"], ascending=[False, True])
        worst[stage] = None if part.empty or part.iloc[0]["n_fail"] == 0 else str(part.iloc[0]["constraint"])
    n_dynamic = int(static_pass.sum())
    return {
        "n_candidates": n, "n_static_pass": n_dynamic, "n_accepted": int(accepted.sum()), "n_wanted": int(n_wanted),
        "acceptance_rate": float(accepted.mean()) if n else float("nan"),
        "static_pass_rate": float(static_pass.mean()) if n else float("nan"),
        "dynamic_pass_rate": float(accepted.sum() / n_dynamic) if n_dynamic else float("nan"),
        "n_accepted_if_soft_rows_enforced": int(with_soft.sum()),
        "most_rejecting_static": worst[_STATIC], "most_rejecting_dynamic": worst[_DYNAMIC],
        "tests_without_rows": list(without_rows),
        "constraints": frame.to_dict(orient="records"),
        "wall_s": dict(wall),
        "wall_s_per_ladder_candidate": float(wall.get("dynamic", 0.0) / n_dynamic) if n_dynamic else float("nan"),
    }


def _registry(profile: str, calibrated: bool) -> ParamRegistry:
    return ParamRegistry.load(profile, calibrated=calibrated)


def _cache_of(cache: Any) -> NpzCache | None:
    if cache is None or cache is False:
        return None
    if cache is True:
        return NpzCache()
    return cache if isinstance(cache, NpzCache) else NpzCache(cache)


def build_ensemble(profile: str = "human", n: int = 64, seed: int = 0, K: int = 3, *,
                   config: EnsembleConfig | None = None, calibrated: bool = True,
                   overrides: Mapping[str, float] | None = None, soft_rows: bool = False, workers: int | None = None,
                   cache: Any = True, strict: bool = True,
                   progress: Callable[[dict[str, Any]], None] | None = None) -> Ensemble:
    """Build an ensemble of ``n`` accepted background members (SPEC 7.7 item 1, 8.4).

    Parameters
    ----------
    profile, n, seed, K : species profile, number of accepted members wanted, run seed, class count of the
        acceptance runs (the SPEC 8.4 signature).
    config : acceptance settings (``max_candidates``, ``m11_wt_lo`` / ``m11_wt_hi``, ``hard_tests``,
        ``gsd_scale``); its ``n_members`` and ``K`` are NOT read (the positional arguments decide).
    calibrated : apply the calibrated overlay of the profile if present.
    overrides : registry overrides applied to every candidate after sampling (run-level settings of a screen:
        numerics, pinned constants). The filter judges the rows as the screen will run them.
    soft_rows : also enforce the measured rows that are not hard (:func:`acceptance_rows`).
    workers : processes for the demand-ladder runs (default ``os.cpu_count()``; 1 = this process). The result
        does not depend on it.
    cache : True = the default ``NpzCache`` (``$BETACELL_CACHE`` or ``~/.cache/betacell``), a directory or an
        ``NpzCache``, or False / None. The key covers the model version, the registry content, the targets file
        and every argument that defines the result.
    strict : raise :class:`EnsembleError` if fewer than ``n`` members are accepted among ``max_candidates``
        candidates; False returns the members found.
    progress : called after every design block with ``{"block", "n_candidates", "n_accepted"}``.

    Candidates are assessed in blocks of :data:`DESIGN_BLOCK` until ``n`` are accepted. Member ``i`` is the
    ``i``-th accepted candidate in design order (a prefix property across ``n``); the statistics cover every
    assessed candidate, including those after the ``n``-th accepted one in the last block.
    """
    from ..validation.registry import load_targets

    if n < 1:
        raise ValueError("n must be >= 1")
    cfg = config if config is not None else EnsembleConfig()
    registry = _registry(profile, calibrated)
    priors = BackgroundPriors.from_registry(registry, gsd_scale=cfg.gsd_scale)
    targets = load_targets()
    skipped: list[str] = []
    rows = acceptance_rows(profile, cfg.hard_tests, soft=soft_rows, targets=targets, without_rows=skipped)
    rows = rows + _extra_rows(profile)
    over = dict(sorted((overrides or {}).items()))
    window = (cfg.m11_wt_lo, cfg.m11_wt_hi)
    workers = (os.cpu_count() or 1) if workers is None else int(workers)
    store = _cache_of(cache)
    key = cache_key("ensemble", _ASSESS_VERSION, model_version(), registry.sha256, targets.sha256, profile, int(n),
                    int(seed), int(K), int(cfg.max_candidates), window, list(cfg.hard_tests), float(cfg.gsd_scale),
                    over, bool(soft_rows), bool(strict), DESIGN_BLOCK)
    if store is not None:
        hit = store.get(key)
        if hit is not None:
            return _from_arrays(hit, profile, int(seed), int(K), registry, priors, rows, over, calibrated, skipped)

    values, metric_frames, check_frames = [], [], []
    wall = {"static": 0.0, "dynamic": 0.0, "total": 0.0}
    n_accepted, start, block = 0, 0, 0
    t_start = time.perf_counter()
    while n_accepted < n and start < cfg.max_candidates:
        count = min(DESIGN_BLOCK, cfg.max_candidates - start)
        block_values = priors.ppf(unit_design(priors.d, seed, start, count))
        p = background_params(registry, priors, block_values, over)
        t0 = time.perf_counter()
        metrics, checks = assess_wild_type(p, K, rows, m11_window=window, workers=workers)
        elapsed = time.perf_counter() - t0
        dyn = float(metrics["invalid"].notna().sum()) if "invalid" in metrics.columns else 0.0
        # the two stages are timed together; the split is estimated from the share of the ladder runs
        wall["dynamic"] += elapsed if dyn else 0.0
        wall["static"] += 0.0 if dyn else elapsed
        values.append(block_values)
        metric_frames.append(metrics)
        check_frames.append(checks)
        n_accepted += int(_accepted_mask(checks, rows).sum())
        start += count
        block += 1
        if progress is not None:
            progress({"block": block, "n_candidates": start, "n_accepted": n_accepted})
    wall["total"] = time.perf_counter() - t_start
    all_values = np.concatenate(values)
    all_metrics = pd.concat(metric_frames, ignore_index=True)
    all_checks = pd.concat(check_frames, ignore_index=True)
    if n_accepted < n and strict:
        stats = _summary_stats(all_checks, all_metrics, rows, n, wall, skipped)
        raise EnsembleError(
            f"only {n_accepted} of {n} members accepted among {start} candidates (max_candidates "
            f"{cfg.max_candidates}); most rejecting: {stats['most_rejecting_static']} (algebraic), "
            f"{stats['most_rejecting_dynamic']} (demand ladder)")
    arrays = _to_arrays(all_values, all_metrics, all_checks, rows, n, wall)
    if store is not None:
        store.put(key, arrays)
    return _from_arrays(arrays, profile, int(seed), int(K), registry, priors, rows, over, calibrated, skipped)


def _to_arrays(values: np.ndarray, metrics: pd.DataFrame, checks: pd.DataFrame, rows: Sequence[AcceptanceRow],
               n: int, wall: Mapping[str, float]) -> dict[str, np.ndarray]:
    keys = [r.key for r in rows]
    return {"values": values, "metric_names": np.array(list(metrics.columns), dtype=str),
            "metrics": metrics.to_numpy(dtype=np.float64), "check_names": np.array(keys, dtype=str),
            "checks": checks[keys].to_numpy(dtype=bool), "n": np.array(int(n)),
            "wall": np.array(json.dumps(dict(wall)))}


def _from_arrays(arrays: Mapping[str, np.ndarray], profile: str, seed: int, K: int, registry: ParamRegistry,
                 priors: BackgroundPriors, rows: tuple[AcceptanceRow, ...], overrides: Mapping[str, float],
                 calibrated: bool, without_rows: Sequence[str] = ()) -> Ensemble:
    values = np.asarray(arrays["values"], dtype=np.float64)
    metrics = pd.DataFrame(np.asarray(arrays["metrics"]), columns=[str(c) for c in arrays["metric_names"]])
    checks = pd.DataFrame(np.asarray(arrays["checks"], dtype=bool), columns=[str(c) for c in arrays["check_names"]])
    n = int(arrays["n"])
    accepted = _accepted_mask(checks, rows)
    members = np.flatnonzero(accepted)[:n]
    if members.size == 0:
        raise EnsembleError("no candidate was accepted")
    params = background_params(registry, priors, values[members], overrides)
    M_wt = pd.DataFrame({name: (metrics[name].to_numpy()[members] if name in metrics.columns
                                else np.full(members.size, np.nan)) for name in ("M7", "c7", "M11", "c11")})
    stats = _summary_stats(checks, metrics, rows, n, json.loads(str(arrays["wall"])), without_rows)
    return Ensemble(profile=profile, seed=seed, K=K, params=params, accepted=accepted, M_wt=M_wt,
                    candidates=pd.DataFrame(values, columns=list(priors.names)), metrics=metrics, checks=checks,
                    priors=priors, rows=rows, stats=stats, calibrated=calibrated)


def ensemble_for_config(cfg: ScreenConfig, *, workers: int | None = None, cache: Any = True) -> Ensemble:
    """The ensemble of a screen config: the hook of ``screen.runner.resolve_backend`` for stage E on the engine
    kernel. ``cfg.ensemble`` gives the size, the class count and the filter; the run-level overrides of
    ``cfg.run`` (registry overrides, step, horizon, bisection rounds) are applied to every candidate, so that a
    member is accepted on the rows the screen evaluates."""
    over: dict[str, float] = dict(cfg.run.params)
    if cfg.run.dt is not None:
        over["num.dt"] = float(cfg.run.dt)
    if cfg.run.horizon_y is not None:
        over["num.horizon_y"] = float(cfg.run.horizon_y)
    if cfg.run.bisect_rounds is not None:
        over["num.bisect_rounds"] = float(cfg.run.bisect_rounds)
    return build_ensemble(cfg.run.profile, cfg.ensemble.n_members, cfg.run.seed, cfg.ensemble.K, config=cfg.ensemble,
                          calibrated=cfg.run.calibrated, overrides=over,
                          workers=cfg.workers if workers is None else workers, cache=cache)


# ---------------------------------------------------------------------------------------------------------------------
# robust calls (SPEC 7.7 items 3-4)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RobustCall:
    """Call of one set over a group of members. ``call``: ``"synergy"`` (``P_syn >= p_robust``), ``"rescue"``
    (``P_res >= p_robust``) or ``"none"``, each only if the modal class holds in ``class_agreement`` of the
    members and at most ``max_censored_frac`` of them are censored."""

    call: str
    n: int
    P_syn: float
    P_res: float
    class_mode: str
    class_freq: float
    sign_stability: float
    n_censored: int
    median: float

    @property
    def robust(self) -> bool:
        return self.call != "none"


def robust_call(eps_M: Sequence[float], censored: Sequence[int], classes: Sequence[str], *, relevance: float = 0.25,
                p_robust: float = 0.8, class_agreement: float = 0.8, max_censored_frac: float = 0.2) -> RobustCall:
    """Robust-call rule of SPEC 7.7 items 3-4 for one (set, phenotype) over a group of members.

    ``eps_M``, ``censored`` (0 exact, -1 true value <= reported, +1 >=, 2 indeterminate) and ``classes`` are the
    ``epistasis`` columns of the group. ``P_syn = P(eps_M < -relevance)``, ``P_res = P(eps_M > relevance)``; a
    censored member counts where its inequality settles the comparison. ``sign_stability``: share of the members
    with an exact ``eps_M`` beyond the relevance floor on the side of the median (0 if the median is within the
    floor). The rule is the one of ``screen.epistasis.summarize`` (same result on the same members).
    """
    eps = np.asarray(eps_M, dtype=np.float64)
    cens = np.asarray(censored)
    klass = np.asarray(classes, dtype=object)
    n = int(eps.shape[0])
    if n == 0:
        return RobustCall("none", 0, float("nan"), float("nan"), "", float("nan"), float("nan"), 0, float("nan"))
    exact = (cens == 0) & ~np.isnan(eps)
    P_syn = float(((eps < -relevance) & np.isin(cens, (0, -1))).mean())
    P_res = float(((eps > relevance) & np.isin(cens, (0, 1))).mean())
    n_censored = int(((cens != 0) | (klass == "censored")).sum())
    names, counts = np.unique(klass.astype(str), return_counts=True)
    top = int(np.lexsort((names, -counts))[0])                          # most frequent, ties by name
    class_mode, class_freq = str(names[top]), float(counts[top] / n)
    median = float(np.median(eps[exact])) if exact.any() else float("nan")
    if not np.isfinite(median) or abs(median) <= relevance:
        stability = 0.0
    else:
        stability = float((exact & (np.sign(eps) == np.sign(median)) & (np.abs(eps) > relevance)).mean())
    agreed = class_freq >= class_agreement and n_censored <= max_censored_frac * n
    call = "synergy" if agreed and P_syn >= p_robust else "rescue" if agreed and P_res >= p_robust else "none"
    return RobustCall(call, n, P_syn, P_res, class_mode, class_freq, stability, n_censored, median)


# ---------------------------------------------------------------------------------------------------------------------
# genotypes on arbitrary backgrounds, each against its own wild type
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class BackgroundEval:
    """Margins of ``G`` genotypes on ``N`` backgrounds; column 0 of every array is the background's own wild type.

    ``M7``, ``M11`` ``(N, 1 + G)`` with censor flags ``c7``, ``c11``; ``t_dx7`` / ``t_dx11`` at ``STD`` (years,
    NaN = no event; screen numerics); ``invalid`` (never score); ``feasible`` ``(N,)``: the background has a
    reference normalisation (all its entries are NaN otherwise). ``wall_s``: wall time of the evaluation.
    """

    genotype_ids: tuple[str, ...]
    M7: np.ndarray
    c7: np.ndarray
    M11: np.ndarray
    c11: np.ndarray
    t_dx7: np.ndarray
    t_dx11: np.ndarray
    invalid: np.ndarray
    feasible: np.ndarray
    wall_s: float

    def delta(self, phenotype: str = "M11") -> np.ndarray:
        """Self-normalised margins ``M_g - M_wt`` of each background, ``(N, G)`` (NaN where either is censored)."""
        M, c = (self.M11, self.c11) if phenotype == "M11" else (self.M7, self.c7)
        exact = (c[:, 1:] == 0) & (c[:, :1] == 0)
        return np.where(exact, M[:, 1:] - M[:, :1], np.nan)


def _evaluate_task(p: ParamSet, wt: ParamSet, K: int) -> dict[str, np.ndarray]:
    """Worker entry point of :func:`evaluate_backgrounds`: rows ``p`` of the backgrounds ``wt`` (one per row)."""
    from ..engine.evaluate import evaluate
    from ..engine.reference import calibrate_reference

    _, first, inverse = np.unique(wt.row_keys(), return_index=True, return_inverse=True)
    ref = calibrate_reference(wt.take(first), K).take(inverse)
    res = evaluate(p, ref, K=K)
    return {"M7": res.margin.M7, "c7": res.margin.c7.astype(float), "M11": res.margin.M11,
            "c11": res.margin.c11.astype(float), "t_dx7": res.std["t_dx7"], "t_dx11": res.std["t_dx11"],
            "invalid": np.asarray(res.flags["invalid"], dtype=float)}


def evaluate_backgrounds(wt: ParamSet, genotypes: Sequence[Any] = (), catalog: Any = None, *, K: int = 1,
                         draws: Any = None, workers: int = 1) -> BackgroundEval:
    """Evaluate the wild type and ``genotypes`` on every background row of ``wt``, each genotype against the
    wild type of its own background (SPEC 7.6 "within an ensemble member", 7.7).

    ``wt``: wild-type rows (ensemble members, or any perturbed backgrounds of a sensitivity design). Rows without
    a reference normalisation are reported as infeasible instead of raising. ``genotypes``: catalog genotypes
    (``Genotype`` or SPEC 3.2 strings; needs ``catalog``). ``draws``: effect-size draws with one member per row
    of ``wt`` (``Ensemble.effect_draws``); None applies the median effects. ``K``: class count. ``workers``:
    processes; the result does not depend on it.
    """
    n, G = wt.n, len(genotypes)
    if G and catalog is None:
        raise ValueError("genotypes need the catalog they are composed with")
    if draws is not None and draws.n_members != n:
        raise ValueError(f"draws hold {draws.n_members} members for {n} background rows")
    t0 = time.perf_counter()
    _, feasible = _safe_reference(wt, K)
    rows = np.flatnonzero(feasible)
    ids = ["WT"]
    shape = (n, 1 + G)
    out = {name: np.full(shape, np.nan) for name in ("M7", "c7", "M11", "c11", "t_dx7", "t_dx11", "invalid")}
    if rows.size:
        base = wt.take(np.repeat(rows, 1 + G))                           # background-major: WT, g1, g2 ...
        member = np.repeat(rows, 1 + G)
        p = base
        if G:
            from ..genes.compose import compose
            from ..genes.genotype import Genotype, parse_genotype

            genos = [parse_genotype(g) if isinstance(g, str) else g for g in genotypes]
            ids += [g.id for g in genos]
            tiled = [g for _ in range(rows.size) for g in (Genotype(), *genos)]
            p, _ = compose(base, tiled, catalog, draws=draws, member_index=member if draws is not None else None)
        result = _map_pairs(p, base, K, workers)
        for name in out:
            out[name][rows] = result[name].reshape(rows.size, 1 + G)
    return BackgroundEval(genotype_ids=tuple(ids), M7=out["M7"], c7=out["c7"], M11=out["M11"], c11=out["c11"],
                          t_dx7=out["t_dx7"], t_dx11=out["t_dx11"], invalid=out["invalid"] == 1.0,
                          feasible=feasible, wall_s=time.perf_counter() - t0)


def _map_pairs(p: ParamSet, wt: ParamSet, K: int, workers: int) -> dict[str, np.ndarray]:
    """:func:`_evaluate_task` over row chunks in ``workers`` processes (row order kept)."""
    chunks = [c for c in np.array_split(np.arange(p.n), max(workers, 1)) if c.size]
    if len(chunks) <= 1 or p.n < 2 * workers:
        return _evaluate_task(p, wt, K)
    with _pool(len(chunks)) as pool:
        parts = list(pool.map(_evaluate_task, [p.take(c) for c in chunks], [wt.take(c) for c in chunks],
                              [K] * len(chunks)))
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
