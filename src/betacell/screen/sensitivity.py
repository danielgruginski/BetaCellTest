"""Sensitivity analysis of margins and interaction scores (SPEC 7.7 item 5): :func:`prcc`, :func:`morris`,
:func:`sobol`, and their use on the model and on a run directory.

Three methods, each a plain function of arrays or of a callable on the unit cube:

* :func:`prcc` - partial rank correlation of an outcome with each sampled constant, from the members a screen has
  already evaluated ("sensitivity without extra runs");
* :func:`morris` - elementary-effects screening (``r`` one-at-a-time trajectories on a grid), cheap enough for all
  ensemble constants;
* :func:`sobol` - first-order and total-order variance shares by ``scipy.stats.sobol_indices`` (Saltelli design),
  for the few constants Morris ranks highest.

On the model: :class:`MarginOutcomes` maps unit scores of ensemble constants (through the quantile function of
their background priors) to the wild-type margin, the margins of anchor genotypes and ``eps_M`` of pairs, each
genotype against the wild type of the same perturbed background; :func:`screen_constants` is the "Morris, then
Sobol on the top 15" of SPEC 7.7.

On a run directory: :func:`margin_prcc` (wild-type margins against the sampled background constants) and
:func:`annotate_summary`, which fills ``summary.top3_prcc`` and ``summary.single_assumption``: every hit lists the
three sampled quantities with the largest ``|PRCC|`` on its ``eps_M`` and is flagged if splitting the members at
the median of ONE of them - a background constant, the effect-size score of one of its alleles, or that allele's
sign flip - makes the call disappear in one half.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .. import rng as _rng
from ..config import ScreenConfig, config_from_mapping
from ..params import ParamRegistry
from . import epistasis as _epi
from .ensemble import BackgroundPriors, RobustCall, evaluate_backgrounds, robust_call
from .space import NOMINAL_MEMBER
from .store import RunStore, table_path

__all__ = [
    "PRCC_COLUMNS", "MORRIS_COLUMNS", "SOBOL_COLUMNS", "prcc", "morris_design", "morris", "sobol",
    "MarginOutcomes", "screen_constants", "run_store", "member_covariates", "margin_prcc", "split_calls",
    "annotate_summary",
]

PRCC_COLUMNS: tuple[str, ...] = ("name", "prcc", "p_value", "spearman", "partial", "dof")
MORRIS_COLUMNS: tuple[str, ...] = ("outcome", "name", "mu", "mu_star", "sigma", "n_effects")
SOBOL_COLUMNS: tuple[str, ...] = ("outcome", "name", "S1", "ST", "S1_lo", "S1_hi", "ST_lo", "ST_hi")
#: Residual degrees of freedom a partial correlation needs per covariate before all covariates are partialled
#: out together; with fewer, only the covariates with the largest rank correlations are (numerics, ``ASSUMED``).
_MEMBERS_PER_COVARIATE = 4
_CONSTANT_RTOL = 1.0e-9                 # spread below which a sample is treated as constant (rounding noise)
_MORRIS_STREAM, _SOBOL_STREAM = "sample", "sample"
_MORRIS_SUBSTREAM, _SOBOL_SUBSTREAM = 11, 12
#: Central interval of each background prior that Morris and Sobol designs span (unit scores 0 and 1 map to these
#: quantiles): the tails of a truncated lognormal are not part of a screening design (``ASSUMED``).
PRIOR_QUANTILES: tuple[float, float] = (0.05, 0.95)
#: Smallest half of the members on which a call is judged when the members are split (``ASSUMED``).
_MIN_GROUP = 4
_Z_PREFIX, _FLIP_PREFIX = "z:", "flip:"


# ---------------------------------------------------------------------------------------------------------------------
# partial rank correlation
# ---------------------------------------------------------------------------------------------------------------------
def _ranks(a: np.ndarray) -> np.ndarray:
    return stats.rankdata(a, axis=0)


def _constant(a: np.ndarray) -> bool:
    """True if ``a`` does not vary beyond rounding (ranks of rounding noise are not information)."""
    return bool(np.ptp(a) <= _CONSTANT_RTOL * max(1.0, float(np.abs(a).max())))


def _residual(target: np.ndarray, others: np.ndarray) -> np.ndarray:
    """``target`` minus its least-squares fit on an intercept and the columns of ``others``."""
    design = np.column_stack([np.ones(target.shape[0]), others])
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    return target - design @ coef


def prcc(X: Any, y: Any, names: Sequence[str] | None = None, *, max_covariates: int | None = None) -> pd.DataFrame:
    """Partial rank correlation coefficients of outcome ``y`` ``(n,)`` with the columns of ``X`` ``(n, d)``.

    PRCC of column ``j``: the correlation between the residuals of ``rank(x_j)`` and of ``rank(y)`` after a linear
    fit on the ranks of the other covariates. Rows with a NaN in ``y`` or ``X`` are dropped; a constant column
    gets 0.

    A partial correlation on ``k`` covariates needs ``n > k + 2``, and is noise long before that limit. If the
    members do not carry all columns (fewer than ``_MEMBERS_PER_COVARIATE`` members per column), only the
    ``max_covariates`` columns with the largest absolute Spearman correlation with ``y`` are partialled against
    each other (default ``(n - 2) // 4``); the other columns are reported with their Spearman correlation and
    ``partial = False``, ``prcc = NaN``. A ranking from such a selection says which constants matter most, not
    that the others do not matter.

    Returns the columns of :data:`PRCC_COLUMNS`, sorted by ``|prcc|`` (then ``|spearman|``) descending:
    ``p_value`` is the two-sided t-test of the partial correlation on ``dof = n - 2 - (k - 1)``.
    """
    X = np.asarray(X.to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X must be (n, d)")
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if y.shape[0] != X.shape[0]:
        raise ValueError(f"y has {y.shape[0]} rows, X {X.shape[0]}")
    names = [f"x{j}" for j in range(X.shape[1])] if names is None else [str(n) for n in names]
    if len(names) != X.shape[1]:
        raise ValueError("names must have one entry per column of X")
    keep = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
    X, y = X[keep], y[keep]
    n, d = X.shape
    out = pd.DataFrame({"name": names, "prcc": np.nan, "p_value": np.nan, "spearman": 0.0, "partial": False,
                        "dof": 0})
    if n < 4 or d == 0 or _constant(y):
        out["prcc"] = 0.0 if n >= 4 else np.nan
        return out[list(PRCC_COLUMNS)]
    rx, ry = _ranks(X), _ranks(y)
    varying = np.array([not _constant(X[:, j]) for j in range(d)])
    cx = rx - rx.mean(axis=0)
    cy = ry - ry.mean()
    norm = np.sqrt((cx ** 2).sum(axis=0) * (cy ** 2).sum())
    spearman = np.where(varying, (cx * cy[:, None]).sum(axis=0) / np.where(norm > 0.0, norm, 1.0), 0.0)
    limit = (n - 2) // _MEMBERS_PER_COVARIATE if max_covariates is None else int(max_covariates)
    limit = max(1, min(limit, n - 3))
    candidates = np.flatnonzero(varying)
    order = candidates[np.lexsort((candidates, -np.abs(spearman[candidates])))]
    chosen = np.sort(order[:limit]) if candidates.size > limit else candidates
    values = np.full(d, np.nan)
    values[~varying] = 0.0
    p_values = np.full(d, np.nan)
    dof = n - 2 - (chosen.size - 1)
    for j in chosen:
        others = rx[:, [c for c in chosen if c != j]]
        a, b = _residual(rx[:, j], others), _residual(ry, others)
        denom = np.sqrt((a ** 2).sum() * (b ** 2).sum())
        r = float((a * b).sum() / denom) if denom > 0.0 else 0.0
        values[j] = r
        if dof > 0 and abs(r) < 1.0:
            p_values[j] = 2.0 * stats.t.sf(abs(r) * np.sqrt(dof / (1.0 - r * r)), dof)
        elif dof > 0:
            p_values[j] = 0.0
    out["prcc"], out["p_value"], out["spearman"] = values, p_values, spearman
    out["partial"] = np.isin(np.arange(d), chosen)
    out["dof"] = np.where(out["partial"], dof, 0)
    out["_a"], out["_b"] = -np.nan_to_num(np.abs(values), nan=-1.0), -np.abs(spearman)
    out = out.sort_values(["_a", "_b", "name"], kind="stable", ignore_index=True)
    return out[list(PRCC_COLUMNS)]


# ---------------------------------------------------------------------------------------------------------------------
# Morris screening
# ---------------------------------------------------------------------------------------------------------------------
def morris_design(d: int, r: int = 20, *, seed: int = 0, levels: int = 4) -> np.ndarray:
    """Morris one-at-a-time design in the unit cube: ``r`` trajectories of ``d + 1`` points, ``(r (d + 1), d)``.

    Grid of ``levels`` values ``0, 1/(levels - 1), .., 1`` with step ``delta = levels / (2 (levels - 1))``
    (2/3 for the standard 4 levels). Every trajectory starts at a random grid point, then moves each coordinate
    once by ``+delta`` or ``-delta`` in a random order. Stream ``"sample"`` of ``seed``.
    """
    if d < 1 or r < 1:
        raise ValueError("d and r must be >= 1")
    if levels < 2 or levels % 2:
        raise ValueError("levels must be an even number >= 2")
    gen = _rng.generator(int(seed), _MORRIS_STREAM, _MORRIS_SUBSTREAM)
    delta = levels / (2.0 * (levels - 1))
    out = np.empty((r, d + 1, d))
    for t in range(r):
        base = gen.integers(0, levels // 2, size=d) / (levels - 1.0)            # leaves room for +delta
        up = gen.integers(0, 2, size=d).astype(bool)
        x = np.where(up, base, base + delta)
        out[t, 0] = x
        for step, j in enumerate(gen.permutation(d), start=1):
            x = x.copy()
            x[j] += delta if up[j] else -delta
            out[t, step] = x
    return np.clip(out.reshape(r * (d + 1), d), 0.0, 1.0)


def _elementary_effects(design: np.ndarray, y: np.ndarray, r: int) -> np.ndarray:
    """Elementary effects ``(r, d, s)`` of outcomes ``y`` ``(r (d + 1), s)`` on a :func:`morris_design`."""
    d = design.shape[1]
    points = design.reshape(r, d + 1, d)
    values = y.reshape(r, d + 1, -1)
    step = np.diff(points, axis=1)                                              # (r, d, d): one non-zero per row
    moved = np.abs(step).argmax(axis=2)                                         # (r, d): coordinate of each move
    size = np.take_along_axis(step, moved[:, :, None], axis=2)[:, :, 0]
    effect = np.diff(values, axis=1) / size[:, :, None]                         # in order of the moves
    out = np.empty_like(effect)
    np.put_along_axis(out, moved[:, :, None].repeat(effect.shape[2], axis=2), effect, axis=1)
    return out


def morris(func: Callable[[np.ndarray], Any], names: Sequence[str], *, r: int = 20, seed: int = 0, levels: int = 4,
           outcomes: Sequence[str] | None = None) -> pd.DataFrame:
    """Morris elementary-effects screening (SPEC 7.7: ``r = 20`` trajectories).

    ``func`` maps unit scores ``(n, d)`` to outcomes ``(n,)`` or ``(n, s)``; it is called once with the whole
    design of ``r (d + 1)`` points. Per outcome and input (columns :data:`MORRIS_COLUMNS`): ``mu`` the mean
    elementary effect, ``mu_star`` the mean absolute effect (the screening measure: outcome change per unit of
    the input's unit score), ``sigma`` its standard deviation (non-linearity and interactions) and ``n_effects``
    the number of effects that could be formed (an effect with a NaN outcome at either end is left out). Sorted
    by outcome (given order) and ``mu_star`` descending.
    """
    names = [str(n) for n in names]
    d = len(names)
    design = morris_design(d, r, seed=seed, levels=levels)
    y = np.asarray(func(design), dtype=np.float64)
    y = y.reshape(design.shape[0], -1)
    labels = [f"y{k}" for k in range(y.shape[1])] if outcomes is None else [str(o) for o in outcomes]
    if len(labels) != y.shape[1]:
        raise ValueError(f"func returned {y.shape[1]} outcomes for {len(labels)} outcome names")
    effects = _elementary_effects(design, y, r)
    frames = []
    with np.errstate(invalid="ignore"), _quiet():
        for k, label in enumerate(labels):
            e = effects[:, :, k]
            count = (~np.isnan(e)).sum(axis=0)
            mu = np.where(count > 0, np.nanmean(e, axis=0), np.nan)
            mu_star = np.where(count > 0, np.nanmean(np.abs(e), axis=0), np.nan)
            sigma = np.where(count > 1, np.nanstd(e, axis=0, ddof=1), np.nan)
            frame = pd.DataFrame({"outcome": label, "name": names, "mu": mu, "mu_star": mu_star, "sigma": sigma,
                                  "n_effects": count})
            frames.append(frame.sort_values(["mu_star", "name"], ascending=[False, True], kind="stable",
                                            na_position="last"))
    return pd.concat(frames, ignore_index=True)[list(MORRIS_COLUMNS)]


class _quiet:
    """Silence the all-NaN warnings of ``nanmean`` / ``nanstd`` (the counts are returned instead)."""

    def __enter__(self) -> None:
        import warnings

        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *exc: Any) -> None:
        self._ctx.__exit__(*exc)


# ---------------------------------------------------------------------------------------------------------------------
# Sobol indices
# ---------------------------------------------------------------------------------------------------------------------
def sobol(func: Callable[[np.ndarray], Any], names: Sequence[str], *, n: int = 64, seed: int = 0,
          outcomes: Sequence[str] | None = None, confidence: float | None = 0.9, n_resamples: int = 200,
          ) -> pd.DataFrame:
    """Sobol first-order (``S1``) and total-order (``ST``) indices by ``scipy.stats.sobol_indices`` (SPEC 7.7).

    ``func`` maps unit scores ``(m, d)`` to outcomes ``(m,)`` or ``(m, s)``; inputs are independent and uniform on
    the unit cube (the callable applies its own quantile functions). ``n`` is the base sample size (a power of
    two); the Saltelli design costs ``n (d + 2)`` evaluations. ``confidence``: level of the bootstrap interval of
    each index (``n_resamples`` resamples; None = no interval, NaN columns). Stream ``"sample"`` of ``seed``.

    Raises ``ValueError`` if ``func`` returns a NaN (the estimator has no meaning with missing points) or if an
    outcome does not vary. Columns :data:`SOBOL_COLUMNS`, sorted by outcome (given order) and ``ST`` descending.
    """
    names = [str(v) for v in names]
    d = len(names)
    if n < 2 or n & (n - 1):
        raise ValueError("n must be a power of two >= 2")
    seen: dict[str, int] = {"nan": 0, "outputs": 0}

    def wrapped(x: np.ndarray) -> np.ndarray:                    # scipy passes (d, m) and expects (s, m)
        y = np.asarray(func(np.ascontiguousarray(x.T)), dtype=np.float64)
        y = y.reshape(x.shape[1], -1)
        seen["nan"] += int(np.isnan(y).sum())
        seen["outputs"] = y.shape[1]
        return y.T

    generator = _rng.generator(int(seed), _SOBOL_STREAM, _SOBOL_SUBSTREAM)
    result = stats.sobol_indices(func=wrapped, n=n, dists=[stats.uniform(0.0, 1.0)] * d, rng=generator)
    if seen["nan"]:
        raise ValueError(f"the outcome function returned {seen['nan']} NaN values; Sobol indices need every point")
    first = np.asarray(result.first_order).reshape(seen["outputs"], d)
    total = np.asarray(result.total_order).reshape(seen["outputs"], d)
    if np.isnan(first).any() or np.isnan(total).any():
        raise ValueError("an outcome does not vary over the design; its Sobol indices are undefined")
    labels = [f"y{k}" for k in range(first.shape[0])] if outcomes is None else [str(o) for o in outcomes]
    if len(labels) != first.shape[0]:
        raise ValueError(f"func returned {first.shape[0]} outcomes for {len(labels)} outcome names")
    nan = np.full(first.shape, np.nan)
    bounds = {"S1_lo": nan, "S1_hi": nan, "ST_lo": nan, "ST_hi": nan}
    if confidence is not None:
        boot = result.bootstrap(confidence_level=confidence, n_resamples=n_resamples)
        shape = first.shape
        bounds = {"S1_lo": np.asarray(boot.first_order.confidence_interval.low).reshape(shape),
                  "S1_hi": np.asarray(boot.first_order.confidence_interval.high).reshape(shape),
                  "ST_lo": np.asarray(boot.total_order.confidence_interval.low).reshape(shape),
                  "ST_hi": np.asarray(boot.total_order.confidence_interval.high).reshape(shape)}
    frames = []
    for k, label in enumerate(labels):
        frame = pd.DataFrame({"outcome": label, "name": names, "S1": first[k], "ST": total[k],
                              **{key: value[k] for key, value in bounds.items()}})
        frames.append(frame.sort_values(["ST", "name"], ascending=[False, True], kind="stable"))
    return pd.concat(frames, ignore_index=True)[list(SOBOL_COLUMNS)]


# ---------------------------------------------------------------------------------------------------------------------
# the model as an outcome function
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MarginOutcomes:
    """Margins of the model as a function of unit scores of ensemble constants (for :func:`morris`, :func:`sobol`).

    A unit score ``u`` of constant ``names[j]`` is the quantile ``q_lo + (q_hi - q_lo) u`` of its background
    prior (:data:`PRIOR_QUANTILES`); every other parameter keeps its registry value (plus ``overrides``). Each
    point is a wild-type background with its own reference normalisation; the genotypes are composed at median
    effects and compared with the wild type of the same point.

    Outcomes (``labels``): ``<phenotype>:WT``, ``<phenotype>:<genotype id>`` for every entry of ``genotypes``,
    and ``eps_M:<a> x <b>`` (``M_ab - M_a - M_b + M_wt``) for every pair of ``pairs``. A censored margin enters
    at its bracket end (it understates the effect; ``last_censored`` counts them after a call). A background
    without a reference normalisation gives NaN.
    """

    profile: str = "human"
    names: tuple[str, ...] = ()
    genotypes: tuple[str, ...] = ()
    pairs: tuple[tuple[str, str], ...] = ()
    phenotype: str = "M11"
    K: int = 1
    calibrated: bool = True
    overrides: tuple[tuple[str, float], ...] = ()
    quantiles: tuple[float, float] = PRIOR_QUANTILES
    workers: int = 1

    def __post_init__(self) -> None:
        if self.phenotype not in ("M11", "M7"):
            raise ValueError("phenotype must be 'M11' or 'M7'")
        if not 0.0 <= self.quantiles[0] < self.quantiles[1] <= 1.0:
            raise ValueError("quantiles must satisfy 0 <= lo < hi <= 1")
        object.__setattr__(self, "names", tuple(self.names) or self.registry.ensemble_names())
        object.__setattr__(self, "_state", {"censored": 0, "infeasible": 0, "evaluations": 0, "wall_s": 0.0})

    @property
    def registry(self) -> ParamRegistry:
        return ParamRegistry.load(self.profile, calibrated=self.calibrated)

    @property
    def priors(self) -> BackgroundPriors:
        return BackgroundPriors.from_registry(self.registry, names=self.names)

    @property
    def labels(self) -> tuple[str, ...]:
        return (f"{self.phenotype}:WT", *(f"{self.phenotype}:{self._gid(g)}" for g in self.genotypes),
                *(f"eps_M:{self._gid(a)} x {self._gid(b)}" for a, b in self.pairs))

    @property
    def last(self) -> dict[str, float]:
        """Counters over the calls so far: censored margins, infeasible backgrounds, evaluations, wall seconds."""
        return dict(self._state)                                 # type: ignore[attr-defined]

    @staticmethod
    def _gid(text: str) -> str:
        from ..genes.genotype import parse_genotype

        return parse_genotype(text).id

    def backgrounds(self, u: np.ndarray):
        """Wild-type parameter rows of unit scores ``u`` ``(n, d)``."""
        u = np.atleast_2d(np.asarray(u, dtype=np.float64))
        lo, hi = self.quantiles
        priors = self.priors
        values = priors.ppf(lo + (hi - lo) * u)
        p = self.registry.defaults().replace({name: values[:, j] for j, name in enumerate(priors.names)})
        return p.replace(dict(self.overrides)) if self.overrides else p

    def __call__(self, u: np.ndarray) -> np.ndarray:
        from ..genes.genotype import parse_genotype

        catalog = None
        singles = [parse_genotype(g) for g in self.genotypes]
        pair_genos = [(parse_genotype(a), parse_genotype(b)) for a, b in self.pairs]
        wanted: dict[str, Any] = {g.id: g for g in singles}
        for a, b in pair_genos:
            for g in (a, b, a.combine(b)):
                wanted.setdefault(g.id, g)
        if wanted:
            from ..genes.catalog import load_catalog

            catalog = load_catalog(registry=self.registry)
        res = evaluate_backgrounds(self.backgrounds(u), list(wanted.values()), catalog, K=self.K,
                                   workers=self.workers)
        M, c = (res.M11, res.c11) if self.phenotype == "M11" else (res.M7, res.c7)
        column = {gid: i for i, gid in enumerate(res.genotype_ids)}
        out = [M[:, 0]] + [M[:, column[g.id]] for g in singles]
        for a, b in pair_genos:
            out.append(_epi.eps_pair(M[:, column[a.combine(b).id]], M[:, column[a.id]], M[:, column[b.id]], M[:, 0]))
        state = self._state                                      # type: ignore[attr-defined]
        state["censored"] += int((c[res.feasible] != 0).sum())
        state["infeasible"] += int((~res.feasible).sum())
        state["evaluations"] += int(res.feasible.sum()) * M.shape[1]
        state["wall_s"] += res.wall_s
        return np.column_stack(out)


def screen_constants(outcome: MarginOutcomes, *, r: int = 20, top: int = 15, sobol_n: int = 64, seed: int = 0,
                     rank_by: str | None = None) -> dict[str, pd.DataFrame]:
    """Morris screening over the constants of ``outcome``, then Sobol indices on the ``top`` constants with the
    largest ``mu_star`` (SPEC 7.7: "Morris screening (r = 20 trajectories) over all ensemble constants on
    ``M11_wt`` and three anchor genotypes, then ``scipy.stats.sobol_indices`` on the top 15").

    ``rank_by``: the outcome label whose ``mu_star`` selects the constants (default: the wild-type margin).
    Returns ``{"morris": ..., "sobol": ...}``; the Sobol stage varies the selected constants only (the others at
    their registry values) and costs ``sobol_n (top + 2)`` evaluations of every outcome.
    """
    labels = outcome.labels
    rank_by = labels[0] if rank_by is None else rank_by
    if rank_by not in labels:
        raise ValueError(f"rank_by {rank_by!r} is not one of the outcomes {labels}")
    table = morris(outcome, outcome.names, r=r, seed=seed, outcomes=labels)
    ranked = table[table["outcome"] == rank_by].dropna(subset=["mu_star"])
    chosen = tuple(ranked["name"].head(top))
    import dataclasses

    narrowed = dataclasses.replace(outcome, names=chosen)
    indices = sobol(narrowed, chosen, n=sobol_n, seed=seed, outcomes=labels)
    return {"morris": table, "sobol": indices}


# ---------------------------------------------------------------------------------------------------------------------
# run directory: PRCC of margins, annotation of hits
# ---------------------------------------------------------------------------------------------------------------------
def run_store(run_dir: str | Path) -> RunStore:
    """``RunStore`` of an existing run directory in the table format the run was written in, so that a table
    written back does not change the format of the directory."""
    existing = table_path(Path(run_dir) / "evals") or table_path(Path(run_dir) / "summary")
    fmt = "csv" if existing is not None and existing.name.endswith(".csv.gz") else None
    return RunStore(run_dir, fmt)


def _config_of(store: RunStore) -> ScreenConfig:
    manifest = store.read_manifest()
    if manifest is None:
        raise FileNotFoundError(f"{store.root}: no manifest.json; not a screen run directory")
    return config_from_mapping(manifest["config"])


def member_covariates(run_dir: str | Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Sampled quantities of the ensemble members of a run: ``(frame indexed by member_id, kind per column)``.

    Columns: every background constant of the ``members`` table that varies between members (kind = its
    provenance tag in the run's registry), and per allele of the ``draws`` table the effect-size score
    ``z:<allele>`` (kind ``"effect_size"``) and, where both outcomes occur, the sign flip ``flip:<allele>``
    (kind ``"sign_flip"``).
    """
    store = run_store(run_dir)
    cfg = _config_of(store)
    members = store.read("members")
    registry = ParamRegistry.load(cfg.run.profile, calibrated=cfg.run.calibrated)
    frame = pd.DataFrame(index=pd.Index(members["member_id"].to_numpy(dtype=np.int64), name="member_id"))
    kinds: dict[str, str] = {}
    for name in members.columns:
        if name in registry and members[name].nunique() > 1:
            frame[name] = members[name].to_numpy(dtype=np.float64)
            kinds[name] = registry[name].provenance.tag.value
    draws = store.read("draws") if store.has("draws") else pd.DataFrame()
    if len(draws):
        z = draws.pivot(index="member_id", columns="allele_id", values="z").reindex(frame.index)
        flipped = draws.pivot(index="member_id", columns="allele_id", values="flipped").reindex(frame.index)
        extra: dict[str, np.ndarray] = {}
        for allele in z.columns:
            if z[allele].nunique() > 1:
                extra[_Z_PREFIX + allele] = z[allele].to_numpy(dtype=np.float64)
                kinds[_Z_PREFIX + allele] = "effect_size"
            flips = flipped[allele].to_numpy(dtype=bool)
            if flips.any() and not flips.all():
                extra[_FLIP_PREFIX + allele] = flips.astype(np.float64)
                kinds[_FLIP_PREFIX + allele] = "sign_flip"
        frame = pd.concat([frame, pd.DataFrame(extra, index=frame.index)], axis=1)
    return frame, kinds


def margin_prcc(run_dir: str | Path, phenotypes: Sequence[str] = ("M11", "M7")) -> pd.DataFrame:
    """PRCC of the wild-type margins of the members of a run with their sampled background constants (columns
    ``phenotype`` + :data:`PRCC_COLUMNS`). Uses ``members.<phenotype>_wt``; no model run."""
    store = run_store(run_dir)
    members = store.read("members").set_index("member_id")
    covariates, kinds = member_covariates(run_dir)
    background = [c for c in covariates.columns if kinds[c] not in ("effect_size", "sign_flip")]
    frames = []
    for ph in phenotypes:
        column = f"{ph}_wt"
        if column not in members.columns or not background:
            continue
        y = members[column].reindex(covariates.index).to_numpy(dtype=np.float64)
        frames.append(prcc(covariates[background], y, background).assign(phenotype=ph))
    if not frames:
        return pd.DataFrame(columns=["phenotype", *PRCC_COLUMNS])
    return pd.concat(frames, ignore_index=True)[["phenotype", *PRCC_COLUMNS]]


def _set_alleles(loci: Sequence[str]) -> list[str]:
    """Allele ids of a set's locus ids (``allele@zygosity``)."""
    return [str(l).split("@", 1)[0] for l in loci]


def split_calls(eps: pd.DataFrame, factor: pd.Series, *, relevance: float = 0.25, p_robust: float = 0.8,
                class_agreement: float = 0.8, max_censored_frac: float = 0.2,
                p_fail_set_min: float = 0.5) -> tuple[dict[str, bool], dict[str, bool]] | None:
    """Calls of one (set, phenotype) in the two halves of the members split at the median of ``factor``.

    ``eps``: its ``epistasis`` rows over the ensemble members; ``factor``: a sampled quantity indexed by
    ``member_id``. Returns for the lower and the upper half ``{"synergy", "rescue", "synthetic"}`` -> bool
    (:func:`~betacell.screen.ensemble.robust_call`; ``synthetic``: the set is a synthetic failure in at least
    ``p_fail_set_min`` of the half), or None if a half has fewer than 4 members (ties at the median go to the
    lower half; a binary factor splits by its value).
    """
    value = factor.reindex(eps["member_id"].to_numpy()).to_numpy(dtype=np.float64)
    lower = value <= np.nanmedian(value)
    if lower.all():                                             # binary factor whose median is its upper value
        lower = value < np.nanmedian(value)
    halves = []
    for mask in (lower, ~lower):
        mask = mask & ~np.isnan(value)
        if int(mask.sum()) < _MIN_GROUP:
            return None
        part = eps[mask]
        call = robust_call(part["eps_M"], part["censored"], part["class"], relevance=relevance, p_robust=p_robust,
                           class_agreement=class_agreement, max_censored_frac=max_censored_frac)
        halves.append({"synergy": call.call == "synergy", "rescue": call.call == "rescue",
                       "synthetic": bool(part["synthetic"].mean() >= p_fail_set_min)})
    return halves[0], halves[1]


def _whole_call(part: pd.DataFrame, cfg: ScreenConfig) -> tuple[RobustCall, dict[str, bool]]:
    call = robust_call(part["eps_M"], part["censored"], part["class"], relevance=cfg.relevance,
                       p_robust=cfg.p_robust, class_agreement=cfg.class_agreement,
                       max_censored_frac=cfg.max_censored_frac)
    return call, {"synergy": call.call == "synergy", "rescue": call.call == "rescue",
                  "synthetic": bool(part["synthetic"].mean() >= cfg.p_fail_set_min)}


def annotate_summary(run_dir: str | Path, *, write: bool = True) -> pd.DataFrame:
    """Fill ``top3_prcc`` and ``single_assumption`` of the ``summary`` table of a run (SPEC 7.7 item 5, 7.9).

    For every (set, phenotype) summarised over ensemble members that holds a call on all members - a robust
    ``P_syn`` / ``P_res`` call or a synthetic failure in at least ``p_fail_set_min`` of the members:

    * ``top3_prcc``: the three sampled quantities with the largest ``|PRCC|`` on ``eps_M`` over the members with
      an exact score, as ``"name:+0.62;name:-0.41;name:+0.33"``. Quantities: the sampled background constants
      and, for the alleles of the set, their effect-size scores (``z:<allele>``) and sign flips;
    * ``single_assumption``: True if splitting the members at the median of ONE such quantity removes a call the
      set holds on all members from one of the halves; ``single_assumption_by`` names the quantities (with their
      kind: provenance tag, ``effect_size`` or ``sign_flip``), strongest PRCC first;
    * ``sign_stability``: share of the members whose ``eps_M`` lies beyond the relevance floor on the side of
      the median.

    Rows without an ensemble or without a call keep ``""`` / False. Returns the annotated summary and, with
    ``write``, stores it in the run directory (the other tables are untouched).
    """
    store = run_store(run_dir)
    cfg = _config_of(store)
    summary = store.read("summary")
    summary["single_assumption_by"] = ""
    summary["sign_stability"] = np.nan
    if summary.empty or not (summary["basis"] == "ensemble").any():
        if write:
            store.write("summary", summary)
        return summary
    eps = store.read("epistasis")
    eps = eps[eps["member_id"] != NOMINAL_MEMBER]
    covariates, kinds = member_covariates(run_dir)
    background = [c for c in covariates.columns if kinds[c] not in ("effect_size", "sign_flip")]
    loci_of = store.read("genotypes").set_index("genotype_id")["loci"].to_dict()
    groups = {key: part for key, part in eps.groupby(["set_id", "phenotype"], sort=False)}
    top3, flags, by, stability = (summary[c].to_numpy(copy=True) for c in
                                  ("top3_prcc", "single_assumption", "single_assumption_by", "sign_stability"))
    for i, (set_id, phenotype, basis) in enumerate(zip(summary["set_id"], summary["phenotype"], summary["basis"])):
        part = groups.get((set_id, phenotype))
        if basis != "ensemble" or part is None:
            continue
        call, whole = _whole_call(part, cfg)
        stability[i] = call.sign_stability
        if not any(whole.values()):
            continue
        own = [c for allele in _set_alleles(loci_of.get(set_id, ())) for c in (_Z_PREFIX + allele, _FLIP_PREFIX + allele)
               if c in covariates.columns]
        columns = background + own
        if not columns:
            continue
        exact = part[(part["censored"] == 0) & part["eps_M"].notna()]
        ranking = prcc(covariates[columns].reindex(exact["member_id"].to_numpy()), exact["eps_M"].to_numpy(), columns)
        ranked = ranking[ranking["partial"] & ranking["prcc"].notna() & (ranking["prcc"] != 0.0)]
        top3[i] = ";".join(f"{name}:{value:+.2f}" for name, value in zip(ranked["name"].head(3),
                                                                         ranked["prcc"].head(3)))
        order = {name: rank for rank, name in enumerate(ranking["name"])}
        breaking = []
        for name in columns:
            halves = split_calls(part, covariates[name], relevance=cfg.relevance, p_robust=cfg.p_robust,
                                 class_agreement=cfg.class_agreement, max_censored_frac=cfg.max_censored_frac,
                                 p_fail_set_min=cfg.p_fail_set_min)
            if halves is not None and any(held and not (halves[0][kind] and halves[1][kind])
                                          for kind, held in whole.items()):
                breaking.append(name)
        breaking.sort(key=lambda name: order[name])
        flags[i] = bool(breaking)
        by[i] = ";".join(f"{name}[{kinds[name]}]" for name in breaking)
    summary["top3_prcc"], summary["single_assumption"] = top3, flags.astype(bool)
    summary["single_assumption_by"], summary["sign_stability"] = by, stability.astype(np.float64)
    if write:
        store.write("summary", summary)
    return summary
