"""Toy kernel: a closed-form stand-in for ``engine.evaluate.evaluate`` with PLANTED epistasis (SPEC 8.1, 8.4, 10).

The screen core (U6) and the report (U11) are developed against it; tests N13, C01 and C02 run on it. It has no
biology. For a row with log-multipliers ``x`` (one per name)::

    M_raw = M0 + SUM_i a_i x_i + SUM_{i<j} beta_ij x_i x_j + SUM_{i<j<k} tau_ijk x_i x_j x_k

which is the ``M = M0 + a.x + x'Bx`` of SPEC 8.4 with ``B = beta/2`` symmetric, plus an optional third-order
term. For two single-locus rows ``x_a e_a``, ``x_b e_b`` and their pair the primary score of SPEC 7.6 is
therefore exactly ``eps_M = M_ab - M_a - M_b + M_wt = beta_ab x_a x_b`` (up to rounding), and the trigenic score
of a triple is ``tau_abc x_a x_b x_c``. Margins are clipped to the search brackets with censor flags, as the real
margin search does.

Everything is elementwise per row (no BLAS), so a row's result is bitwise independent of its batch (N07, N08).
"""
from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Mapping, Sequence

import numpy as np

from ..params import ParamSet
from ..types import EvalResult, Margin

__all__ = ["ToyModel", "ToyEvaluator", "toy_evaluate", "toy_log_mult", "TOY_M0", "TOY_M0_IMM", "TOY_BRACKET",
           "TOY_BRACKET_IMM", "TOY_STD_LEVEL", "TOY_F_WT", "PLANTED_PAIRS"]

TOY_M0: float = 2.23                                #: wild-type M7 = M11 (the K = 1 value of SPEC 5.3)
TOY_M0_IMM: float = -4.5                            #: wild-type M_imm (first failing level 2^-4)
TOY_BRACKET: tuple[float, float] = (-1.0, 4.5)      #: search bracket of M7, M11 (log2 S)
TOY_BRACKET_IMM: tuple[float, float] = (-6.0, 0.0)  #: search bracket of M_imm (log2 E)
TOY_STD_LEVEL: float = 1.0                          #: scenario STD = ladder level log2 S = 1
TOY_HORIZON_Y: float = 40.0
TOY_LNF_FLOOR: float = float(np.log(1.0e-9))       #: floor of the toy ln(F/F_wt): F at the extinction threshold
TOY_F_WT: float = 1.31                              #: wild-type functional mass at ``STD`` (SPEC B.4: 1.31 at S = 2)
_DECOY_PREFIX = "num.decoy_"
_PAIR_DENSITY = 0.10        # share of name pairs with a hash-planted interaction
_TRIPLE_DENSITY = 0.02      # share of name triples with a hash-planted third-order term
_LOG_FLOOR = 1.0e-3         # a handle set to 0 enters as ln(1e-3)

#: Named planted pair coefficients ``beta`` (used when both names are present); all other pairs get a
#: hash-planted coefficient with probability 0.10, so any set of names has known interactions.
PLANTED_PAIRS: dict[tuple[str, str], float] = {
    ("slow.aox", "slow.q_mph"): -6.0,       # two buffers of one loop: both lowered -> strong synergy
    ("slow.f_mis", "slow.fold"): 2.5,       # load up, capacity down -> synergy
    ("fast.serca", "slow.f_mis"): 2.0,
    ("fast.f_ATP", "slow.nrf2"): 3.0,
    ("slow.chop", "slow.f_mis"): -1.0,      # suppression
    ("fast.v_GK", "slow.bim"): 0.0,         # explicitly additive
}


def _unit(*parts: str) -> float:
    """Deterministic uniform number in [0, 1) from names (independent of order of evaluation and of position)."""
    digest = hashlib.sha256("\x1f".join(parts).encode()).digest()
    return int.from_bytes(digest[:8], "little") / 2.0 ** 64


@dataclass(frozen=True, eq=False)
class ToyModel:
    """Coefficients of the toy kernel for an ordered tuple of handle names.

    ``linear[ph]`` is ``(P,)`` for phenotype ``ph`` in ``("M11", "M7", "M_imm")``; ``pairs`` holds
    ``(i, j, beta_ij)`` with ``i < j``; ``triples`` holds ``(i, j, k, tau_ijk)``. The same interaction terms enter
    all three phenotypes.
    """

    names: tuple[str, ...]
    linear: Mapping[str, np.ndarray]
    pairs: tuple[tuple[int, int, float], ...] = ()
    triples: tuple[tuple[int, int, int, float], ...] = ()
    M0: float = TOY_M0
    M0_imm: float = TOY_M0_IMM
    _index: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        if len(set(self.names)) != len(self.names):
            raise ValueError("ToyModel names must be unique")
        self._index.update({n: i for i, n in enumerate(self.names)})
        for ph in ("M11", "M7", "M_imm"):
            if np.shape(self.linear[ph]) != (len(self.names),):
                raise ValueError(f"linear[{ph!r}] must have shape ({len(self.names)},)")

    # ---- constructors
    @classmethod
    def default(cls, names: Sequence[str]) -> "ToyModel":
        """The standard planted model for ``names`` (deterministic in the names alone).

        Decoy parameters (``num.decoy_*``) get zero coefficients everywhere, so decoy loci have no effect (C02).
        """
        return _default_model(tuple(names))

    @classmethod
    def additive(cls, names: Sequence[str]) -> "ToyModel":
        """The default linear coefficients with no interaction term: every epistasis score is 0 (N13)."""
        base = _default_model(tuple(names))
        return cls(names=base.names, linear=base.linear, M0=base.M0, M0_imm=base.M0_imm)

    @classmethod
    def planted(cls, names: Sequence[str], pairs: Mapping[tuple[str, str], float] | None = None,
                triples: Mapping[tuple[str, str, str], float] | None = None,
                linear: Mapping[str, float] | None = None) -> "ToyModel":
        """A model with exactly the given interactions: ``pairs`` ``{(a, b): beta}``, ``triples``
        ``{(a, b, c): tau}``, ``linear`` ``{name: a}`` (applied to all three phenotypes; default 0)."""
        names = tuple(names)
        idx = {n: i for i, n in enumerate(names)}
        lin = np.array([float((linear or {}).get(n, 0.0)) for n in names])
        plist = tuple(sorted((*sorted((idx[a], idx[b])), float(v)) for (a, b), v in (pairs or {}).items()))
        tlist = tuple(sorted((*sorted((idx[a], idx[b], idx[c])), float(v))
                             for (a, b, c), v in (triples or {}).items()))
        if any(i == j for i, j, _ in plist) or any(len({i, j, k}) < 3 for i, j, k, _ in tlist):
            raise ValueError("interactions need distinct names")
        return cls(names=names, linear={"M11": lin, "M7": lin.copy(), "M_imm": lin.copy()}, pairs=plist,
                   triples=tlist)

    # ---- look-up of the planted truth
    def beta(self, a: str, b: str) -> float:
        """Planted pair coefficient of names ``a``, ``b`` (0 if none): ``eps_M = beta x_a x_b``."""
        i, j = sorted((self._index[a], self._index[b]))
        for pi, pj, value in self.pairs:
            if (pi, pj) == (i, j):
                return value
        return 0.0

    def tau(self, a: str, b: str, c: str) -> float:
        """Planted third-order coefficient (0 if none): trigenic score ``tau x_a x_b x_c``."""
        key = tuple(sorted((self._index[a], self._index[b], self._index[c])))
        for ti, tj, tk, value in self.triples:
            if (ti, tj, tk) == key:
                return value
        return 0.0

    def planted_pairs(self) -> dict[tuple[str, str], float]:
        """``{(name_i, name_j): beta}`` for the non-zero planted pairs."""
        return {(self.names[i], self.names[j]): v for i, j, v in self.pairs if v != 0.0}

    # ---- evaluation
    def raw_margins(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """Unclipped ``M11``, ``M7``, ``M_imm`` ``(N,)`` for log-multipliers ``x`` ``(N, P)``."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.names):
            raise ValueError(f"log_mult must have shape (N, {len(self.names)}), got {x.shape}")
        inter = np.zeros(x.shape[0])
        for i, j, value in self.pairs:
            if value != 0.0:
                inter = inter + value * x[:, i] * x[:, j]
        for i, j, k, value in self.triples:
            if value != 0.0:
                inter = inter + value * x[:, i] * x[:, j] * x[:, k]
        out = {}
        for ph, base in (("M11", self.M0), ("M7", self.M0), ("M_imm", self.M0_imm)):
            lin = np.zeros(x.shape[0])
            coef = self.linear[ph]
            for j in np.flatnonzero(coef):
                lin = lin + coef[j] * x[:, j]
            out[ph] = base + lin + inter
        return out


@lru_cache(maxsize=32)
def _default_model(names: tuple[str, ...]) -> ToyModel:
    real = [n for n in names if not n.startswith(_DECOY_PREFIX)]
    idx = {n: i for i, n in enumerate(names)}
    lin11 = np.zeros(len(names))
    lin7 = np.zeros(len(names))
    limm = np.zeros(len(names))
    for n in real:
        lin11[idx[n]] = -0.5 + 2.0 * _unit("a11", n)
        lin7[idx[n]] = lin11[idx[n]] + 0.6 * (_unit("a7", n) - 0.5)
        limm[idx[n]] = _unit("aimm", n) - 0.5
    named = {tuple(sorted(k)): v for k, v in PLANTED_PAIRS.items()}
    pairs = []
    for a, b in itertools.combinations(sorted(real), 2):
        if (a, b) in named:
            value = named[(a, b)]
        elif _unit("pair?", a, b) < _PAIR_DENSITY:
            value = round(6.0 * _unit("pair", a, b) - 3.0, 3)
        else:
            continue
        i, j = sorted((idx[a], idx[b]))
        pairs.append((i, j, float(value)))
    triples = []
    for a, b, c in itertools.combinations(sorted(real), 3):
        if _unit("triple?", a, b, c) < _TRIPLE_DENSITY:
            i, j, k = sorted((idx[a], idx[b], idx[c]))
            triples.append((i, j, k, round(4.0 * _unit("triple", a, b, c) - 2.0, 3)))
    return ToyModel(names=names, linear={"M11": lin11, "M7": lin7, "M_imm": limm}, pairs=tuple(sorted(pairs)),
                    triples=tuple(sorted(triples)))


def _censor(raw: np.ndarray, bracket: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Clip to the search bracket; censor flag -1 at the lower end, +1 at the upper end (SPEC 5.3)."""
    lo, hi = bracket
    flag = np.where(raw <= lo, -1, np.where(raw >= hi, 1, 0)).astype(np.int8)
    return np.clip(raw, lo, hi), flag


def toy_evaluate(log_mult: np.ndarray, names: Sequence[str], *, model: ToyModel | None = None,
                 immune: bool | np.ndarray = True) -> EvalResult:
    """Evaluate the toy kernel (SPEC 8.4): ``M = M0 + a.x + x'Bx`` with planted ``B``.

    Parameters
    ----------
    log_mult : ``(N, P)`` (or ``(P,)`` for one row) natural-log multipliers of the ``P`` handles ``names``
        relative to the reference (0 = wild type; for additive handles the shift itself).
    names : handle names, length ``P``; they select the planted coefficients of :meth:`ToyModel.default`.
    model : another :class:`ToyModel` over the same ``names`` (e.g. ``ToyModel.additive(names)``).
    immune : scalar or bool ``(N,)``; rows without the immune ladder get ``M_imm = NaN``, ``c_imm = 0``.

    Returns an :class:`~betacell.types.EvalResult` with every key of ``EVAL_STD_KEYS`` and ``EVAL_FLAG_KEYS``.
    A row of zeros is the wild type: ``M7 = M11 = TOY_M0`` exactly.
    """
    names = tuple(names)
    x = np.atleast_2d(np.asarray(log_mult, dtype=np.float64))
    if model is None:
        model = _default_model(names)
    elif model.names != names:
        raise ValueError("model.names differ from names")
    raw = model.raw_margins(x)
    n = x.shape[0]
    M11, c11 = _censor(raw["M11"], TOY_BRACKET)
    M7, c7 = _censor(raw["M7"], TOY_BRACKET)
    run_imm = np.broadcast_to(np.asarray(immune, dtype=bool), (n,))
    Mimm, cimm = _censor(raw["M_imm"], TOY_BRACKET_IMM)
    M_imm = np.where(run_imm, Mimm, np.nan)
    c_imm = np.where(run_imm, cimm, 0).astype(np.int8)

    lo = TOY_BRACKET[0]
    fail11 = raw["M11"] < TOY_STD_LEVEL
    fail7 = raw["M7"] < TOY_STD_LEVEL
    when = lambda r: TOY_HORIZON_Y * np.clip((r - lo) / (TOY_STD_LEVEL - lo), 0.0, 1.0)
    t_dx11 = np.where(fail11, when(raw["M11"]), np.nan)
    t_dx7 = np.where(fail7, when(raw["M7"]), np.nan)
    lnF = np.clip(0.1 * (raw["M11"] - model.M0) + np.where(fail11, 3.0 * (raw["M11"] - TOY_STD_LEVEL), 0.0),
                  TOY_LNF_FLOOR, 1.0)
    loss = np.clip(1.0 - np.exp(lnF), 0.0, 1.0) * fail11
    deficit7 = np.maximum(model.M0 - raw["M7"], 0.0)
    G1 = 5.0 + 0.8 * deficit7
    G_end = G1 + np.where(fail7, 4.0, 0.0)
    klass = np.where(fail11 & (loss >= 0.2), "cell_loss",
                     np.where(fail11, "secretory_failure",
                              np.where(raw["M11"] < model.M0 - 0.25, "reduced_margin", "normal")))
    std: dict[str, np.ndarray] = {
        "t_dx7": t_dx7, "t_dx11": t_dx11, "lnF": lnF, "F_end": TOY_F_WT * np.exp(lnF),
        "L_death_30": 0.3 * loss, "L_death_45": 0.6 * loss, "L_death_60": loss,
        "L_dediff_30": 0.15 * loss, "L_dediff_45": 0.3 * loss, "L_dediff_60": 0.5 * loss,
        "L_func_30": 0.075 * loss, "L_func_45": 0.15 * loss, "L_func_60": 0.25 * loss,
        "D_cum": loss.copy(), "G_fast_1y": G1, "G_fast_end": G_end, "I_fast_1y": 6.79 * np.exp(-0.2 * deficit7),
        "A1c_end": (G_end + 2.5944) / 1.5944, "hypo": np.zeros(n, dtype=bool), "class": klass,
    }
    flags: dict[str, np.ndarray] = {
        "clipped": np.zeros(n, dtype=bool), "extrapolated": np.zeros(n, dtype=bool),
        "nonmonotone": np.zeros(n, dtype=bool), "n_fallback": np.zeros(n, dtype=np.int64),
        "invalid": np.zeros(n, dtype=bool),
    }
    return EvalResult(margin=Margin(M7=M7, c7=c7, M11=M11, c11=c11, nonmonotone=np.zeros(n, dtype=bool)),
                      M_imm=M_imm, c_imm=c_imm, std=std, flags=flags)


def toy_log_mult(p: ParamSet, names: Sequence[str] | None = None) -> np.ndarray:
    """Log-multipliers ``(N, P)`` of a composed :class:`ParamSet` relative to the registry defaults.

    ``names`` defaults to all gene handles of the registry. A handle with a positive default enters as
    ``ln(value / default)`` (a value of 0 as ``ln(1e-3)``); a handle with default 0 (additive handles such as
    ``fast.gi_tone`` or ``slow.m_frac``) as ``value - default``.
    """
    reg = p.registry
    names = reg.gene_handles() if names is None else tuple(names)
    out = np.empty((p.n, len(names)), dtype=np.float64)
    for j, name in enumerate(names):
        default = reg[name].default
        value = p[name][:, 0]
        if default > 0.0:
            out[:, j] = np.log(np.maximum(value, _LOG_FLOOR * default) / default)
        else:
            out[:, j] = value - default
    return out


class ToyEvaluator:
    """The toy kernel behind the :class:`~betacell.types.Evaluator` protocol: ``ToyEvaluator()(p, immune=...)``.

    Drop-in for a closure over ``engine.evaluate.evaluate`` in the screen runner. ``names`` restricts the handles
    that have an effect (default: all gene handles of the row's registry); ``model`` overrides the planted model.
    Picklable. ``is_toy`` tells the screen runner that no model is behind the results: the acceptance gate of
    SPEC 9 does not apply to a toy run (and is recorded as not applied).
    """

    is_toy = True

    def __init__(self, names: Sequence[str] | None = None, model: ToyModel | None = None) -> None:
        if model is not None and names is not None and tuple(names) != model.names:
            raise ValueError("names differ from model.names")
        self.names: tuple[str, ...] | None = model.names if model is not None else (
            tuple(names) if names is not None else None)
        self.model = model

    def __call__(self, p: ParamSet, *, immune: bool | np.ndarray = False) -> EvalResult:
        names = p.registry.gene_handles() if self.names is None else self.names
        return toy_evaluate(toy_log_mult(p, names), names, model=self.model, immune=immune)
