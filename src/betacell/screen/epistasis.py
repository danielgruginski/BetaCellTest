"""Epistasis scores and classes (SPEC 7.6, Appendix B.1 item 11), computed within an ensemble member on paired
draws and then summarised over members (SPEC 7.7 items 3-4).

Scores (``wt`` = reference genotype of the same member; all margins in log2 units):

=============  =====================================================================================
``eps_M``      order 2: ``M_ab - M_a - M_b + M_wt``; order 3: the trigenic ``tau_abc``; order n:
               ``SUM over subsets T of S of (-1)^(|S| - |T|) M_T`` (primary; on ``M11``, ``M7``, ``M_imm``)
``eps_F``      the same on ``ln max(F, f_floor)`` at ``STD``: ``F`` is the functional mass of each genotype
               at the horizon (``evals.F_end``, fraction of the reference adult cell number), floored at 1e-3
               BEFORE the logarithm; the wild-type term is ``ln F_wt``, not 0
``eps_min``    ``M_S - min`` over the proper non-empty subsets of S (pairs: ``M_ab - min(M_a, M_b)``)
``eps_scaled`` ``eps / |M_x - M_additive|``, ``M_x`` = that minimum if ``eps > 0`` else the lower bracket
``eps_add``    ``M_S - (M_wt + SUM_i (M_i - M_wt))``: deviation from additivity over the singles (= ``eps_M``
               for pairs; available for beam sets whose intermediate subsets were not evaluated)
=============  =====================================================================================

The interaction is evaluated as an iterated difference (difference over locus 1 of the difference over locus 2
...), which is algebraically the inclusion-exclusion sum and makes a locus without any effect (a sham allele, a
decoy) give ``eps_M = 0`` EXACTLY in floating point (test C01), in any position of the set.

Classes per member with noise floor ``tau`` - the decision table of SPEC 7.6, exclusive and exhaustive for an
uncensored pair (``M_min = min(M_a, M_b)``; *sign epistasis* = an allele whose effect alone and in the partner
background have opposite signs, both beyond ``tau``, which implies ``|eps_M| > 2 tau``):

====================  ================  ==========================  ===================
``eps_M``             sign epistasis    ``M_ab`` vs ``M_min``       class
====================  ================  ==========================  ===================
``< -tau``            yes               any                         ``sign_harmful``
``< -tau``            no                ``M_ab <  M_min - tau``     ``synergistic``
``< -tau``            no                ``M_ab >= M_min - tau``     ``diminishing``
``[-tau, tau]``       (impossible)      any                         ``additive``
``> tau``             yes               any                         ``sign_protective``
``> tau``             no                ``M_ab >  M_min + tau``     ``suppressive``
``> tau``             no                ``M_ab <= M_min + tau``     ``buffering``
====================  ================  ==========================  ===================

``sign_harmful`` is a protective allele that turns harmful in the partner background (with ``eps_M < 0`` the
flipping allele is always the protective one); ``sign_protective`` a harmful allele that turns protective. Sets
of order 3 and more have no sign rows. Sets whose loci share a parameter are ``dose_response``, never epistasis
(SPEC 6.4). A censored term makes ``eps`` an inequality (column ``censored``: -1 = true value <= reported, +1 =
>=, 2 = indeterminate); the class is kept only where the inequality decides it, else it is ``censored``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..config import ScreenConfig, config_from_mapping
from ..params import ParamRegistry
from .space import NOMINAL_MEMBER
from .store import RunStore

__all__ = [
    "PHENOTYPES", "EPISTASIS_CLASSES", "HARMFUL_CLASSES", "PROTECTIVE_CLASSES", "EPISTASIS_COLUMNS",
    "SUMMARY_COLUMNS",
    "interaction", "eps_pair", "trigenic", "eps_min", "eps_scaled", "censor_direction", "sign_epistasis",
    "classify", "epistasis_table", "summarize", "modules_table", "candidate_tables", "default_lower",
    "compute_epistasis",
]

PHENOTYPES: tuple[str, ...] = ("M11", "M7", "M_imm")
_CENSOR_COLUMN = {"M11": "c11", "M7": "c7", "M_imm": "c_imm"}
_EVENT_COLUMN = {"M11": "t_dx11", "M7": "t_dx7", "M_imm": None}       # event at STD behind "synthetic failure"
_RULE_SENSITIVE = {"M11": True, "M7": False, "M_imm": True}           # phenotypes read from the dx11 definition
EPISTASIS_CLASSES: tuple[str, ...] = ("additive", "synergistic", "diminishing", "sign_harmful", "buffering",
                                      "suppressive", "sign_protective", "dose_response", "censored", "incomplete",
                                      "invalid")
#: Classes of the ranked tables of SPEC 7.9: table 2 (mechanistic synergies) and table 3 (rescues, suppressors).
HARMFUL_CLASSES: tuple[str, ...] = ("synergistic", "sign_harmful")
PROTECTIVE_CLASSES: tuple[str, ...] = ("buffering", "suppressive", "sign_protective")
#: Columns of ``epistasis`` (SPEC 7.9) followed by the supporting columns this implementation adds.
EPISTASIS_COLUMNS: tuple[str, ...] = (
    "set_id", "order", "phenotype", "member_id", "eps_M", "eps_F", "eps_min", "eps_scaled", "tau", "class",
    "censored", "eps_add", "M_set", "M_additive", "M_worst", "synthetic", "sign_epistasis", "definition_driven",
    "complete")
#: Columns of ``summary`` (SPEC 7.9) plus supporting columns; ``top3_prcc`` and ``single_assumption`` are filled
#: by ``screen/sensitivity.py``.
SUMMARY_COLUMNS: tuple[str, ...] = (
    "set_id", "phenotype", "median", "q05", "q95", "P_fail", "P_syn", "P_res", "class_mode", "n_censored",
    "robust", "confidence", "min_evidence", "labels", "top3_prcc", "single_assumption",
    "order", "basis", "n_members", "class_freq", "P_fail_single", "P_synthetic", "P_sign_harmful", "nominal_eps",
    "nominal_class", "definition_driven", "kinds")


# ---------------------------------------------------------------------------------------------------------------------
# formulas (elementwise numpy)
# ---------------------------------------------------------------------------------------------------------------------
def interaction(values: np.ndarray, order: int) -> np.ndarray:
    """Interaction of ``order`` loci (SPEC 7.6 "order n") from the values of all ``2^order`` subsets.

    ``values`` has ``order`` leading axes of size 2; index 1 on axis ``i`` means locus ``i`` is present, so
    ``values[0, ..., 0]`` is the wild type and ``values[1, ..., 1]`` the full set. Trailing axes are batch axes.
    Returns ``SUM_T (-1)^(order - |T|) M_T`` as an iterated difference.
    """
    out = np.asarray(values, dtype=np.float64)
    if out.ndim < order or out.shape[:order] != (2,) * order:
        raise ValueError(f"values must have {order} leading axes of size 2, got shape {out.shape}")
    for _ in range(order):
        out = out[1] - out[0]
    return out


def eps_pair(M_ab: Any, M_a: Any, M_b: Any, M_wt: Any) -> np.ndarray:
    """``eps_M = M_ab - M_a - M_b + M_wt`` (SPEC 7.6), evaluated as ``(M_ab - M_b) - (M_a - M_wt)``."""
    M_ab, M_a, M_b, M_wt = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (M_ab, M_a, M_b, M_wt)))
    return interaction(np.stack([np.stack([M_wt, M_b]), np.stack([M_a, M_ab])]), 2)


def trigenic(M_abc: Any, M_ab: Any, M_ac: Any, M_bc: Any, M_a: Any, M_b: Any, M_c: Any, M_wt: Any) -> np.ndarray:
    """``tau_abc = M_abc - M_ab - M_ac - M_bc + M_a + M_b + M_c - M_wt`` (SPEC 7.6)."""
    M_abc, M_ab, M_ac, M_bc, M_a, M_b, M_c, M_wt = np.broadcast_arrays(
        *(np.asarray(v, dtype=np.float64) for v in (M_abc, M_ab, M_ac, M_bc, M_a, M_b, M_c, M_wt)))
    cube = np.stack([np.stack([np.stack([M_wt, M_c]), np.stack([M_b, M_bc])]),
                     np.stack([np.stack([M_a, M_ac]), np.stack([M_ab, M_abc])])])
    return interaction(cube, 3)


def eps_min(M_ab: Any, M_a: Any, M_b: Any) -> np.ndarray:
    """``M_ab - min(M_a, M_b)``: 0 for two lesions of one linear pathway (SPEC 7.6)."""
    return np.asarray(M_ab, dtype=np.float64) - np.minimum(M_a, M_b)


def eps_scaled(eps: Any, M_worst: Any, M_additive: Any, lower: float = -1.0) -> np.ndarray:
    """``eps / |M_x - M_additive|`` with ``M_x = M_worst`` (``min(M_a, M_b)``) if ``eps > 0`` else the lower
    bracket; ``M_additive = M_a + M_b - M_wt``. Clipped to [-1, 1]; NaN where the denominator is 0 (SPEC 7.6)."""
    eps = np.asarray(eps, dtype=np.float64)
    M_x = np.where(eps > 0.0, M_worst, lower)
    denom = np.abs(M_x - np.asarray(M_additive, dtype=np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = np.where(denom > 0.0, eps / np.where(denom > 0.0, denom, 1.0), np.nan)
    return np.clip(scaled, -1.0, 1.0)


def censor_direction(censor: np.ndarray, signs: np.ndarray, axis: int = 0) -> np.ndarray:
    """Inequality carried by a signed sum of censored terms (SPEC 5.3, 7.6).

    ``censor`` holds the flags of the terms along ``axis`` (-1: true value <= reported, +1: >=, 0 exact),
    ``signs`` their coefficients. Returns per sum: 0 exact; -1 the true sum is <= the reported one; +1 it is >=;
    2 indeterminate (terms pull both ways).
    """
    censor = np.asarray(censor)
    shape = [1] * censor.ndim
    shape[axis] = -1
    direction = np.sign(np.asarray(signs, dtype=np.float64)).reshape(shape) * censor
    up = (direction > 0).any(axis=axis)
    down = (direction < 0).any(axis=axis)
    return np.where(up & down, 2, np.where(up, 1, np.where(down, -1, 0))).astype(np.int8)


def sign_epistasis(M_ab: Any, M_a: Any, M_b: Any, M_wt: Any, tau: float = 0.15) -> np.ndarray:
    """True where an allele's effect alone and its effect in the partner background have opposite signs, both
    beyond ``tau`` (SPEC 7.6)."""
    M_ab, M_a, M_b, M_wt = (np.asarray(v, dtype=np.float64) for v in (M_ab, M_a, M_b, M_wt))

    def flips(alone: np.ndarray, in_background: np.ndarray) -> np.ndarray:
        return (alone * in_background < 0.0) & (np.abs(alone) > tau) & (np.abs(in_background) > tau)

    return flips(M_a - M_wt, M_ab - M_b) | flips(M_b - M_wt, M_ab - M_a)


def _classify(eps: np.ndarray, M_set: np.ndarray, M_worst: np.ndarray, sign: np.ndarray, tau: Any) -> np.ndarray:
    """The decision table of SPEC 7.6 (module docstring); ``M_worst`` is the lowest margin among the proper
    subsets (``min(M_a, M_b)`` for a pair), ``sign`` the sign-epistasis flag (False for orders above 2)."""
    negative, positive = eps < -tau, eps > tau
    worse, better = M_set < M_worst - tau, M_set > M_worst + tau
    out = np.full(np.shape(eps), "additive", dtype=object)
    out[negative & worse] = "synergistic"
    out[negative & ~worse] = "diminishing"
    out[negative & sign] = "sign_harmful"
    out[positive & better] = "suppressive"
    out[positive & ~better] = "buffering"
    out[positive & sign] = "sign_protective"
    out[np.isnan(eps)] = "incomplete"
    return out


def classify(eps_M: Any, M_ab: Any, M_a: Any, M_b: Any, M_wt: Any, tau: float = 0.15) -> np.ndarray:
    """Class of a pair in one member from uncensored margins: the decision table of SPEC 7.6.

    Returns an object array with exactly one of ``additive``, ``synergistic``, ``diminishing``, ``sign_harmful``,
    ``buffering``, ``suppressive``, ``sign_protective`` per element. Sign epistasis takes precedence in both
    directions, so that a protective allele that turns harmful in the partner background is never reported as
    ``synergistic`` or ``diminishing``.
    """
    eps_M, M_ab, M_a, M_b, M_wt = np.broadcast_arrays(
        *(np.asarray(v, dtype=np.float64) for v in (eps_M, M_ab, M_a, M_b, M_wt)))
    return _classify(eps_M, M_ab, np.minimum(M_a, M_b), sign_epistasis(M_ab, M_a, M_b, M_wt, tau), tau)


# ---------------------------------------------------------------------------------------------------------------------
# table of scores per (set, phenotype, member)
# ---------------------------------------------------------------------------------------------------------------------
def default_lower(profile: str = "human", calibrated: bool = True) -> dict[str, float]:
    """Lower search brackets of the three margins from the registry (``num.ladder_lo``, ``num.imm_lo``)."""
    p = ParamRegistry.load(profile, calibrated=calibrated).defaults()
    return {"M11": p.scalar("num.ladder_lo"), "M7": p.scalar("num.ladder_lo"), "M_imm": p.scalar("num.imm_lo")}


def _pivot(evals: pd.DataFrame, gindex: Mapping[str, int], members: Sequence[int], column: str,
           fill: float) -> np.ndarray:
    out = np.full((len(gindex), len(members)), fill, dtype=np.float64)
    if column in evals.columns:
        out[evals["_g"].to_numpy(), evals["_m"].to_numpy()] = evals[column].to_numpy(dtype=np.float64)
    return out


def _prepare(evals: pd.DataFrame, genotypes: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int], list[int]]:
    gindex = {gid: i for i, gid in enumerate(genotypes["genotype_id"])}
    ev = evals[evals["genotype_id"].isin(gindex.keys())].drop_duplicates(["genotype_id", "member_id"]).copy()
    members = sorted(int(m) for m in ev["member_id"].unique())
    mindex = {m: i for i, m in enumerate(members)}
    ev["_g"] = ev["genotype_id"].map(gindex).to_numpy(dtype=np.int64)
    ev["_m"] = ev["member_id"].map(mindex).to_numpy(dtype=np.int64)
    return ev, gindex, members


def epistasis_table(evals: pd.DataFrame, genotypes: pd.DataFrame, *, tau: float = 0.15, f_floor: float = 1.0e-3,
                    lower: Mapping[str, float] | None = None,
                    phenotypes: Sequence[str] = PHENOTYPES) -> pd.DataFrame:
    """Scores of every evaluated set of order >= 2 in every member (columns :data:`EPISTASIS_COLUMNS`).

    ``evals``: rows of the ``evals`` table (``genotype_id, member_id``, margins with censor flags, ``t_dx7``,
    ``t_dx11``, ``F_end``, ``invalid`` and optionally ``dx11_rule``); a (genotype, member) present more than once
    counts once. ``eps_F`` is the interaction of ``ln max(F_end, f_floor)`` (SPEC 7.6: functional mass floored at
    ``f_floor`` in absolute units, the wild-type term being ``ln F_wt``). ``genotypes``: ``genotype_id``, ``loci`` (list of locus ids; the empty list is the wild type)
    and optionally ``shared_params`` (non-empty = dose-response set). ``lower``: lower bracket per phenotype
    (default -1 for ``M7`` / ``M11``, -6 for ``M_imm``). The noise floor of an order-n interaction is
    ``tau * 2^(n - 2)`` (it has ``2^n`` terms; SPEC 7.6 derives ``tau`` for 4).

    A row is written where the set itself has a value for the phenotype in that member. ``eps_M`` is NaN (class
    ``incomplete``) where a subset was not evaluated in that member, and where a term is ``invalid`` (class
    ``invalid``).
    """
    lower = {"M11": -1.0, "M7": -1.0, "M_imm": -6.0, **dict(lower or {})}
    if evals.empty or genotypes.empty:
        return pd.DataFrame(columns=list(EPISTASIS_COLUMNS))
    if "F_end" not in evals.columns:
        raise ValueError("evals has no column F_end (functional mass at the STD horizon): eps_F of SPEC 7.6 "
                         "cannot be computed from lnF = ln(F/F_wt) alone")
    ev, gindex, members = _prepare(evals, genotypes)
    loci_lists = [tuple(l) for l in genotypes["loci"]]
    lookup = {frozenset(l): i for i, l in enumerate(loci_lists)}
    shared = (np.array([len(s) > 0 for s in genotypes["shared_params"]], dtype=bool)
              if "shared_params" in genotypes.columns else np.zeros(len(loci_lists), dtype=bool))
    ids = genotypes["genotype_id"].to_numpy(dtype=object)
    member_arr = np.asarray(members, dtype=np.int64)
    present = _pivot(ev.assign(_one=1.0), gindex, members, "_one", 0.0) > 0.0
    invalid = _pivot(ev, gindex, members, "invalid", 0.0) > 0.0
    lnF = np.log(np.maximum(_pivot(ev, gindex, members, "F_end", np.nan), f_floor))
    rule = np.zeros(present.shape)
    if "dx11_rule" in ev.columns:
        rule = _pivot(ev.assign(_rule=(ev["dx11_rule"].to_numpy(dtype=object) != "standard").astype(float)),
                      gindex, members, "_rule", 0.0)
    orders = sorted({len(l) for l in loci_lists if len(l) >= 2})
    frames: list[pd.DataFrame] = []
    for ph in phenotypes:
        M = _pivot(ev, gindex, members, ph, np.nan)
        C = _pivot(ev, gindex, members, _CENSOR_COLUMN[ph], 0.0).astype(np.int8)
        event_col = _EVENT_COLUMN[ph]
        fails = ~np.isnan(_pivot(ev, gindex, members, event_col, np.nan)) if event_col else np.zeros(M.shape, bool)
        for n in orders:
            rows = np.array([i for i, l in enumerate(loci_lists) if len(l) == n], dtype=np.int64)
            frames.append(_score_order(n, rows, loci_lists, lookup, M, C, lnF, fails, present, invalid, rule,
                                       shared, ids, member_arr, ph, tau, lower[ph], event_col is not None))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(EPISTASIS_COLUMNS))
    return out.sort_values(["order", "set_id", "phenotype", "member_id"], kind="stable", ignore_index=True)


def _score_order(n: int, rows: np.ndarray, loci_lists: Sequence[tuple[str, ...]],
                 lookup: Mapping[frozenset, int], M: np.ndarray, C: np.ndarray, lnF: np.ndarray, fails: np.ndarray,
                 present: np.ndarray, invalid: np.ndarray, rule: np.ndarray, shared: np.ndarray, ids: np.ndarray,
                 members: np.ndarray, phenotype: str, tau: float, lower: float, has_event: bool) -> pd.DataFrame:
    """Scores of all sets of one order for one phenotype; arrays are (sets, members)."""
    n_sub = 2 ** n
    full = n_sub - 1
    # subset b contains locus i iff bit (n - 1 - i) of b is set, so that reshaping the subset axis to (2,) * n
    # puts locus i on axis i (C order)
    sub = np.full((rows.size, n_sub), -1, dtype=np.int64)
    for r, g in enumerate(rows):
        loci = loci_lists[g]
        for b in range(n_sub):
            sub[r, b] = lookup.get(frozenset(loci[i] for i in range(n) if b >> (n - 1 - i) & 1), -1)
    have = (sub >= 0)[:, :, None] & present[np.maximum(sub, 0)]                 # (R, 2^n, Mm)
    safe = np.maximum(sub, 0)
    vals = np.where(have, M[safe], np.nan)
    cens = np.where(have, C[safe], 0)
    bad = (have & invalid[safe]).any(axis=1)
    size = np.array([bin(b).count("1") for b in range(n_sub)])
    signs = np.where((n - size) % 2 == 0, 1.0, -1.0)
    single_bits = [1 << (n - 1 - i) for i in range(n)]
    proper = [b for b in range(1, full)]

    def cube(a: np.ndarray) -> np.ndarray:
        return np.moveaxis(a, 1, 0).reshape((2,) * n + (rows.size, members.size))

    eps = interaction(cube(vals), n)
    eps_F = interaction(cube(np.where(have, lnF[safe], np.nan)), n)
    M_set, M_wt = vals[:, full], vals[:, 0]
    singles = vals[:, single_bits]                                              # (R, n, Mm)
    M_additive = M_wt + (singles - M_wt[:, None, :]).sum(axis=1)
    eps_add = eps if n == 2 else M_set - M_additive
    lower_sets = vals[:, proper]
    with np.errstate(all="ignore"):
        M_worst = np.where(np.isnan(singles).any(axis=1), np.nan,
                           np.nanmin(np.where(np.isnan(lower_sets), np.inf, lower_sets), axis=1))
    complete = have.all(axis=1) & ~np.isnan(vals).any(axis=1)
    tau_n = tau * 2.0 ** (n - 2)

    if n == 2:
        sign = sign_epistasis(M_set, singles[:, 0], singles[:, 1], M_wt, tau_n)
    else:
        sign = np.zeros(eps.shape, dtype=bool)
    klass = _classify(eps, M_set, M_worst, sign, tau_n)
    direction = np.where(complete, censor_direction(cens, signs, axis=1),
                         censor_direction(cens[:, [full, 0] + single_bits],
                                          np.array([1.0, n - 1.0] + [-1.0] * n), axis=1))
    lower_exact = (np.delete(cens, full, axis=1) == 0).all(axis=1)
    top = cens[:, full]
    decided = ((direction == 0)
               | (lower_exact & (top == -1) & np.isin(klass, HARMFUL_CLASSES))
               | (lower_exact & (top == 1) & np.isin(klass, ("suppressive", "sign_protective"))))
    klass = np.where(complete & ~decided, "censored", klass)
    klass = np.where(shared[rows][:, None] & complete, "dose_response", klass)
    klass = np.where(bad, "invalid", klass)
    eps = np.where(bad, np.nan, eps)

    singles_have = have[:, single_bits].all(axis=1)
    sub_fail = (have & fails[safe])
    synthetic = (sub_fail[:, full] & singles_have & ~sub_fail[:, 1:full].any(axis=1)) if has_event \
        else np.zeros(eps.shape, dtype=bool)
    rules = np.where(have, rule[safe], np.nan)
    with np.errstate(all="ignore"):
        mixed = np.nanmax(rules, axis=1) != np.nanmin(rules, axis=1)
    definition = mixed & _RULE_SENSITIVE[phenotype]

    keep = have[:, full] & ~np.isnan(M_set)
    r_idx, m_idx = np.nonzero(keep)
    take = lambda a: a[r_idx, m_idx]
    return pd.DataFrame({
        "set_id": ids[rows][r_idx], "order": np.full(r_idx.size, n, dtype=np.int64),
        "phenotype": np.full(r_idx.size, phenotype, dtype=object), "member_id": members[m_idx],
        "eps_M": take(eps), "eps_F": take(eps_F), "eps_min": take(M_set - M_worst),
        "eps_scaled": take(eps_scaled(eps_add, M_worst, M_additive, lower)),
        "tau": np.full(r_idx.size, tau_n), "class": take(klass).astype(object),
        "censored": take(direction).astype(np.int64), "eps_add": take(np.where(bad, np.nan, eps_add)),
        "M_set": take(M_set), "M_additive": take(M_additive), "M_worst": take(M_worst),
        "synthetic": take(synthetic), "sign_epistasis": take(sign), "definition_driven": take(definition),
        "complete": take(complete),
    }, columns=list(EPISTASIS_COLUMNS))


# ---------------------------------------------------------------------------------------------------------------------
# summary over members (SPEC 7.7 items 3-4)
# ---------------------------------------------------------------------------------------------------------------------
def _p_fail(evals: pd.DataFrame) -> pd.DataFrame:
    """Per genotype: share of members with ``dx11`` / ``dx7`` at ``STD``, over the ensemble members if the
    genotype has any, else the nominal individual. Index genotype_id; columns M11, M7, M_imm."""
    ev = evals.drop_duplicates(["genotype_id", "member_id"])
    ens = ev["member_id"].to_numpy() >= 0
    in_ens = ev["genotype_id"].isin(set(ev.loc[ens, "genotype_id"])).to_numpy()
    use = ev[ens | ~in_ens]
    frame = pd.DataFrame({"genotype_id": use["genotype_id"].to_numpy(dtype=object),
                          "M11": ~np.isnan(use["t_dx11"].to_numpy(dtype=np.float64)),
                          "M7": ~np.isnan(use["t_dx7"].to_numpy(dtype=np.float64))})
    out = frame.groupby("genotype_id", sort=False)[["M11", "M7"]].mean()
    out["M_imm"] = out["M11"]
    return out


def summarize(eps: pd.DataFrame, evals: pd.DataFrame, genotypes: pd.DataFrame, *, relevance: float = 0.25,
              p_robust: float = 0.8, class_agreement: float = 0.8, max_censored_frac: float = 0.2) -> pd.DataFrame:
    """Per (set, phenotype) summary over members (columns :data:`SUMMARY_COLUMNS`; SPEC 7.7 items 3-4, 7.9).

    Sets that were evaluated in ensemble members are summarised over those (``basis = "ensemble"``), the others
    over the nominal individual alone (``basis = "nominal"``, never ``robust``). Censored members are counted in
    ``n_censored`` and excluded from the quantiles; a censored member still counts towards ``P_syn`` / ``P_res``
    where its inequality settles the comparison. ``robust``: ``P_syn`` or ``P_res`` at least ``p_robust``, the
    modal class in at least ``class_agreement`` of the members, censored members at most ``max_censored_frac``.
    ``P_fail``: share of members with the event (``dx11``; ``dx7`` for ``M7``) at ``STD``; ``P_fail_single``:
    the largest such share among the set's single loci. ``labels``: the quarantine and caveat labels of the
    set's genotype (SPEC 9.6; ``genotypes.labels``), so that no table made from the summary can show a
    quarantined, direction-only or calibrated-severity allele without saying so. ``P_sign_harmful``: share of members in which the pair is
    ``sign_harmful`` (shown even where another class is the modal one).
    """
    if eps.empty:
        return pd.DataFrame(columns=list(SUMMARY_COLUMNS))
    key = ["set_id", "phenotype"]
    ens = eps[eps["member_id"] >= 0]
    nom = eps[eps["member_id"] < 0]
    if len(ens):
        ens_keys = pd.MultiIndex.from_frame(ens[key].drop_duplicates())
        nom_only = nom[~pd.MultiIndex.from_frame(nom[key]).isin(ens_keys)]
    else:
        nom_only = nom
    work = pd.concat([ens.assign(basis="ensemble"), nom_only.assign(basis="nominal")], ignore_index=True)
    cens = work["censored"].to_numpy()
    value = work["eps_M"].to_numpy(dtype=np.float64)
    exact = (cens == 0) & ~np.isnan(value)
    work["_exact"] = np.where(exact, value, np.nan)
    work["_cens"] = (cens != 0) | (work["class"].to_numpy(dtype=object) == "censored")
    work["_syn"] = (value < -relevance) & np.isin(cens, (0, -1))
    work["_res"] = (value > relevance) & np.isin(cens, (0, 1))
    work["_harm"] = work["class"].to_numpy(dtype=object) == "sign_harmful"
    grouped = work.groupby(key, sort=True)
    out = grouped.agg(order=("order", "first"), basis=("basis", "first"), n_members=("member_id", "size"),
                      n_censored=("_cens", "sum"), P_syn=("_syn", "mean"), P_res=("_res", "mean"),
                      P_synthetic=("synthetic", "mean"), P_sign_harmful=("_harm", "mean"),
                      definition_driven=("definition_driven", "any"))
    quant = grouped["_exact"].quantile([0.05, 0.5, 0.95]).unstack()
    out["q05"], out["median"], out["q95"] = quant[0.05], quant[0.5], quant[0.95]
    counts = work.groupby(key + ["class"], sort=True).size().rename("n").reset_index()
    counts = counts.sort_values(key + ["n", "class"], ascending=[True, True, False, True], kind="stable")
    mode = counts.drop_duplicates(key).set_index(key)
    out["class_mode"] = mode["class"]
    out["class_freq"] = mode["n"] / out["n_members"]
    nominal = nom.drop_duplicates(key).set_index(key)
    out["nominal_eps"] = nominal["eps_M"].reindex(out.index)
    out["nominal_class"] = nominal["class"].reindex(out.index).fillna("")
    out = out.reset_index()

    gen = genotypes.set_index("genotype_id")
    single_id = {tuple(l)[0]: gid for gid, l in zip(genotypes["genotype_id"], genotypes["loci"]) if len(l) == 1}
    p_fail = _p_fail(evals)
    set_ids = out["set_id"].to_numpy(dtype=object)
    phen = out["phenotype"].to_numpy(dtype=object)
    fail_of = {ph: p_fail[ph].to_dict() for ph in PHENOTYPES}
    out["P_fail"] = [fail_of[ph].get(s, np.nan) for s, ph in zip(set_ids, phen)]
    loci_of = gen["loci"].to_dict()
    out["P_fail_single"] = [
        max((fail_of[ph].get(single_id.get(l, ""), np.nan) for l in loci_of[s]), default=np.nan)
        for s, ph in zip(set_ids, phen)]
    for column, source in (("confidence", "min_mapping"), ("min_evidence", "min_evidence"), ("kinds", "kinds"),
                           ("labels", "labels")):
        values = gen[source].to_dict() if source in gen.columns else {}
        out[column] = [values.get(s, "") for s in set_ids]
    out["robust"] = ((out["basis"] == "ensemble")
                     & ((out["P_syn"] >= p_robust) | (out["P_res"] >= p_robust))
                     & (out["class_freq"] >= class_agreement)
                     & (out["n_censored"] <= max_censored_frac * out["n_members"]))
    out["n_censored"] = out["n_censored"].astype(np.int64)
    out["top3_prcc"] = ""
    out["single_assumption"] = False
    return out[list(SUMMARY_COLUMNS)]


def modules_table(eps: pd.DataFrame, genotypes: pd.DataFrame, locus_module: Mapping[str, str], *,
                  phenotype: str = "M11", tau: float = 0.15,
                  exclude_modules: Iterable[str] = ("controls", "dose")) -> pd.DataFrame:
    """``modules`` table of SPEC 7.9: per unordered module pair the mean ``eps_M`` of its locus pairs, the
    share below ``-tau`` and the number of pairs. One value per pair: the nominal individual's, or the median
    over members where the pair has no nominal row. Censored, invalid and dose-response pairs are left out."""
    columns = ["module_a", "module_b", "mean_eps_M", "frac_negative", "n"]
    pairs = eps[(eps["order"] == 2) & (eps["phenotype"] == phenotype) & (eps["censored"] == 0)
                & ~eps["class"].isin(("dose_response", "invalid", "incomplete", "censored"))]
    if pairs.empty:
        return pd.DataFrame(columns=columns)
    nominal = pairs[pairs["member_id"] == NOMINAL_MEMBER].set_index("set_id")["eps_M"]
    median = pairs[pairs["member_id"] >= 0].groupby("set_id")["eps_M"].median()
    value = nominal.combine_first(median)
    loci_of = genotypes.set_index("genotype_id")["loci"].to_dict()
    skip = set(exclude_modules)
    records = []
    for set_id, v in value.items():
        a, b = sorted(locus_module.get(l, "") for l in loci_of[set_id])
        if a in skip or b in skip:
            continue
        records.append((a, b, v))
    if not records:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(records, columns=["module_a", "module_b", "eps"])
    frame["neg"] = frame["eps"] < -tau
    out = frame.groupby(["module_a", "module_b"], sort=True).agg(
        mean_eps_M=("eps", "mean"), frac_negative=("neg", "mean"), n=("eps", "size")).reset_index()
    out["n"] = out["n"].astype(np.int64)
    return out[columns]


def candidate_tables(summary: pd.DataFrame, *, relevance: float = 0.25, p_robust: float = 0.8,
                     p_fail_single_max: float = 0.1, p_fail_set_min: float = 0.5,
                     phenotype: str = "M11") -> dict[str, pd.DataFrame]:
    """The three candidate lists of SPEC 7.9 before quarantine and confidence filtering (``screen/rank.py``):

    ``"synthetic"``: every single locus fails in fewer than ``p_fail_single_max`` of the members and the set is a
    synthetic failure (it fails, its singles and every evaluated proper subset do not: SPEC 7.3 "minimal failing
    set") in at least ``p_fail_set_min``; ``"synergy"``: modal class ``synergistic`` or ``sign_harmful`` with a
    robust ``P_syn``; ``"rescue"``: modal class ``buffering``, ``suppressive`` or ``sign_protective`` with a
    robust ``P_res``. A modal sign class held by at least ``p_robust`` of the members qualifies by itself. Sets summarised over the nominal individual only (no ensemble) qualify on their nominal score
    beyond ``relevance`` and keep ``robust = False``. Nothing is filtered by locus kind: control loci must stay
    out by their scores (test C02).
    """
    if summary.empty:
        return {name: summary.copy() for name in ("synthetic", "synergy", "rescue")}
    s = summary[summary["phenotype"] == phenotype]
    nominal = s["basis"] == "nominal"
    synthetic = s[(s["P_fail_single"] < p_fail_single_max) & (s["P_synthetic"] >= p_fail_set_min)]
    agreed = nominal | (s["class_freq"] >= p_robust)
    called_syn = (s["robust"] & (s["P_syn"] >= p_robust)) | (nominal & (s["nominal_eps"] < -relevance))
    synergy = s[(called_syn & s["class_mode"].isin(HARMFUL_CLASSES)) | ((s["class_mode"] == "sign_harmful") & agreed)]
    called_res = (s["robust"] & (s["P_res"] >= p_robust)) | (nominal & (s["nominal_eps"] > relevance))
    rescue = s[(called_res & s["class_mode"].isin(PROTECTIVE_CLASSES))
               | ((s["class_mode"] == "sign_protective") & agreed)]
    return {
        "synthetic": synthetic.sort_values(["P_fail", "median", "set_id"], ascending=[False, True, True],
                                           kind="stable", ignore_index=True),
        "synergy": synergy.sort_values(["median", "set_id"], kind="stable", ignore_index=True),
        "rescue": rescue.sort_values(["median", "set_id"], ascending=[False, True], kind="stable",
                                     ignore_index=True),
    }


# ---------------------------------------------------------------------------------------------------------------------
# run directory
# ---------------------------------------------------------------------------------------------------------------------
def _config_of(store: RunStore) -> ScreenConfig:
    manifest = store.read_manifest()
    if manifest is None:
        raise FileNotFoundError(f"{store.root}: no manifest.json; not a screen run directory")
    return config_from_mapping(manifest["config"])


def compute_epistasis(run_dir: str | Path) -> pd.DataFrame:
    """Score a finished run (SPEC 8.4): reads ``evals`` and ``genotypes``, writes ``epistasis``, ``summary`` and
    ``modules`` into ``run_dir`` and returns the ``epistasis`` table."""
    store = RunStore(run_dir)
    cfg = _config_of(store)
    evals, genotypes = store.read("evals"), store.read("genotypes")
    eps = epistasis_table(evals, genotypes, tau=cfg.tau, f_floor=cfg.f_floor,
                          lower=default_lower(cfg.run.profile, cfg.run.calibrated))
    summary = summarize(eps, evals, genotypes, relevance=cfg.relevance, p_robust=cfg.p_robust,
                        class_agreement=cfg.class_agreement, max_censored_frac=cfg.max_censored_frac)
    locus_module = {}
    for loci, modules in zip(genotypes["loci"], genotypes["modules"]):
        locus_module.update(zip(loci, modules))
    store.write("epistasis", eps)
    store.write("summary", summary)
    store.write("modules", modules_table(eps, genotypes, locus_module, tau=cfg.tau))
    return eps
