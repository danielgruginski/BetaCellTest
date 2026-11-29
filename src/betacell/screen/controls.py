"""Negative controls of every screen (SPEC 6.7, 7.7 "artefact guards"; tests C01, C02, C03).

* **sham** alleles: all multipliers 1. Their rows are the wild-type rows, so every score involving one must be 0
  EXACTLY (C01).
* **decoy** alleles: a real change of ``num.decoy_1..5``, registered parameters that no equation reads. Their rows
  differ from the wild type (they are simulated again), their results must not, and they must never appear in a
  ranked table (C02).
* **mapping permutation**: gene labels permuted across effect lists within module; the rate at which pairs then
  count as hits is the empirical false-discovery baseline printed with table 2 (C03).
* **over-coupling**: the share of common-variant pairs with a robust interaction (banner above 5%).

Control loci are ordinary loci for enumeration, composition and scoring; nothing filters them out of the result
tables - the checks here fail if they show up.
"""
from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .. import rng as _rng
from ..params import ParamRegistry
from .space import ParamEffect, ScreenLocus

__all__ = ["CONTROL_MODULE", "DECOY_PREFIX", "CONTROL_COLUMNS", "sham_loci", "decoy_loci", "control_loci",
           "check_controls", "permutation_baseline", "mapping_permutation", "overcoupling"]

CONTROL_MODULE: str = "controls"
DECOY_PREFIX: str = "num.decoy_"
_DECOY_HET, _DECOY_HOM, _DECOY_GSD = 0.5, 0.25, 1.5     # a real, sampled change of a parameter nothing reads
#: Columns of ``controls`` (SPEC 7.9): one row per check.
CONTROL_COLUMNS: tuple[str, ...] = ("control", "check", "n", "n_violations", "value", "passed", "detail")
_RESULT_COLUMNS = ("M7", "M11", "M_imm", "c7", "c11", "c_imm", "t_dx7", "t_dx11", "lnF", "F_end", "G_fast_end")


def sham_loci(registry: ParamRegistry, n: int = 5) -> list[ScreenLocus]:
    """``n`` sham alleles (SPEC 6.7): each multiplies one real gene handle by exactly 1 (het and hom)."""
    handles = [h for h in registry.gene_handles() if not h.startswith(DECOY_PREFIX) and registry[h].default > 0.0]
    if len(handles) < n:
        raise ValueError(f"registry has only {len(handles)} scalable gene handles for {n} sham alleles")
    out = []
    for i in range(n):
        effect = (ParamEffect(handles[(i * len(handles)) // n], "scale", 1.0, gsd=_DECOY_GSD),)
        out.append(ScreenLocus(gene=f"SHAM{i + 1}", allele=f"SHAM{i + 1}_null", zygosity="het", effects=effect,
                               alt_effects=effect, module=CONTROL_MODULE, kind="sham"))
    return out


def decoy_loci(registry: ParamRegistry, n: int = 5) -> list[ScreenLocus]:
    """``n`` decoy alleles (SPEC 6.7) mapped to ``num.decoy_1..n``."""
    out = []
    for i in range(1, n + 1):
        name = f"{DECOY_PREFIX}{i}"
        if name not in registry:
            raise ValueError(f"decoy parameter {name} is not registered")
        out.append(ScreenLocus(gene=f"DECOY{i}", allele=f"DECOY{i}_var", zygosity="het",
                               effects=(ParamEffect(name, "scale", _DECOY_HET, gsd=_DECOY_GSD),),
                               alt_effects=(ParamEffect(name, "scale", _DECOY_HOM, gsd=_DECOY_GSD),),
                               module=CONTROL_MODULE, kind="decoy"))
    return out


def control_loci(registry: ParamRegistry, n_sham: int = 5, n_decoy: int = 5) -> list[ScreenLocus]:
    """The ``controls`` panel of SPEC 6.7: 5 sham and 5 decoy alleles."""
    return sham_loci(registry, n_sham) + decoy_loci(registry, n_decoy)


# ---------------------------------------------------------------------------------------------------------------------
# checks on a finished run
# ---------------------------------------------------------------------------------------------------------------------
def _row(control: str, check: str, n: int, n_violations: int, value: float, detail: str = "",
         passed: bool | None = None) -> dict:
    return {"control": control, "check": check, "n": int(n), "n_violations": int(n_violations),
            "value": float(value), "passed": bool(n_violations == 0 if passed is None else passed),
            "detail": detail}


def _same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        a, b = a.astype(np.float64), b.astype(np.float64)
        return (a == b) | (np.isnan(a) & np.isnan(b))
    return a == b


def check_controls(evals: pd.DataFrame, epistasis: pd.DataFrame, genotypes: pd.DataFrame,
                   locus_kind: Mapping[str, str], tables: Mapping[str, pd.DataFrame] | None = None
                   ) -> pd.DataFrame:
    """Sham and decoy checks (C01, C02) as rows of the ``controls`` table.

    Per control kind: ``single_equals_wt`` - every result column of a control allele alone is bitwise that of the
    wild type of the same member (the immune ladder aside, which the wild type always has);
    ``eps_zero`` - ``eps_M`` of every set that contains a control locus is exactly 0 (``value`` = largest
    ``|eps_M|``); ``absent_from_tables`` - no set with a control locus is in a candidate table.
    ``locus_kind`` maps locus id to its kind; ``tables`` are the candidate tables (``set_id`` column).
    """
    loci_of = {gid: tuple(l) for gid, l in zip(genotypes["genotype_id"], genotypes["loci"])}
    wt_ids = [gid for gid, loci in loci_of.items() if not loci]
    ev = evals.drop_duplicates(["genotype_id", "member_id"])
    wt = ev[ev["genotype_id"].isin(wt_ids)].drop_duplicates("member_id").set_index("member_id")
    columns = [c for c in _RESULT_COLUMNS if c in ev.columns]
    rows = []
    for kind in ("sham", "decoy"):
        ids = {l for l, k in locus_kind.items() if k == kind}
        singles = [gid for gid, loci in loci_of.items() if len(loci) == 1 and loci[0] in ids]
        single = ev[ev["genotype_id"].isin(singles)]
        single = single[single["member_id"].isin(wt.index)]
        ref = wt.loc[single["member_id"].to_numpy()]
        differs = np.zeros(len(single), dtype=bool)
        for column in columns:
            differs |= ~_same(single[column].to_numpy(), ref[column].to_numpy())
        rows.append(_row(kind, "single_equals_wt", len(single), int(differs.sum()), float(differs.sum()),
                         detail=";".join(sorted(set(single["genotype_id"].to_numpy()[differs]))[:5])))
        sets = {gid for gid, loci in loci_of.items() if len(loci) >= 2 and ids.intersection(loci)}
        eps = epistasis[epistasis["set_id"].isin(sets)] if len(epistasis) else epistasis
        values = eps["eps_M"].to_numpy(dtype=np.float64) if len(eps) else np.zeros(0)
        values = values[~np.isnan(values)]
        nonzero = values != 0.0
        rows.append(_row(kind, "eps_zero", values.size, int(nonzero.sum()),
                         float(np.abs(values).max()) if values.size else 0.0))
        listed, n_rows = [], 0
        for name, table in (tables or {}).items():
            n_rows += len(table)
            listed.extend(f"{name}:{s}" for s in table["set_id"] if ids.intersection(loci_of.get(s, ())))
        rows.append(_row(kind, "absent_from_tables", n_rows, len(listed), float(len(listed)),
                         detail=";".join(listed[:5])))
    return pd.DataFrame(rows, columns=list(CONTROL_COLUMNS))


# ---------------------------------------------------------------------------------------------------------------------
# mapping permutation (SPEC 7.7; C03)
# ---------------------------------------------------------------------------------------------------------------------
def mapping_permutation(pairs: pd.DataFrame, locus_module: Mapping[str, str], *, n_permutations: int = 200,
                        seed: int = 0, targets: Iterable[frozenset[str]] | None = None) -> pd.DataFrame:
    """Permute gene labels across effect lists within module and recount the hits (SPEC 7.7).

    ``pairs``: one row per evaluated pair with ``locus_a``, ``locus_b`` and bool ``hit`` (e.g. robust synergy).
    ``locus_module``: module of every locus that takes part (control loci left out by the caller). A permutation
    ``s`` reassigns the effect lists within each module, so the pair labelled (a, b) then has the phenotype of
    (s(a), s(b)). ``targets`` are the labelled pairs whose hit count is followed (default: the observed hits):
    the share of them that are hits under a random mapping is the false-discovery baseline. A relabelled pair
    that was not evaluated (same gene, or pruned) counts as no hit and is reported in ``n_missing``.

    Returns one row per permutation: ``perm, n_targets, n_hits, rate, n_missing``. Deterministic in ``seed``
    (stream ``"permutation"``).
    """
    loci = sorted(locus_module)
    index = {l: i for i, l in enumerate(loci)}
    n = len(loci)
    hit = np.zeros((n, n), dtype=bool)
    known = np.zeros((n, n), dtype=bool)
    for a, b, h in zip(pairs["locus_a"], pairs["locus_b"], pairs["hit"]):
        if a in index and b in index:
            i, j = index[a], index[b]
            known[i, j] = known[j, i] = True
            hit[i, j] = hit[j, i] = bool(h)
    if targets is None:
        ti, tj = np.nonzero(np.triu(hit, 1))
    else:
        chosen = [tuple(sorted(t)) for t in targets]
        chosen = [(a, b) for a, b in chosen if a in index and b in index]
        ti = np.array([index[a] for a, _ in chosen], dtype=np.int64)
        tj = np.array([index[b] for _, b in chosen], dtype=np.int64)
    groups: dict[str, list[int]] = {}
    for locus in loci:
        groups.setdefault(locus_module[locus], []).append(index[locus])
    gen = _rng.generator(seed, "permutation")
    perms = np.tile(np.arange(n), (n_permutations, 1))
    for module in sorted(groups):
        members = np.asarray(groups[module], dtype=np.int64)
        perms[:, members] = gen.permuted(np.tile(members, (n_permutations, 1)), axis=1)
    pa, pb = perms[:, ti], perms[:, tj]
    n_targets = int(ti.size)
    hits = hit[pa, pb].sum(axis=1) if n_targets else np.zeros(n_permutations, dtype=np.int64)
    missing = (~known[pa, pb]).sum(axis=1) if n_targets else np.zeros(n_permutations, dtype=np.int64)
    return pd.DataFrame({
        "perm": np.arange(n_permutations, dtype=np.int64), "n_targets": np.full(n_permutations, n_targets),
        "n_hits": hits.astype(np.int64), "rate": hits / n_targets if n_targets else np.zeros(n_permutations),
        "n_missing": missing.astype(np.int64)})


def permutation_baseline(perm: pd.DataFrame, *, n_pairs: int, n_observed: int) -> pd.DataFrame:
    """Rows of the ``controls`` table for the mapping permutation (C03): the mean and 95th percentile of the share
    of the followed pairs that are hits under a random within-module mapping, next to the observed hit rate."""
    rate = perm["rate"].to_numpy(dtype=np.float64)
    n = len(perm)
    observed = n_observed / n_pairs if n_pairs else 0.0
    detail = f"observed hits {n_observed} of {n_pairs} pairs; {n} permutations"
    return pd.DataFrame([
        _row("permutation", "baseline_rate_mean", n, 0, float(rate.mean()) if n else 0.0, detail, passed=True),
        _row("permutation", "baseline_rate_q95", n, 0, float(np.quantile(rate, 0.95)) if n else 0.0, detail,
             passed=True),
        _row("permutation", "observed_rate", n_pairs, 0, observed, detail, passed=True),
    ], columns=list(CONTROL_COLUMNS))


def overcoupling(summary: pd.DataFrame, genotypes: pd.DataFrame, locus_class: Mapping[str, str], *,
                 max_frac: float = 0.05, phenotype: str = "M11", allele_class: str = "risk_common"
                 ) -> pd.DataFrame:
    """Over-coupling guard (SPEC 7.7): share of common-variant pairs with a robust ``eps_M``. ``passed`` is False
    (the report prints the banner) above ``max_frac``. With no ensemble behind a pair, a nominal class other
    than ``additive`` counts."""
    loci_of = {gid: tuple(l) for gid, l in zip(genotypes["genotype_id"], genotypes["loci"])}
    s = summary[(summary["phenotype"] == phenotype) & (summary["order"] == 2)] if len(summary) else summary
    common = [all(locus_class.get(l, "") == allele_class for l in loci_of.get(sid, ("",))) for sid in s["set_id"]]
    s = s[np.asarray(common, dtype=bool)] if len(s) else s
    coupled = (s["robust"] | ((s["basis"] == "nominal") & ~s["class_mode"].isin(("additive", "dose_response")))
               ) if len(s) else pd.Series([], dtype=bool)
    n, k = len(s), int(coupled.sum())
    frac = k / n if n else 0.0
    return pd.DataFrame([_row("overcoupling", "common_variant_pairs", n, k, frac, passed=frac <= max_frac,
                              detail=f"robust share {frac:.3f} (banner above {max_frac:g})")],
                        columns=list(CONTROL_COLUMNS))
