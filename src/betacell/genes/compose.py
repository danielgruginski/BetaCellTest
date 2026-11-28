"""Composition genotype -> ParamSet (SPEC 6.4).

For each parameter ``p`` with base value ``theta0_p`` (the ensemble member's value)::

    m_p     = PROD over effects of kind scale on p, where LoF / hypomorph scale effects of genes sharing one
              `complex` are first reduced to their MINIMUM (one factor per complex)
    d_p     = SUM of shift effects on p
    theta_p = clip( set_p  if a set effect exists  else  theta0_p * m_p + d_p ,  lo_p , hi_p )

Heterozygous loci use the ``het`` magnitudes, homozygous loci ``hom``, compound heterozygous loci both ``het``
effects (SPEC 6.3). The genotypes x effects map is the sparse record table of the catalog
(:class:`betacell.genes.catalog.EffectTable`); factors of one (row, parameter) are combined in sorted order, so the
result is bitwise independent of the order in which loci are written and of the other rows of the batch. With
median effects a product such as ``1 * 0.70`` is exact (no log / exp round trip).

Nothing is silent: clipping to the hard bounds sets ``clipped``, leaving the calibrated domain sets
``extrapolated``, a magnitude that the SPEC does not state sets ``unstated``, and every applied effect,
complex-minimum event and same-parameter group is listed in the :class:`ComposeReport`. Composition never touches
the ``Reference`` of a member (SPEC 4.6): reference constants are not recomputed for mutants.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Sequence

import numpy as np

from ..params import ParamSet
from .catalog import Catalog, EffectTable
from .genotype import REF_ALLELE, Genotype, parse_genotype
from .sampling import EffectDraws, sampled_values
from .schema import KINDS, ZYGOSITIES, CatalogError

__all__ = ["CompositionError", "AppliedEffect", "ComplexEvent", "ClipEvent", "SharedParam", "ComposeReport",
           "compose"]

_SCALE, _SHIFT, _SET = 0, 1, 2


class CompositionError(CatalogError):
    """A genotype cannot be composed (two different ``set`` effects on one parameter, loader rule 6)."""


class AppliedEffect(NamedTuple):
    """One effect applied to one row: the value is the multiplier, shift or set value actually used."""

    row: int
    allele: str
    zygosity: str
    param: str
    kind: str
    value: float
    stated: bool


class ComplexEvent(NamedTuple):
    """Loss-of-function scale effects of ``n_genes`` >= 2 genes of one obligate complex reduced to their minimum."""

    row: int
    param: str
    complex: str
    n_genes: int
    value: float


class ClipEvent(NamedTuple):
    """A composed value outside the hard bounds: ``raw`` was clipped to ``value``."""

    row: int
    param: str
    raw: float
    value: float


class SharedParam(NamedTuple):
    """``n_units`` >= 2 genes (or complexes) act on one parameter of the row: a dose-response pair of SPEC 6.4 /
    7.6, to be scored against the single-parameter curve and not as genetic epistasis."""

    row: int
    param: str
    n_units: int


@dataclass(frozen=True, eq=False)
class ComposeReport:
    """What composition did, per output row (SPEC 6.4). All flag arrays have shape ``(N,)``.

    ``clipped``        a composed value left the hard bounds and was clipped;
    ``extrapolated``   a composed value (before clipping) lies outside the calibrated domain of its parameter;
    ``unstated``       an applied magnitude is not stated in SPEC 6.6 (carried over from the other zygosity);
    ``developmental``  a non-neutral start-value effect (``init.B0``) was applied (SPEC 5.1);
    ``n_effects``      number of applied effects;
    ``n_complex_min``  number of complex-minimum events;
    ``n_shared``       number of parameters hit by two or more genes outside a common complex.
    """

    genotype_ids: tuple[str, ...]
    clipped: np.ndarray
    extrapolated: np.ndarray
    unstated: np.ndarray
    developmental: np.ndarray
    n_effects: np.ndarray
    n_complex_min: np.ndarray
    n_shared: np.ndarray
    _table: EffectTable
    _effects: tuple[np.ndarray, np.ndarray, np.ndarray]                 # row, record, value
    _complex: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]   # row, param, complex, n, value
    _clips: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]       # row, param, raw, value
    _shared: tuple[np.ndarray, np.ndarray, np.ndarray]                  # row, param, n

    @property
    def n(self) -> int:
        return len(self.genotype_ids)

    @property
    def flags(self) -> dict[str, np.ndarray]:
        """The two artefact guards of SPEC 7.7 in the layout of ``EvalResult.flags``."""
        return {"clipped": self.clipped, "extrapolated": self.extrapolated}

    def applied(self, row: int | None = None) -> list[AppliedEffect]:
        """Applied effects of one row (or of all rows), in record order."""
        t = self._table
        rows, recs, values = self._effects
        pick = np.arange(rows.shape[0]) if row is None else np.flatnonzero(rows == row)
        return [AppliedEffect(int(rows[i]), t.allele_ids[t.allele[recs[i]]], ZYGOSITIES[t.zygosity[recs[i]]],
                              t.params[t.param[recs[i]]], KINDS[t.kind[recs[i]]], float(values[i]),
                              bool(t.stated[recs[i]])) for i in pick]

    @property
    def complex_events(self) -> list[ComplexEvent]:
        t = self._table
        rows, params, complexes, sizes, values = self._complex
        return [ComplexEvent(int(r), t.params[p], t.complexes[c], int(k), float(v))
                for r, p, c, k, v in zip(rows, params, complexes, sizes, values)]

    @property
    def clip_events(self) -> list[ClipEvent]:
        rows, params, raw, values = self._clips
        return [ClipEvent(int(r), self._table.params[p], float(x), float(v))
                for r, p, x, v in zip(rows, params, raw, values)]

    @property
    def shared_params(self) -> list[SharedParam]:
        rows, params, sizes = self._shared
        return [SharedParam(int(r), self._table.params[p], int(k)) for r, p, k in zip(rows, params, sizes)]

    def to_frame(self):
        """pandas DataFrame, one row per composed row: genotype id, counts and flags."""
        import pandas as pd

        return pd.DataFrame({
            "genotype_id": list(self.genotype_ids), "n_effects": self.n_effects,
            "n_complex_min": self.n_complex_min, "n_shared": self.n_shared, "clipped": self.clipped,
            "extrapolated": self.extrapolated, "unstated": self.unstated, "developmental": self.developmental,
        })

    def effects_frame(self):
        """pandas DataFrame of every applied effect (row, genotype_id, allele, zygosity, param, kind, value)."""
        import pandas as pd

        frame = pd.DataFrame(self.applied(), columns=list(AppliedEffect._fields))
        frame.insert(1, "genotype_id", [self.genotype_ids[r] for r in frame["row"]])
        return frame


# ---------------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------------
def _reduce(keys: tuple[np.ndarray, ...], values: np.ndarray, ufunc: np.ufunc
            ) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    """Group ``values`` by ``keys`` (first key most significant) and reduce each group with ``ufunc``.

    Inside a group the values are reduced in ascending order, so the result does not depend on the input order.
    Returns the unique keys, the reduced values and the group sizes.
    """
    if values.shape[0] == 0:
        return tuple(k[:0] for k in keys), values[:0], np.zeros(0, dtype=np.int64)
    order = np.lexsort((values,) + tuple(reversed(keys)))
    keys = tuple(k[order] for k in keys)
    values = values[order]
    new = np.zeros(values.shape[0], dtype=bool)
    new[0] = True
    for k in keys:
        new[1:] |= k[1:] != k[:-1]
    starts = np.flatnonzero(new)
    sizes = np.diff(np.append(starts, values.shape[0]))
    return tuple(k[starts] for k in keys), ufunc.reduceat(values, starts), sizes


def _applications(genotype: Genotype, catalog: Catalog, table: EffectTable) -> tuple[list[int], list[int]]:
    """(allele index, zygosity code) of every allele dose of a genotype (SPEC 6.3)."""
    catalog.check_genotype(genotype)
    alleles: list[int] = []
    zygosities: list[int] = []
    index = table.allele_index
    for _, a, b in genotype.loci:
        if b == REF_ALLELE:                             # heterozygous
            alleles.append(index[a])
            zygosities.append(0)
        elif a == b:                                    # homozygous
            alleles.append(index[a])
            zygosities.append(1)
        else:                                           # compound heterozygous: both het effects
            alleles += [index[a], index[b]]
            zygosities += [0, 0]
    return alleles, zygosities


def _member_rows(draws: EffectDraws, member_index: np.ndarray | None, n: int) -> np.ndarray:
    if member_index is None:
        if draws.n_members != 1:
            raise ValueError("member_index is required when the draws hold more than one ensemble member")
        return np.zeros(n, dtype=np.int64)
    members = np.asarray(member_index)
    if members.shape != (n,) or not np.issubdtype(members.dtype, np.integer):
        raise ValueError(f"member_index must be an integer array of shape ({n},)")
    if members.size and (members.min() < 0 or members.max() >= draws.n_members):
        raise ValueError(f"member_index must lie in [0, {draws.n_members})")
    return members.astype(np.int64)


# ---------------------------------------------------------------------------------------------------------------------
# compose
# ---------------------------------------------------------------------------------------------------------------------
def compose(base: ParamSet, genotypes: Sequence[Genotype | str], catalog: Catalog, *,
            draws: EffectDraws | None = None, member_index: np.ndarray | None = None
            ) -> tuple[ParamSet, ComposeReport]:
    """Apply ``genotypes`` to ``base`` (SPEC 6.4, 8.4). Returns the composed set and a :class:`ComposeReport`.

    ``base`` has one row per genotype (member backgrounds already tiled) or a single row that is used for all.
    ``draws = None`` applies the median effects; with ``draws``, row ``i`` uses the scores of ensemble member
    ``member_index[i]`` (common random numbers, SPEC 6.5). The reference genotype returns its base row unchanged.
    Raises :class:`CatalogError` for an unknown gene or allele and :class:`CompositionError` when two different
    ``set`` effects meet on one parameter.
    """
    genos = [parse_genotype(g) if isinstance(g, str) else g for g in genotypes]
    n = len(genos)
    if n == 0:
        raise ValueError("compose needs at least one genotype")
    if base.profile != catalog.profile:
        raise ValueError(f"base is a {base.profile} parameter set, the catalog was loaded for {catalog.profile}")
    if base.n not in (1, n):
        raise ValueError(f"base has {base.n} rows; expected 1 or one per genotype ({n})")
    table = catalog.table
    reg = base.registry

    # ---- 1. genotype -> allele doses (the only Python loop; each distinct genotype is resolved once)
    resolved: dict[Genotype, tuple[list[int], list[int]]] = {}
    app_row: list[int] = []
    app_allele: list[int] = []
    app_zyg: list[int] = []
    for i, genotype in enumerate(genos):
        doses = resolved.get(genotype)
        if doses is None:
            doses = resolved[genotype] = _applications(genotype, catalog, table)
        app_row += [i] * len(doses[0])
        app_allele += doses[0]
        app_zyg += doses[1]
    a_row = np.asarray(app_row, dtype=np.int64)
    a_allele = np.asarray(app_allele, dtype=np.int64)
    a_zyg = np.asarray(app_zyg, dtype=np.int64)

    # ---- 2. allele doses -> effect records (sparse entries row x parameter)
    counts = table.count[a_allele, a_zyg]
    total = int(counts.sum())
    ent_app = np.repeat(np.arange(a_row.shape[0]), counts)
    first = np.cumsum(counts) - counts
    rec = table.start[a_allele, a_zyg][ent_app] + (np.arange(total) - first[ent_app])
    row = a_row[ent_app]
    param = table.param[rec]
    kind = table.kind[rec]
    median = table.median[rec]
    if draws is None:
        value = median.copy()
    else:
        if draws.profile != catalog.profile:
            raise ValueError(f"the draws are for profile {draws.profile!r}, the catalog for {catalog.profile!r}")
        members = _member_rows(draws, member_index, n)[row]
        try:
            cols = draws.columns(table.allele_ids)[table.allele[rec]]
        except KeyError as err:
            raise ValueError(f"the draws were sampled for a different catalog: {err.args[0]}") from None
        value = sampled_values(kind, median, table.ln_gsd[rec], table.flip[rec], draws.z[members, cols],
                               draws.u[members, cols])
    gene = table.allele_gene[table.allele[rec]]
    cplx = table.complex[rec]

    # ---- 3. scale: product within a gene, minimum within a complex, product over the units of a parameter
    s = kind == _SCALE
    (g_row, g_param, g_cplx, _), g_val, _ = _reduce((row[s], param[s], cplx[s], gene[s]), value[s], np.multiply)
    in_cplx = g_cplx >= 0
    (c_row, c_param, c_id), c_val, c_size = _reduce((g_row[in_cplx], g_param[in_cplx], g_cplx[in_cplx]),
                                                    g_val[in_cplx], np.minimum)
    (m_row, m_param), m_val, _ = _reduce(
        (np.concatenate([g_row[~in_cplx], c_row]), np.concatenate([g_param[~in_cplx], c_param])),
        np.concatenate([g_val[~in_cplx], c_val]), np.multiply)
    multi = c_size >= 2
    # ---- 4. shift: sum; set: all values on one (row, parameter) must agree
    t = kind == _SHIFT
    (d_row, d_param), d_val, _ = _reduce((row[t], param[t]), value[t], np.add)
    e = kind == _SET
    (s_row, s_param), s_lo, _ = _reduce((row[e], param[e]), value[e], np.minimum)
    _, s_hi, _ = _reduce((row[e], param[e]), value[e], np.maximum)
    conflict = np.flatnonzero(s_lo != s_hi)
    if conflict.size:
        k = conflict[0]
        raise CompositionError(
            f"genotype {genos[int(s_row[k])].id}: two different set effects on {table.params[int(s_param[k])]} "
            f"({s_lo[k]:g} and {s_hi[k]:g}) (loader rule 6)")

    # ---- 5. same-parameter groups: >= 2 genes with a non-neutral effect on one parameter, where the genes of one
    #         complex (their loss effects were reduced to one factor) count once
    live = ~np.where(kind == _SCALE, median == 1.0, (kind == _SHIFT) & (median == 0.0))
    (u_row, u_param, _), _, _ = _reduce((row[live], param[live], gene[live]), np.zeros(int(live.sum())), np.add)
    (h_row, h_param), _, h_size = _reduce((u_row, u_param), np.zeros(u_row.shape[0]), np.add)
    lc = live & (cplx >= 0)
    (k_row, k_param, k_cplx, _), _, _ = _reduce((row[lc], param[lc], cplx[lc], gene[lc]), np.zeros(int(lc.sum())),
                                                np.add)
    (k_row, k_param, _), _, k_size = _reduce((k_row, k_param, k_cplx), np.zeros(k_row.shape[0]), np.add)
    if k_row.shape[0]:
        key = h_row * len(table.params) + h_param
        np.subtract.at(h_size, np.searchsorted(key, k_row * len(table.params) + k_param), k_size - 1)
    shared = h_size >= 2

    # ---- 6. dense columns of the touched parameters: theta = set or theta0 * m + d, clipped to the hard bounds
    clipped = np.zeros(n, dtype=bool)
    extrapolated = np.zeros(n, dtype=bool)
    new_cols: dict[str, np.ndarray] = {}
    clip_rows: list[np.ndarray] = []
    clip_params: list[np.ndarray] = []
    clip_raw: list[np.ndarray] = []
    clip_val: list[np.ndarray] = []
    for j in np.unique(param):
        name = table.params[int(j)]
        k = reg.index(name)
        theta0 = np.array(np.broadcast_to(base[name][:, 0], (n,)))
        mult = np.ones(n)
        delta = np.zeros(n)
        set_value = np.zeros(n)
        has_set = np.zeros(n, dtype=bool)
        touched = np.zeros(n, dtype=bool)
        pick = m_param == j
        mult[m_row[pick]] = m_val[pick]
        touched[m_row[pick]] = True
        pick = d_param == j
        delta[d_row[pick]] = d_val[pick]
        touched[d_row[pick]] = True
        pick = s_param == j
        set_value[s_row[pick]] = s_lo[pick]
        has_set[s_row[pick]] = True
        touched |= has_set
        raw = np.where(touched, np.where(has_set, set_value, theta0 * mult + delta), theta0)
        theta = np.where(touched, np.clip(raw, reg.lo[k], reg.hi[k]), theta0)
        out = touched & (theta != raw)
        clipped |= out
        extrapolated |= touched & ((raw < reg.domain_lo[k]) | (raw > reg.domain_hi[k]))
        if out.any():
            where = np.flatnonzero(out)
            clip_rows.append(where)
            clip_params.append(np.full(where.shape[0], j, dtype=np.int64))
            clip_raw.append(raw[where])
            clip_val.append(theta[where])
        new_cols[name] = theta

    if new_cols:
        composed = base.replace(new_cols)
    else:
        composed = base if base.n == n else base.tile(n)

    # ---- 7. report
    def count(rows: np.ndarray) -> np.ndarray:
        return np.bincount(rows, minlength=n).astype(np.int64)

    def cat(parts: list[np.ndarray], dtype) -> np.ndarray:
        return np.concatenate(parts) if parts else np.zeros(0, dtype=dtype)

    unstated = np.zeros(n, dtype=bool)
    unstated[row[~table.stated[rec]]] = True
    developmental = np.zeros(n, dtype=bool)
    if "init.B0" in table.params:
        start_value = (param == table.params.index("init.B0")) & live
        developmental[row[start_value]] = True
    report = ComposeReport(
        genotype_ids=tuple(g.id for g in genos), clipped=clipped, extrapolated=extrapolated, unstated=unstated,
        developmental=developmental, n_effects=count(row), n_complex_min=count(c_row[multi]),
        n_shared=count(h_row[shared]), _table=table, _effects=(row, rec, value),
        _complex=(c_row[multi], c_param[multi], c_id[multi], c_size[multi], c_val[multi]),
        _clips=(cat(clip_rows, np.int64), cat(clip_params, np.int64), cat(clip_raw, np.float64),
                cat(clip_val, np.float64)),
        _shared=(h_row[shared], h_param[shared], h_size[shared]),
    )
    return composed, report
