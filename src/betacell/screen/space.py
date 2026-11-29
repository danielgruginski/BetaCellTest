"""Search space of the combinatorial screen (SPEC 7.1, 7.3, 7.4): loci, set enumeration, pruning, beam expansion.

A *locus* is one allele at one zygosity state; alleles of one gene are mutually exclusive, so a genotype set never
holds two loci of the same gene. Environments, single gene-handle parameters (the parameter-space map of SPEC 7.4),
sham and decoy controls are pseudo-loci scored with the same formulas (SPEC 7.1).

The screen core does not import the gene layer: it works on :class:`ScreenLocus`, a small frozen record that a
catalog locus is adapted to with :func:`as_locus`. A locus may carry explicit median effects on registered
parameters; :func:`compose_effects` turns sets of such loci into parameter rows with the composition rule of
SPEC 6.4 (product of scales, sum of shifts, ``set`` replaces, clip to the hard bounds). The obligate-complex minimum
of SPEC 6.4 needs catalog knowledge and is the business of ``genes/compose.py``; a backend built on the catalog
injects that composer instead (``screen/runner.py``).

No monotonicity pruning anywhere (SPEC 7.3 item 5, decision 16): nothing here assumes that a superset of a failing
set fails or that a superset of a tolerated set is no better.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

from .. import rng as _rng
from ..params import ParamRegistry, ParamSet

__all__ = [
    "EFFECT_KINDS", "LOCUS_KINDS", "ZYGOSITIES", "CONTROL_KINDS", "LABEL_KINDS", "IMMUNE_MODULES", "WILD_TYPE_ID",
    "NOMINAL_MEMBER",
    "ParamEffect", "ScreenLocus", "LocusDraws", "Composed",
    "as_locus", "locus_gene", "canonical_set", "genotype_id", "shared_params",
    "enumerate_sets", "count_sets", "zygosity_states", "parameter_loci", "dose_response_loci",
    "sample_locus_draws", "sample_effect", "compose_effects",
    "select_pairs", "select_triples", "beam_children", "beam_select", "minimal_failing_sets",
]

EFFECT_KINDS: tuple[str, ...] = ("scale", "shift", "set")
#: gene = catalog allele; param = one gene handle at a level (7.4); environment = pseudo-locus (7.1); sham / decoy =
#: negative controls (7.7); dose = a point of a single-parameter dose-response curve (6.4).
LOCUS_KINDS: tuple[str, ...] = ("gene", "param", "environment", "sham", "decoy", "dose")
CONTROL_KINDS: tuple[str, ...] = ("sham", "decoy")
#: Quarantine and caveat labels of SPEC 9.6 a locus may carry (the caveat kinds of the gene catalog). They travel
#: with every genotype into the ``genotypes`` and ``summary`` tables (SPEC 7.9).
LABEL_KINDS: tuple[str, ...] = ("quarantined", "direction_only", "calibrated_severity")
ZYGOSITIES: tuple[str, ...] = ("het", "hom")
#: Modules whose loci make a genotype run the ``IMM`` ladder (SPEC 7.2 step 3).
IMMUNE_MODULES: tuple[str, ...] = ("immune_interface", "apoptosis")
WILD_TYPE_ID: str = "WT"            #: genotype id of the reference genotype (as ``genes.genotype.REFERENCE_ID``)
NOMINAL_MEMBER: int = -1            #: member id of the nominal individual: median background, median effects
_NEAR_NEUTRAL: float = 0.1          # |ln median| below which the draw is on the deviation (SPEC 6.5)


# ---------------------------------------------------------------------------------------------------------------------
# loci
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ParamEffect:
    """One effect of a locus on a registered parameter (SPEC 6.2): ``value`` is the median multiplier
    (``scale``), increment (``shift``) or replacement (``set``); ``gsd`` its geometric SD (SPEC 6.5)."""

    param: str
    kind: str = "scale"
    value: float = 1.0
    gsd: float = 1.0

    def __post_init__(self) -> None:
        if self.kind not in EFFECT_KINDS:
            raise ValueError(f"effect on {self.param}: kind {self.kind!r} is not one of {EFFECT_KINDS}")
        if self.kind == "scale" and not self.value > 0.0:
            raise ValueError(f"effect on {self.param}: a scale median must be > 0, got {self.value}")
        if not self.gsd >= 1.0:
            raise ValueError(f"effect on {self.param}: gsd must be >= 1, got {self.gsd}")

    @property
    def is_neutral(self) -> bool:
        """True for an effect that changes nothing: a ``scale`` of exactly 1 or a ``shift`` of exactly 0. A
        ``set`` effect is never neutral (it replaces whatever the background holds)."""
        return (self.kind == "scale" and self.value == 1.0) or (self.kind == "shift" and self.value == 0.0)


@dataclass(frozen=True)
class ScreenLocus:
    """One allele at one zygosity state (SPEC 7.1), or a pseudo-locus.

    ``gene`` is the exclusivity group: two loci with the same ``gene`` never share a set. ``effects`` are the
    median effects of this state; ``alt_effects`` those of the other zygosity state (for :func:`zygosity_states`).
    ``labels`` are the locus's quarantine and caveat labels (:data:`LABEL_KINDS`, SPEC 9.6). ``source`` keeps the
    object the locus was adapted from (e.g. a catalog ``Locus``) for backends that compose through the gene layer;
    it takes no part in equality.
    """

    gene: str
    allele: str
    zygosity: str = ""
    effects: tuple[ParamEffect, ...] = ()
    module: str = ""
    kind: str = "gene"
    allele_class: str = ""
    evidence: str = ""
    mapping_confidence: str = ""
    flip_prob: float = 0.0
    alt_effects: tuple[ParamEffect, ...] | None = None
    labels: tuple[str, ...] = ()
    source: Any = field(default=None, compare=False, hash=False, repr=False)

    def __post_init__(self) -> None:
        if not self.gene or not self.allele:
            raise ValueError("a locus needs a gene and an allele id")
        if self.zygosity not in ("",) + ZYGOSITIES:
            raise ValueError(f"{self.allele}: zygosity {self.zygosity!r} is not one of {ZYGOSITIES} or ''")
        if self.kind not in LOCUS_KINDS:
            raise ValueError(f"{self.allele}: kind {self.kind!r} is not one of {LOCUS_KINDS}")
        if not 0.0 <= self.flip_prob <= 1.0:
            raise ValueError(f"{self.allele}: flip_prob must be in [0, 1]")
        object.__setattr__(self, "effects", tuple(self.effects))
        if self.alt_effects is not None:
            object.__setattr__(self, "alt_effects", tuple(self.alt_effects))
        unknown = set(self.labels) - set(LABEL_KINDS)
        if unknown:
            raise ValueError(f"{self.allele}: labels {sorted(unknown)} are not among {LABEL_KINDS}")
        object.__setattr__(self, "labels", tuple(k for k in LABEL_KINDS if k in self.labels))

    @property
    def id(self) -> str:
        """Unique locus id: ``allele@zygosity`` (``allele`` alone for pseudo-loci without zygosity)."""
        return f"{self.allele}@{self.zygosity}" if self.zygosity else self.allele

    @property
    def params(self) -> tuple[str, ...]:
        """Sorted names of the parameters this locus acts on."""
        return tuple(sorted({e.param for e in self.effects}))

    @property
    def active_params(self) -> tuple[str, ...]:
        """Sorted names of the parameters this locus actually changes at its zygosity state: :attr:`params`
        without the neutral effects (a ``scale`` of exactly 1, a ``shift`` of exactly 0). The catalog states such
        effects where only the other zygosity acts ("x1 ; x0.8" in SPEC 6.6), and sham alleles consist of them. A
        neutral median stays neutral under effect-size sampling (SPEC 6.5)."""
        return tuple(sorted({e.param for e in self.effects if not e.is_neutral}))

    @property
    def is_control(self) -> bool:
        return self.kind in CONTROL_KINDS

    def other_state(self) -> "ScreenLocus | None":
        """The same allele at the other zygosity state, or None if its effects are not known."""
        if self.zygosity not in ZYGOSITIES or self.alt_effects is None:
            return None
        other = ZYGOSITIES[1 - ZYGOSITIES.index(self.zygosity)]
        return replace(self, zygosity=other, effects=self.alt_effects, alt_effects=self.effects)


def _attr(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        value = getattr(obj, name, None)
        if value is not None:
            return value
    return default


def _text(value: Any, *names: str) -> str:
    """A string attribute that may be given as a nested object (``locus.gene.gene``) or an enum."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    inner = _attr(value, *names, "value", "name")
    return inner if isinstance(inner, str) else str(value)


def as_locus(obj: Any) -> ScreenLocus:
    """Adapt a catalog locus (``genes.catalog.Locus``) or any duck-typed object to a :class:`ScreenLocus`.

    Read attributes (first one present wins): gene ``gene``; allele ``allele_id`` / ``allele`` / ``id``; zygosity
    ``zygosity`` / ``screen_zygosity``; ``module``; ``kind``; allele class ``allele_class`` / ``class_``; evidence
    ``evidence_grade`` / ``evidence``; ``mapping_confidence``; ``sign_flip_prob`` / ``flip_prob``; ``labels``
    (quarantine and caveat kinds, SPEC 9.6); ``effects`` (an iterable of objects with ``param``, ``kind``,
    ``value`` and optionally ``gsd``; other shapes are ignored, the gene layer then composes). The adapted object
    is kept in ``ScreenLocus.source``.
    """
    if isinstance(obj, ScreenLocus):
        return obj
    gene = _text(_attr(obj, "gene"), "gene", "symbol", "id")
    allele = _text(_attr(obj, "allele_id", "allele", "id"), "id", "allele_id")
    if not gene or not allele:
        raise TypeError(f"cannot adapt {type(obj).__name__} to a ScreenLocus: it needs 'gene' and 'allele_id'")
    effects = []
    for eff in _attr(obj, "effects", default=()) or ():
        param, kind, value = _attr(eff, "param"), _attr(eff, "kind"), _attr(eff, "value")
        if isinstance(param, str) and isinstance(kind, str) and isinstance(value, (int, float)):
            effects.append(ParamEffect(param, kind, float(value), float(_attr(eff, "gsd", default=1.0))))
    kind = _text(_attr(obj, "kind"))
    return ScreenLocus(
        gene=gene, allele=allele, zygosity=_text(_attr(obj, "zygosity", "screen_zygosity")),
        effects=tuple(effects), module=_text(_attr(obj, "module")), kind=kind if kind in LOCUS_KINDS else "gene",
        allele_class=_text(_attr(obj, "allele_class", "class_")),
        evidence=_text(_attr(obj, "evidence_grade", "evidence")),
        mapping_confidence=_text(_attr(obj, "mapping_confidence")),
        flip_prob=float(_attr(obj, "sign_flip_prob", "flip_prob", default=0.0)),
        labels=tuple(_attr(obj, "labels", default=()) or ()), source=obj)


def locus_gene(locus: Any) -> str:
    """Exclusivity group of a locus (works on :class:`ScreenLocus` and on catalog loci)."""
    return _text(_attr(locus, "gene"), "gene", "symbol", "id")


def canonical_set(loci: Iterable[ScreenLocus]) -> tuple[ScreenLocus, ...]:
    """The set sorted by (gene, allele, zygosity); raises if two loci share a gene (SPEC 7.1)."""
    out = tuple(sorted(loci, key=lambda l: (l.gene, l.allele, l.zygosity)))
    genes = [l.gene for l in out]
    if len(set(genes)) != len(genes):
        raise ValueError(f"alleles of one gene are mutually exclusive: {[l.id for l in out]}")
    return out


def genotype_id(loci: Iterable[ScreenLocus]) -> str:
    """Canonical genotype string of SPEC 3.2: ``"GCK:GCK_lof/+ | WFS1:WFS1_lof/WFS1_lof"``, genes sorted.

    Pseudo-loci without zygosity read ``gene:allele``; the empty set is ``"WT"``.
    """
    parts = []
    for locus in canonical_set(loci):
        if locus.zygosity == "het":
            parts.append(f"{locus.gene}:{locus.allele}/+")
        elif locus.zygosity == "hom":
            parts.append(f"{locus.gene}:{locus.allele}/{locus.allele}")
        else:
            parts.append(f"{locus.gene}:{locus.allele}")
    return " | ".join(parts) if parts else WILD_TYPE_ID


def shared_params(loci: Sequence[ScreenLocus]) -> tuple[str, ...]:
    """Parameters changed by at least two loci of the set: such a set is a dose-response combination on those
    parameters, not genetic epistasis (SPEC 6.4, 7.6).

    Only non-neutral effects count (:attr:`ScreenLocus.active_params`), as in ``genes.compose``
    (``ComposeReport.n_shared``): a locus whose effect on the parameter is a multiplier of exactly 1 at its
    zygosity (a heterozygote whose homozygote alone acts, a sham allele) does not share the parameter."""
    seen: dict[str, int] = {}
    for locus in loci:
        for name in locus.active_params:
            seen[name] = seen.get(name, 0) + 1
    return tuple(sorted(name for name, count in seen.items() if count > 1))


# ---------------------------------------------------------------------------------------------------------------------
# enumeration
# ---------------------------------------------------------------------------------------------------------------------
def enumerate_sets(loci: Sequence[Any], order: int) -> Iterator[tuple[Any, ...]]:
    """All sets of ``order`` loci with pairwise different genes (SPEC 7.1, 8.4), in ``itertools.combinations``
    order of the input sequence. Order 0 yields the empty tuple (the reference genotype)."""
    if order < 0:
        raise ValueError("order must be >= 0")
    genes = [locus_gene(l) for l in loci]
    for combo in itertools.combinations(range(len(loci)), order):
        if order > 1 and len({genes[i] for i in combo}) < order:
            continue
        yield tuple(loci[i] for i in combo)


def count_sets(loci: Sequence[Any], order: int) -> int:
    """Number of sets :func:`enumerate_sets` yields, without enumerating: the elementary symmetric polynomial
    of degree ``order`` in the numbers of alleles per gene (``core``: 79 singles, 3078 pairs, SPEC 7.1)."""
    if order < 0:
        raise ValueError("order must be >= 0")
    sizes: dict[str, int] = {}
    for locus in loci:
        gene = locus_gene(locus)
        sizes[gene] = sizes.get(gene, 0) + 1
    poly = [1] + [0] * order
    for m in sizes.values():
        for k in range(order, 0, -1):
            poly[k] += m * poly[k - 1]
    return poly[order]


def zygosity_states(loci: Iterable[ScreenLocus]) -> list[ScreenLocus]:
    """Every locus followed by its other zygosity state where that is known (``alt_effects``). The two states of
    an allele share the gene, so no enumerated set holds both."""
    out: list[ScreenLocus] = []
    for locus in loci:
        out.append(locus)
        other = locus.other_state()
        if other is not None:
            out.append(other)
    return out


def parameter_loci(registry: ParamRegistry, levels: Sequence[float] = (0.7, 1.4), *,
                   set_values: Mapping[str, Sequence[float]] | None = None,
                   skip_prefixes: Sequence[str] = ("num.decoy_",)) -> list[ScreenLocus]:
    """Pseudo-loci of the parameter-space map (SPEC 7.4): every gene handle at each multiplier of ``levels``.

    Handles whose default is 0 cannot be scaled; they enter at the values of ``set_values[name]`` (their catalog
    values, as ``set`` effects) and are left out if none are given. The levels of one handle are mutually
    exclusive (``gene`` = the handle name); ``module`` is the handle's namespace.
    """
    out: list[ScreenLocus] = []
    for name in registry.gene_handles():
        if any(name.startswith(prefix) for prefix in skip_prefixes):
            continue
        spec = registry[name]
        if name in (set_values or {}):
            effects = [(f"{name}={v:g}", ParamEffect(name, "set", float(v))) for v in set_values[name]]
        elif spec.default > 0.0:
            effects = [(f"{name}*{m:g}", ParamEffect(name, "scale", float(m))) for m in levels]
        else:
            continue
        out.extend(ScreenLocus(gene=name, allele=allele, effects=(eff,), module=spec.namespace, kind="param")
                   for allele, eff in effects)
    return out


def dose_response_loci(param: str, lo: float, hi: float, points: int = 9) -> list[ScreenLocus]:
    """Points of the single-parameter curve ``M(theta_p)`` (SPEC 6.4): ``points`` multipliers of ``param``,
    log-spaced over [lo, hi] (both > 0)."""
    if not 0.0 < lo <= hi or points < 2:
        raise ValueError("dose-response curve needs 0 < lo <= hi and at least 2 points")
    grid = np.exp(np.linspace(math.log(lo), math.log(hi), points))
    return [ScreenLocus(gene=f"dose:{param}", allele=f"dose:{param}*{m:.9g}",
                        effects=(ParamEffect(param, "scale", float(m)),), module="dose", kind="dose") for m in grid]


# ---------------------------------------------------------------------------------------------------------------------
# effect-size draws and composition of loci with explicit effects
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LocusDraws:
    """Effect-size scores per (allele, ensemble member) (SPEC 6.5): ``z[allele]`` standard-normal ``(M,)``,
    ``flipped[allele]`` bool ``(M,)``. One score per allele and member, shared by all effects of the allele, by
    its het and hom forms and by every genotype of that member (common random numbers)."""

    z: Mapping[str, np.ndarray]
    flipped: Mapping[str, np.ndarray]
    n_members: int

    def frame(self):
        """``draws`` table of SPEC 7.9: ``member_id, allele_id, z, flipped``."""
        import pandas as pd

        alleles = sorted(self.z)
        return pd.DataFrame({
            "member_id": np.tile(np.arange(self.n_members, dtype=np.int64), len(alleles)),
            "allele_id": np.repeat(np.array(alleles, dtype=object), self.n_members),
            "z": np.concatenate([self.z[a] for a in alleles]) if alleles else np.zeros(0),
            "flipped": np.concatenate([self.flipped[a] for a in alleles]) if alleles else np.zeros(0, dtype=bool),
        })


def sample_locus_draws(loci: Iterable[ScreenLocus], n_members: int, seed: int) -> LocusDraws:
    """Draw the scores of every allele from the run's ``"effects"`` stream (SPEC 7.5).

    The sub-stream is named by the allele, so an allele's draws depend neither on the other loci of the panel
    nor on the number of members (the first ``m`` members of a larger ensemble have the same scores).
    """
    z: dict[str, np.ndarray] = {}
    flipped: dict[str, np.ndarray] = {}
    for locus in loci:
        if locus.allele in z:
            continue
        gen = _rng.generator(seed, f"effects:{locus.allele}")
        z[locus.allele] = gen.standard_normal(n_members)
        flipped[locus.allele] = gen.random(n_members) < locus.flip_prob
    return LocusDraws(z=z, flipped=flipped, n_members=int(n_members))


def sample_effect(effect: ParamEffect, z: np.ndarray, flipped: np.ndarray) -> np.ndarray:
    """Sampled magnitude of one effect for scores ``z`` (SPEC 6.5).

    scale: ``ln m ~ Normal(ln median, (ln gsd)^2)``; for near-neutral medians (``|ln median| < 0.1``) the draw is
    on the deviation, ``m = 1 + (median - 1) exp(ln(gsd) z)``; a loss stays <= 1 and a gain >= 1; a sign flip
    gives ``1/m``. shift: ``d = median exp(ln(gsd) z)``, flipped ``-d``. ``set`` effects are not sampled.
    """
    z = np.asarray(z, dtype=np.float64)
    if effect.kind == "set":
        return np.full(z.shape, effect.value)
    spread = np.exp(math.log(effect.gsd) * z)
    if effect.kind == "shift":
        return np.where(flipped, -1.0, 1.0) * effect.value * spread
    log_median = math.log(effect.value)
    if abs(log_median) < _NEAR_NEUTRAL:
        m = 1.0 + (effect.value - 1.0) * spread
    else:
        m = effect.value * spread
    m = np.minimum(m, 1.0) if effect.value < 1.0 else np.maximum(m, 1.0)
    return np.where(flipped, 1.0 / np.where(flipped, m, 1.0), m)


@dataclass(frozen=True)
class Composed:
    """Parameter rows of a batch of genotype sets with the composition flags of SPEC 6.4, each ``(N,)``."""

    params: ParamSet
    clipped: np.ndarray
    extrapolated: np.ndarray


def compose_effects(base: ParamSet, sets: Sequence[Sequence[ScreenLocus]], *, draws: LocusDraws | None = None,
                    member_ids: np.ndarray | None = None) -> Composed:
    """Compose loci with explicit effects onto background rows (SPEC 6.4 without the complex-minimum rule).

    ``base`` has one row per set (or one row for all). Per parameter: ``theta = clip(set if a set effect exists
    else theta0 * PROD scales + SUM shifts, lo, hi)``; clipping sets ``clipped``, leaving the calibrated domain
    sets ``extrapolated``. With ``draws`` and ``member_ids`` ``(N,)`` the magnitudes are the member's sampled
    ones (rows of member :data:`NOMINAL_MEMBER` and all rows without ``draws`` use the medians exactly). Two
    different ``set`` values on one parameter in one genotype raise (SPEC 6.2 rule 6).
    """
    n = len(sets)
    if base.n not in (1, n):
        raise ValueError(f"base has {base.n} rows for {n} sets")
    members = (np.full(n, NOMINAL_MEMBER, dtype=np.int64) if member_ids is None
               else np.asarray(member_ids, dtype=np.int64))
    if members.shape != (n,):
        raise ValueError("member_ids must have one entry per set")
    rows_of: dict[str, list[int]] = {}
    locus_of: dict[str, ScreenLocus] = {}
    for i, loci in enumerate(sets):
        canonical_set(loci)
        for locus in loci:
            rows_of.setdefault(locus.id, []).append(i)
            locus_of[locus.id] = locus
    scale: dict[str, np.ndarray] = {}
    shift: dict[str, np.ndarray] = {}
    fixed: dict[str, np.ndarray] = {}
    for lid in sorted(rows_of, key=lambda key: (locus_of[key].gene, key)):      # canonical gene order per row
        locus, rows = locus_of[lid], np.asarray(rows_of[lid], dtype=np.int64)
        sampled = draws is not None and locus.allele in draws.z
        mem = members[rows]
        nominal = mem < 0
        for eff in locus.effects:
            values = np.full(rows.shape, eff.value)
            if sampled and not nominal.all():
                safe = np.where(nominal, 0, mem)
                drawn = sample_effect(eff, draws.z[locus.allele][safe], draws.flipped[locus.allele][safe])
                values = np.where(nominal, eff.value, drawn)
            if eff.kind == "scale":
                scale.setdefault(eff.param, np.ones(n))[rows] *= values
            elif eff.kind == "shift":
                shift.setdefault(eff.param, np.zeros(n))[rows] += values
            else:
                column = fixed.setdefault(eff.param, np.full(n, np.nan))
                clash = ~np.isnan(column[rows]) & (column[rows] != values)
                if clash.any():
                    raise ValueError(f"two different set effects on {eff.param} in one genotype")
                column[rows] = values
    new: dict[str, np.ndarray] = {}
    for name in sorted(set(scale) | set(shift) | set(fixed)):
        theta = np.broadcast_to(base[name][:, 0], (n,)).copy()
        if name in scale:
            theta = theta * scale[name]
        if name in shift:
            theta = theta + shift[name]
        if name in fixed:
            theta = np.where(np.isnan(fixed[name]), theta, fixed[name])
        new[name] = theta
    composed = base.replace(new) if new else base
    if composed.n != n:
        composed = composed.tile(n)
    touched = sorted(new)
    extrapolated = composed.extrapolated(touched) if touched else np.zeros(n, dtype=bool)
    composed, clipped = composed.clip(touched) if touched else (composed, np.zeros(n, dtype=bool))
    return Composed(params=composed, clipped=clipped, extrapolated=extrapolated)


# ---------------------------------------------------------------------------------------------------------------------
# pruning rules (SPEC 7.3)
# ---------------------------------------------------------------------------------------------------------------------
def select_pairs(eps_abs: np.ndarray, *, threshold: float, synthetic: np.ndarray | None = None,
                 censored: np.ndarray | None = None, listed: np.ndarray | None = None, random_frac: float = 0.10,
                 generator: np.random.Generator | None = None) -> np.ndarray:
    """Reason each nominal pair goes to the ensemble stage (SPEC 7.3 item 2), ``""`` = not selected.

    ``eps_abs`` ``(P,)`` is the largest ``|eps_M|`` over the margins in stage N. A pair is selected if it exceeds
    ``threshold`` (``"eps"``), has a censored term so that its score is only an inequality (``"censored"``), is a
    synthetic failure at ``STD`` (``"synthetic"``) or is a listed known interaction (``"listed"``); a uniform
    random share ``random_frac`` of the REMAINING pairs is added as the false-negative control (``"random"``).
    """
    eps_abs = np.asarray(eps_abs, dtype=np.float64)
    n = eps_abs.shape[0]
    reason = np.full(n, "", dtype=object)
    for mask, label in ((listed, "listed"), (synthetic, "synthetic"), (censored, "censored"),
                        (np.nan_to_num(eps_abs, nan=0.0) > threshold, "eps")):
        if mask is not None:
            reason[np.asarray(mask, dtype=bool)] = label
    rest = np.flatnonzero(reason == "")
    n_random = int(math.ceil(random_frac * rest.size)) if random_frac > 0.0 else 0
    if n_random:
        if generator is None:
            raise ValueError("a generator is needed for the random share")
        reason[np.sort(generator.choice(rest, size=n_random, replace=False))] = "random"
    return reason


def select_triples(loci: Sequence[ScreenLocus], *, hit_pairs: Iterable[frozenset[str]] = (),
                   module_mean_abs: Mapping[frozenset[str], float] | None = None, tau: float = 0.15,
                   random_frac: float = 0.02, generator: np.random.Generator | None = None
                   ) -> list[tuple[tuple[ScreenLocus, ...], str]]:
    """Triples to evaluate nominally, with the reason (SPEC 7.3 item 3).

    (a) ``"pair"``: a constituent pair (a frozenset of two locus ids) is in ``hit_pairs`` (the robust
    interactions of stage E); (b) ``"modules"``: the three loci lie in three different modules and every one of
    the three module pairs has ``|mean eps_M|`` above the noise floor ``tau`` (``module_mean_abs`` keyed by a
    frozenset of two module names); (c) ``"random"``: a uniform sample of ``random_frac`` of the remaining
    triples. Control loci enter only through (c).
    """
    hits = {frozenset(pair) for pair in hit_pairs}
    means = dict(module_mean_abs or {})
    chosen: list[tuple[tuple[ScreenLocus, ...], str]] = []
    rest: list[tuple[ScreenLocus, ...]] = []
    for triple in enumerate_sets(loci, 3):
        pairs = list(itertools.combinations(triple, 2))
        if any(frozenset((a.id, b.id)) in hits for a, b in pairs):
            chosen.append((triple, "pair"))
            continue
        modules = {l.module for l in triple}
        if (len(modules) == 3 and not any(l.is_control for l in triple)
                and all(means.get(frozenset((a.module, b.module)), 0.0) > tau for a, b in pairs)):
            chosen.append((triple, "modules"))
            continue
        rest.append(triple)
    n_random = int(math.ceil(random_frac * len(rest))) if random_frac > 0.0 else 0
    if n_random:
        if generator is None:
            raise ValueError("a generator is needed for the random share")
        picked = set(generator.choice(len(rest), size=n_random, replace=False).tolist())
        chosen.extend((triple, "random") for i, triple in enumerate(rest) if i in picked)
    return chosen


def beam_children(parents: Iterable[Sequence[ScreenLocus]], loci: Sequence[ScreenLocus],
                  exclude: Iterable[frozenset[str]] = ()) -> list[tuple[ScreenLocus, ...]]:
    """All sets made by adding one locus of another gene to a parent set (SPEC 7.3 item 4), canonical, each once,
    sorted by genotype id; sets whose locus ids are in ``exclude`` (already evaluated) are left out."""
    seen = {frozenset(e) for e in exclude}
    out: dict[str, tuple[ScreenLocus, ...]] = {}
    for parent in parents:
        genes = {l.gene for l in parent}
        for locus in loci:
            if locus.gene in genes:
                continue
            key = frozenset(l.id for l in parent) | {locus.id}
            if key in seen:
                continue
            seen.add(key)
            child = canonical_set((*parent, locus))
            out[genotype_id(child)] = child
    return [out[k] for k in sorted(out)]


def beam_select(set_ids: Sequence[str], margin: np.ndarray, failing: np.ndarray, width: int) -> np.ndarray:
    """Indices of the ``width`` non-failing sets with the lowest margin (ties broken by set id): the beam that
    is expanded to the next order (SPEC 7.3 item 4). Rows with a NaN margin are never kept."""
    margin = np.asarray(margin, dtype=np.float64)
    ok = np.flatnonzero(~np.asarray(failing, dtype=bool) & ~np.isnan(margin))
    order = sorted(ok.tolist(), key=lambda i: (margin[i], set_ids[i]))
    return np.asarray(order[:max(int(width), 0)], dtype=np.int64)


def minimal_failing_sets(failing: Mapping[frozenset[str], bool]) -> list[dict[str, Any]]:
    """Failing sets with no failing proper subset among the evaluated sets (SPEC 7.3 item 4).

    ``failing`` maps the locus ids of every evaluated set (the empty set = wild type included) to whether it has
    ``dx11`` at ``STD``. Because nothing is assumed monotone, minimality is only as good as the subsets that were
    evaluated: each record reports ``n_subsets`` (proper subsets, 2^n - 1), ``n_evaluated`` of them and
    ``complete`` = all evaluated. Sorted by order, then by the sorted locus ids.
    """
    out: list[dict[str, Any]] = []
    for loci, fails in failing.items():
        if not fails or not loci:
            continue
        members = sorted(loci)
        n_eval, minimal = 0, True
        for size in range(len(members)):
            for subset in itertools.combinations(members, size):
                state = failing.get(frozenset(subset))
                if state is None:
                    continue
                n_eval += 1
                if state:
                    minimal = False
                    break
            if not minimal:
                break
        if minimal:
            n_subsets = 2 ** len(members) - 1
            out.append({"loci": tuple(members), "order": len(members), "n_subsets": n_subsets,
                        "n_evaluated": n_eval, "complete": n_eval == n_subsets})
    out.sort(key=lambda rec: (rec["order"], rec["loci"]))
    return out
