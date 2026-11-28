"""Gene catalog: loader, panels, lint (SPEC 6.1, 6.2, 6.7).

Gene facts are data (``betacell/data/genes/<module>.yaml`` plus ``panels.yaml``); this module contains no gene name.
:func:`load_catalog` validates every entry against the parameter registry (loader rules of SPEC 6.2, enforced in
:mod:`betacell.genes.schema`) and returns an immutable :class:`Catalog` resolved for the registry's profile::

    catalog = load_catalog()                       # packaged catalog, human profile
    loci = catalog.panel("core")                   # the 79 screen alleles as Locus objects
    assert catalog.lint() == []                    # soft consistency checks
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Iterable, Mapping, NamedTuple, Sequence

import numpy as np
import yaml

from ..params import PROFILES, ParamRegistry, data_path
from .genotype import REF_ALLELE, Genotype
from .schema import (CAVEAT_KINDS, EVIDENCE_GRADES, KINDS, LOSS_CLASSES, MODULES, ZYGOSITIES, Allele,
                     Caveat, CatalogError, Gene)

__all__ = ["PANELS_FILE", "PANEL_NAMES", "Locus", "LocusEffect", "ExcludedEntry", "QuarantinedSet", "EffectTable", "Catalog",
           "load_catalog"]

#: File name of the panel definitions inside ``data/genes``.
PANELS_FILE = "panels.yaml"
#: Panels of SPEC 6.7 (``sham`` and ``decoy`` are the two halves of ``controls``).
PANEL_NAMES: tuple[str, ...] = ("core", "anchors", "extended", "environment", "controls", "sham", "decoy")

_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_PANEL_KEYS = frozenset({"core", "anchors", "extended", "environment", "quarantined_sets", "controls", "excluded"})
_DECOY_PREFIX = "num.decoy_"
_TEST_ID_RE = re.compile(r"^[A-Z]{1,3}\d+[A-Z]?$")
_KIND_CODE = {kind: code for code, kind in enumerate(KINDS)}     # scale 0, shift 1, set 2


# ---------------------------------------------------------------------------------------------------------------------
# small records
# ---------------------------------------------------------------------------------------------------------------------
class LocusEffect(NamedTuple):
    """Median effect of a locus on one parameter at the locus's zygosity (``value``: multiplier, shift or set)."""

    param: str
    kind: str
    value: float
    gsd: float


@dataclass(frozen=True)
class Locus:
    """One screen locus (SPEC 7.1): an allele at a zygosity, or an environment pseudo-locus.

    ``kind`` is ``"gene"``, ``"sham"``, ``"decoy"`` or ``"environment"``. For genetic loci ``id`` and ``allele``
    are the allele id, ``gene`` the gene (the exclusivity group: alleles of one gene never share a set),
    ``effects`` the median effects at ``zygosity`` and :attr:`genotype` the single-locus genotype. For environment
    pseudo-loci ``gene`` is the scenario (levels of one ladder are mutually exclusive), ``zygosity`` is None and
    ``environment`` holds the settings (``{"scenario": "IMM", "log2_E": -4.0}``). ``quarantined`` and ``labels``
    are evaluated for the catalog's profile (SPEC 9.6); ``flip_prob`` is the allele's largest ``sign_flip_prob``.
    """

    id: str
    kind: str
    module: str
    gene: str
    allele: str
    zygosity: str | None = None
    allele_class: str | None = None
    evidence_grade: str | None = None
    mapping_confidence: str | None = None
    flip_prob: float = 0.0
    quarantined: bool = False
    labels: tuple[str, ...] = ()
    effects: tuple[LocusEffect, ...] = ()
    environment: Mapping[str, Any] | None = None

    @property
    def is_genetic(self) -> bool:
        return self.kind != "environment"

    @property
    def genotype(self) -> Genotype:
        """Single-locus genotype; the reference genotype for an environment pseudo-locus."""
        if not self.is_genetic:
            return Genotype()
        return Genotype.single(self.gene, self.allele, self.zygosity)


@dataclass(frozen=True)
class ExcludedEntry:
    """Genes (or the SPEC's wording for an allele class) without a mechanistic handle in v1, with the reason."""

    items: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class QuarantinedSet:
    """A quarantine that holds for a combination of alleles (SPEC 9.6); empty ``profiles`` = every profile."""

    id: str
    alleles: tuple[str, ...]
    profiles: tuple[str, ...]
    tests: tuple[str, ...]
    note: str


@dataclass(frozen=True)
class EffectTable:
    """Flat arrays of every (allele, zygosity, effect) record of a catalog - the sparse genotype -> parameter map
    used by :func:`betacell.genes.compose.compose`.

    Records are sorted by (allele, zygosity); ``start[a, z]`` / ``count[a, z]`` delimit the records of allele ``a``
    at zygosity ``z`` (0 het, 1 hom). ``ln_gsd`` already contains the species-transfer factor of loader rule 4
    for the catalog's profile. ``complex`` is the obligate-complex index of loss-of-function scale records and -1
    elsewhere (SPEC 6.4).
    """

    allele_ids: tuple[str, ...]
    allele_index: Mapping[str, int]
    allele_gene: np.ndarray        # (A,) index into `genes`
    allele_flip: np.ndarray        # (A,) largest sign_flip_prob of the allele's effects
    genes: tuple[str, ...]
    params: tuple[str, ...]        # targeted parameters; `param` indexes this tuple
    complexes: tuple[str, ...]
    start: np.ndarray              # (A, 2)
    count: np.ndarray              # (A, 2)
    allele: np.ndarray             # (R,) per record
    zygosity: np.ndarray           # (R,) 0 het, 1 hom
    param: np.ndarray              # (R,)
    kind: np.ndarray               # (R,) 0 scale, 1 shift, 2 set
    median: np.ndarray             # (R,)
    ln_gsd: np.ndarray             # (R,)
    flip: np.ndarray               # (R,)
    complex: np.ndarray            # (R,)
    stated: np.ndarray             # (R,) bool


# ---------------------------------------------------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------------------------------------------------
class Catalog:
    """The validated gene catalog of one profile (SPEC 6). Immutable after construction.

    Attributes
    ----------
    registry, profile     the parameter registry the entries were validated against
    genes                 ``{gene name: Gene}`` in file order, control pseudo-genes last
    alleles               ``{allele id: Allele}``; allele ids are unique across the catalog
    excluded              the "excluded in v1" list of SPEC 6.6
    quarantined_sets      combination-level quarantines (SPEC 9.6)
    sources, sha256       SHA-256 per source file and of all of them (run manifest, SPEC 7.9)
    """

    def __init__(self, genes: Sequence[Gene], registry: ParamRegistry, *, panels: Mapping[str, Any] | None = None,
                 sources: Mapping[str, str] | None = None, panels_source: str = PANELS_FILE) -> None:
        self.registry = registry
        self.profile = registry.profile
        self.sources: dict[str, str] = dict(sources or {})
        self.sha256: str = hashlib.sha256(
            "\n".join(f"{name}:{digest}" for name, digest in sorted(self.sources.items())).encode()).hexdigest()
        self.genes: dict[str, Gene] = {}
        self.alleles: dict[str, Allele] = {}
        self._gene_of: dict[str, Gene] = {}
        for gene in genes:
            self._add_gene(gene)
        self._panels_source = panels_source
        self._core: tuple[str, ...] | None = None
        self._anchors: tuple[tuple[str, str], ...] = ()
        self._extended_rule: dict[str, Any] = {"evidence_grades": ["A", "B", "C"], "acts_in": ["beta_cell"],
                                               "exclude_quarantined": True, "require_enabled_module": True}
        self._environment: tuple[Locus, ...] = ()
        self.quarantined_sets: tuple[QuarantinedSet, ...] = ()
        self.excluded: tuple[ExcludedEntry, ...] = ()
        if panels is not None:
            self._read_panels(panels)
        self._table: EffectTable | None = None

    # ---- construction
    def _add_gene(self, gene: Gene) -> None:
        where = f"{gene.source or 'catalog'}: gene {gene.gene}"
        if gene.gene in self.genes:
            raise CatalogError(f"{where}: gene listed twice (also in {self.genes[gene.gene].source or 'catalog'})")
        self.genes[gene.gene] = gene
        for allele in gene.alleles:
            if allele.id in self.alleles:
                raise CatalogError(f"{where}: allele id {allele.id} is already used by gene "
                                   f"{self._gene_of[allele.id].gene}")
            self.alleles[allele.id] = allele
            self._gene_of[allele.id] = gene

    def _known(self, allele_id: Any, where: str) -> str:
        if allele_id not in self.alleles:
            raise CatalogError(f"{where}: unknown allele {allele_id!r}")
        return allele_id

    def _read_panels(self, panels: Mapping[str, Any]) -> None:
        src = self._panels_source
        if not isinstance(panels, Mapping):
            raise CatalogError(f"{src}: the panels file must be a mapping")
        unknown = sorted(set(panels) - _PANEL_KEYS)
        if unknown:
            raise CatalogError(f"{src}: unknown panel keys {unknown}; known: {sorted(_PANEL_KEYS)}")
        controls = panels.get("controls") or {}
        if set(controls) - {"genes"}:
            raise CatalogError(f"{src}: controls takes only the key 'genes'")
        for entry in controls.get("genes") or []:
            self._add_gene(Gene.from_mapping(entry, self.registry, source=f"{src} controls", control=True))
        if panels.get("core") is not None:
            core = [self._known(a, f"{src} core") for a in panels["core"]]
            if len(set(core)) != len(core):
                raise CatalogError(f"{src} core: duplicate alleles")
            self._core = tuple(core)
        anchors = []
        for item in panels.get("anchors") or []:
            if not isinstance(item, Mapping) or set(item) - {"allele", "zygosity", "note"} or "allele" not in item:
                raise CatalogError(f"{src} anchors: entries are {{allele, zygosity, note}}, got {item!r}")
            allele_id = self._known(item["allele"], f"{src} anchors")
            zygosity = item.get("zygosity") or self.alleles[allele_id].screen_zygosity
            if zygosity not in ZYGOSITIES:
                raise CatalogError(f"{src} anchors: zygosity {zygosity!r} of {allele_id} is not one of {ZYGOSITIES}")
            anchors.append((allele_id, zygosity))
        self._anchors = tuple(anchors)
        if panels.get("extended") is not None:
            rule = (panels["extended"] or {}).get("rule")
            if not isinstance(rule, Mapping) or set(rule) - set(self._extended_rule):
                raise CatalogError(f"{src} extended: expected rule with keys {sorted(self._extended_rule)}")
            self._extended_rule.update(rule)
            if set(self._extended_rule["evidence_grades"]) - set(EVIDENCE_GRADES):
                raise CatalogError(f"{src} extended: evidence_grades must be among {EVIDENCE_GRADES}")
        env_loci = []
        for item in panels.get("environment") or []:
            if not isinstance(item, Mapping) or "id" not in item or "scenario" not in item:
                raise CatalogError(f"{src} environment: entries need id and scenario, got {item!r}")
            settings = {k: v for k, v in item.items() if k not in ("id", "note")}
            env_loci.append(Locus(id=str(item["id"]), kind="environment", module="environment",
                                  gene=str(item["scenario"]), allele=str(item["id"]), environment=settings))
        if len({loc.id for loc in env_loci}) != len(env_loci):
            raise CatalogError(f"{src} environment: duplicate pseudo-locus ids")
        self._environment = tuple(env_loci)
        qsets = []
        for item in panels.get("quarantined_sets") or []:
            if not isinstance(item, Mapping) or set(item) - {"id", "alleles", "profiles", "tests", "note"} \
                    or "id" not in item or not item.get("alleles"):
                raise CatalogError(f"{src} quarantined_sets: entries are {{id, alleles, profiles, tests, note}}")
            profiles = tuple(item.get("profiles") or ())
            if set(profiles) - set(PROFILES):
                raise CatalogError(f"{src} quarantined_sets {item['id']}: profiles must be among {PROFILES}")
            qsets.append(QuarantinedSet(
                str(item["id"]), tuple(self._known(a, f"{src} quarantined_sets {item['id']}") for a in item["alleles"]),
                profiles, tuple(str(t) for t in item.get("tests") or ()), str(item.get("note") or "")))
        self.quarantined_sets = tuple(qsets)
        excluded = []
        for item in panels.get("excluded") or []:
            if not isinstance(item, Mapping) or set(item) != {"items", "reason"}:
                raise CatalogError(f"{src} excluded: entries are {{items, reason}}, got {item!r}")
            excluded.append(ExcludedEntry(tuple(str(i) for i in item["items"]), str(item["reason"])))
        self.excluded = tuple(excluded)

    # ---- lookup
    def __contains__(self, name: object) -> bool:
        return name in self.genes

    def __len__(self) -> int:
        return len(self.genes)

    def __repr__(self) -> str:
        return f"Catalog(profile={self.profile!r}, genes={len(self.genes)}, alleles={len(self.alleles)})"

    def gene(self, name: str) -> Gene:
        """Gene by its catalog name; raises :class:`CatalogError` if unknown."""
        try:
            return self.genes[name]
        except KeyError:
            raise CatalogError(f"unknown gene {name!r}") from None

    def find_gene(self, symbol: str) -> Gene:
        """Gene by catalog name or alias (e.g. the second gene of a shared locus)."""
        if symbol in self.genes:
            return self.genes[symbol]
        for gene in self.genes.values():
            if symbol in gene.aliases:
                return gene
        raise CatalogError(f"unknown gene {symbol!r}")

    def allele(self, allele_id: str) -> Allele:
        try:
            return self.alleles[allele_id]
        except KeyError:
            raise CatalogError(f"unknown allele {allele_id!r}") from None

    def gene_of(self, allele_id: str) -> Gene:
        """The gene that carries ``allele_id``."""
        self.allele(allele_id)
        return self._gene_of[allele_id]

    def genes_in_module(self, module: str) -> tuple[Gene, ...]:
        return tuple(g for g in self.genes.values() if g.module == module)

    def genes_targeting(self, params: Collection[str]) -> tuple[Gene, ...]:
        """Genes with an effect on one of ``params`` (quarantine by handle, SPEC 9.6)."""
        wanted = set(params)
        return tuple(g for g in self.genes.values() if any(wanted.intersection(a.params) for a in g.alleles))

    def targeted_params(self) -> tuple[str, ...]:
        """Gene handles targeted by at least one catalog effect, in registry order."""
        used = {e.param for a in self.alleles.values() for e in a.effects}
        return tuple(n for n in self.registry.names if n in used)

    def set_values(self, param: str) -> tuple[float, ...]:
        """Distinct values that ``set`` effects give to ``param`` (ascending); empty if no allele sets it. The
        parameter-space map evaluates set handles at these values (SPEC 7.4)."""
        values = {mag.median for a in self.alleles.values() for e in a.effects if e.param == param
                  and e.kind == "set" for mag in (e.het, e.hom) if mag is not None}
        return tuple(sorted(values))

    def module_enabled(self, module: str | None) -> bool:
        """True if an optional model module is switched on in the registry (``slow.<module>_on`` default 1)."""
        if module is None:
            return True
        switch = f"slow.{module}_on"
        return switch in self.registry and self.registry[switch].default == 1.0

    # ---- caveats and quarantine (SPEC 9.6)
    def caveats(self, allele_id: str) -> tuple[Caveat, ...]:
        """Caveats of the allele and its gene that apply to the catalog's profile."""
        gene = self.gene_of(allele_id)
        return tuple(c for c in gene.caveats + self.alleles[allele_id].caveats if c.applies(self.profile))

    def labels(self, allele_id: str) -> tuple[str, ...]:
        """Distinct caveat kinds of the allele (``quarantined``, ``direction_only``, ``calibrated_severity``)."""
        kinds = {c.kind for c in self.caveats(allele_id)}
        return tuple(k for k in CAVEAT_KINDS if k in kinds)

    def is_quarantined(self, allele_id: str) -> bool:
        return "quarantined" in self.labels(allele_id)

    def quarantine_ids(self, allele_ids: Iterable[str]) -> tuple[str, ...]:
        """Ids of every quarantine that hits a set of alleles in this profile: allele- and gene-level caveats of the
        members plus combination-level sets that are fully contained. Empty = the set may enter headline tables."""
        alleles = list(dict.fromkeys(allele_ids))
        found: dict[str, None] = {}
        for allele_id in alleles:
            for caveat in self.caveats(allele_id):
                if caveat.kind == "quarantined":
                    found[caveat.id] = None
        members = set(alleles)
        for qset in self.quarantined_sets:
            if (not qset.profiles or self.profile in qset.profiles) and members.issuperset(qset.alleles):
                found[qset.id] = None
        return tuple(found)

    # ---- loci and panels (SPEC 6.7)
    def locus(self, allele_id: str, zygosity: str | None = None) -> Locus:
        """Locus of an allele at ``zygosity`` (default: its ``screen_zygosity``)."""
        allele = self.allele(allele_id)
        gene = self._gene_of[allele_id]
        zygosity = zygosity or allele.screen_zygosity
        if zygosity not in ZYGOSITIES:
            raise CatalogError(f"zygosity must be one of {ZYGOSITIES}, got {zygosity!r}")
        kind = "gene"
        if gene.is_control:
            kind = "decoy" if any(p.startswith(_DECOY_PREFIX) for p in allele.params) else "sham"
        labels = self.labels(allele_id)
        effects = tuple(LocusEffect(e.param, e.kind, m.median, m.gsd) for e, m in allele.effects_at(zygosity))
        return Locus(id=allele_id, kind=kind, module=gene.module, gene=gene.gene, allele=allele_id,
                     zygosity=zygosity, allele_class=allele.cls, evidence_grade=gene.evidence_grade,
                     mapping_confidence=allele.mapping_confidence, flip_prob=allele.max_flip_prob,
                     quarantined="quarantined" in labels, labels=labels, effects=effects)

    def single(self, allele_id: str, zygosity: str | None = None) -> Genotype:
        """Single-locus genotype of an allele at ``zygosity`` (default: its screen zygosity)."""
        return self.locus(allele_id, zygosity).genotype

    @property
    def panels(self) -> tuple[str, ...]:
        return PANEL_NAMES

    def _core_ids(self) -> tuple[str, ...]:
        if self._core is not None:
            return self._core
        return tuple(a.id for g in self.genes.values() if not g.is_control for a in g.alleles if a.screen)

    def _in_extended(self, gene: Gene, allele: Allele) -> bool:
        rule = self._extended_rule
        return (not gene.is_control
                and gene.evidence_grade in rule["evidence_grades"]
                and gene.acts_in in rule["acts_in"]
                and (not rule["require_enabled_module"] or self.module_enabled(allele.requires_module))
                and (not rule["exclude_quarantined"] or not self.is_quarantined(allele.id)))

    def panel(self, name: str = "core") -> list[Locus]:
        """Loci of a panel of SPEC 6.7.

        ``core``: the listed screen alleles at their screen zygosity (without a panels file: every allele with
        ``screen: true``); it contains the quarantined PERK-arm loci, which carry ``quarantined = True`` and are
        removed from headline tables by the ranking, not from the screen. ``anchors``: fully penetrant monogenic
        states, for singles and rescue pairs only. ``extended``: every allele with evidence grade A-C, acting in
        the beta cell, with an enabled module and not quarantined. ``environment``: pseudo-loci. ``controls`` =
        ``sham`` + ``decoy``.
        """
        if name == "core":
            return [self.locus(a) for a in self._core_ids()]
        if name == "anchors":
            return [self.locus(a, z) for a, z in self._anchors]
        if name == "extended":
            return [self.locus(a.id) for g in self.genes.values() for a in g.alleles if self._in_extended(g, a)]
        if name == "environment":
            return list(self._environment)
        if name in ("controls", "sham", "decoy"):
            loci = [self.locus(a.id) for g in self.genes.values() if g.is_control for a in g.alleles]
            return loci if name == "controls" else [loc for loc in loci if loc.kind == name]
        raise CatalogError(f"unknown panel {name!r}; known: {PANEL_NAMES}")

    # ---- genotype checks
    def check_genotype(self, genotype: Genotype) -> None:
        """Raise :class:`CatalogError` if a gene or allele of ``genotype`` is not in the catalog."""
        for gene_name, a, b in genotype.loci:
            gene = self.gene(gene_name)
            for allele_id in (a, b):
                if allele_id != REF_ALLELE and (allele_id not in self.alleles
                                                or self._gene_of[allele_id] is not gene):
                    raise CatalogError(f"genotype {genotype.id}: gene {gene_name} has no allele {allele_id!r}")

    # ---- flat effect table for vectorised composition
    @property
    def table(self) -> EffectTable:
        """The :class:`EffectTable` of this catalog (built once)."""
        if self._table is None:
            self._table = self._build_table()
        return self._table

    def _build_table(self) -> EffectTable:
        allele_ids = tuple(self.alleles)
        gene_names = tuple(self.genes)
        gene_index = {g: i for i, g in enumerate(gene_names)}
        params: dict[str, int] = {}
        complexes: dict[str, int] = {}
        cols: dict[str, list] = {k: [] for k in ("allele", "zygosity", "param", "kind", "median", "ln_gsd", "flip",
                                                  "complex", "stated")}
        start = np.zeros((len(allele_ids), 2), dtype=np.int64)
        count = np.zeros((len(allele_ids), 2), dtype=np.int64)
        for a, allele_id in enumerate(allele_ids):
            allele = self.alleles[allele_id]
            gene = self._gene_of[allele_id]
            factor = allele.species_factor(self.profile)
            for z, zygosity in enumerate(ZYGOSITIES):
                start[a, z] = len(cols["allele"])
                for effect, mag in allele.effects_at(zygosity):
                    in_complex = (gene.complex is not None and effect.kind == "scale" and allele.cls in LOSS_CLASSES)
                    cols["allele"].append(a)
                    cols["zygosity"].append(z)
                    cols["param"].append(params.setdefault(effect.param, len(params)))
                    cols["kind"].append(_KIND_CODE[effect.kind])
                    cols["median"].append(mag.median)
                    cols["ln_gsd"].append(mag.ln_gsd * factor)
                    cols["flip"].append(effect.sign_flip_prob)
                    cols["complex"].append(complexes.setdefault(gene.complex, len(complexes)) if in_complex else -1)
                    cols["stated"].append(mag.stated)
                count[a, z] = len(cols["allele"]) - start[a, z]

        def frozen(values: Any, dtype: Any) -> np.ndarray:
            arr = np.asarray(values, dtype=dtype)
            arr.setflags(write=False)
            return arr

        return EffectTable(
            allele_ids=allele_ids, allele_index={a: i for i, a in enumerate(allele_ids)},
            allele_gene=frozen([gene_index[self._gene_of[a].gene] for a in allele_ids], np.int64),
            allele_flip=frozen([self.alleles[a].max_flip_prob for a in allele_ids], np.float64),
            genes=gene_names, params=tuple(params), complexes=tuple(complexes),
            start=frozen(start, np.int64), count=frozen(count, np.int64),
            allele=frozen(cols["allele"], np.int64), zygosity=frozen(cols["zygosity"], np.int64),
            param=frozen(cols["param"], np.int64), kind=frozen(cols["kind"], np.int64),
            median=frozen(cols["median"], np.float64), ln_gsd=frozen(cols["ln_gsd"], np.float64),
            flip=frozen(cols["flip"], np.float64), complex=frozen(cols["complex"], np.int64),
            stated=frozen(cols["stated"], bool),
        )

    # ---- tables for people
    def to_frame(self):
        """pandas DataFrame, one row per (allele, effect): the catalog as printed by ``betacell catalog show`` and
        in ``docs/ASSUMPTIONS.md`` - magnitudes next to their provenance and confidence (SPEC 0)."""
        import pandas as pd

        rows = []
        for gene in self.genes.values():
            for allele in gene.alleles:
                labels = ",".join(self.labels(allele.id))
                for effect in allele.effects:
                    rows.append({
                        "gene": gene.gene, "module": gene.module, "acts_in": gene.acts_in,
                        "evidence_grade": gene.evidence_grade, "allele": allele.id, "class": allele.cls,
                        "screen": allele.screen, "screen_zygosity": allele.screen_zygosity,
                        "mapping_confidence": allele.mapping_confidence, "labels": labels,
                        "param": effect.param, "kind": effect.kind,
                        "het": None if effect.het is None else effect.het.median,
                        "hom": None if effect.hom is None else effect.hom.median,
                        "het_gsd": None if effect.het is None else effect.het.gsd,
                        "hom_gsd": None if effect.hom is None else effect.hom.gsd,
                        "het_stated": None if effect.het is None else effect.het.stated,
                        "hom_stated": None if effect.hom is None else effect.hom.stated,
                        "sign_flip_prob": effect.sign_flip_prob, "calibrated_by": ",".join(effect.calibrated_by),
                        "tag": effect.provenance.tag.value, "ref": effect.provenance.ref,
                        "gene_tag": gene.provenance.tag.value, "mechanism": allele.mechanism,
                    })
        return pd.DataFrame(rows)

    # ---- lint
    def lint(self) -> list[str]:
        """Soft consistency checks; an empty list means the catalog is clean.

        Hard violations (loader rules 1-3, unknown ids) already raise in :func:`load_catalog`. Each message starts
        with a code; a gene may waive codes with ``lint_waive: [L01, ...]``.

        L01 a single allele leaves the hard bounds of a parameter at its median (it would be clipped on its own);
        L02 ``core`` and the ``screen`` flags disagree, or ``core`` holds a grade-D / ungraded allele, an allele of
        a disabled module, or a screen magnitude that the SPEC does not state;
        L03 an out-of-cell gene targets more than ``env.*``, or a developmental gene more than ``init.B0``;
        L04 control alleles: a sham is not neutral, a decoy leaves ``num.decoy_*``, or a real gene targets a decoy;
        L05 a ``complex`` with a single member gene;
        L06 a gene without alleles and without an ``excluded`` reason (or with both);
        L07 a ``risk_common`` effect that does not list G30 in ``calibrated_by`` (SPEC 9.4);
        L08 a ``calibrated_by`` entry that is not shaped like a test id;
        L09 ``requires_module`` names a module without a registry switch;
        L10 an anchor that is also a core locus at the same zygosity.
        """
        msgs: list[tuple[str, Gene | None, str]] = []
        reg = self.registry
        core = self._core_ids()
        core_set = set(core)
        complex_members: dict[str, set[str]] = {}
        for gene in self.genes.values():
            if gene.complex is not None:
                complex_members.setdefault(gene.complex, set()).add(gene.gene)
            if bool(gene.alleles) == bool(gene.excluded):
                msgs.append(("L06", gene, "a gene needs alleles or an `excluded` reason, not both / neither"))
            for allele in gene.alleles:
                tag = f"allele {allele.id}"
                if allele.requires_module is not None and f"slow.{allele.requires_module}_on" not in reg:
                    msgs.append(("L09", gene, f"{tag}: requires_module {allele.requires_module!r} has no registry "
                                              f"switch slow.{allele.requires_module}_on"))
                for zygosity in ZYGOSITIES:
                    for effect, mag in allele.effects_at(zygosity):
                        spec = reg[effect.param]
                        value = {"scale": spec.default * mag.median, "shift": spec.default + mag.median,
                                 "set": mag.median}[effect.kind]
                        if not spec.lo <= value <= spec.hi:
                            msgs.append(("L01", gene, f"{tag} {zygosity}: {effect.param} = {value:g} leaves the hard "
                                                      f"bounds [{spec.lo:g}, {spec.hi:g}]"))
                for effect in allele.effects:
                    if gene.acts_in.startswith("organism") and not effect.param.startswith("env."):
                        msgs.append(("L03", gene, f"{tag}: out-of-cell genes may only target env.*, not "
                                                  f"{effect.param}"))
                    if gene.acts_in == "developmental" and not effect.developmental:
                        msgs.append(("L03", gene, f"{tag}: developmental genes may only target init.B0, not "
                                                  f"{effect.param}"))
                    is_decoy = effect.param.startswith(_DECOY_PREFIX)
                    if is_decoy and not gene.is_control:
                        msgs.append(("L04", gene, f"{tag}: only control alleles may target {effect.param}"))
                    if allele.cls == "risk_common" and effect.kind != "set" and "G30" not in effect.calibrated_by:
                        msgs.append(("L07", gene, f"{tag}: risk_common effect on {effect.param} does not list G30 in "
                                                  "calibrated_by"))
                    for test in effect.calibrated_by:
                        if not _TEST_ID_RE.match(test):
                            msgs.append(("L08", gene, f"{tag}: calibrated_by entry {test!r} is not a test id"))
                if gene.is_control:
                    decoy = [e.param.startswith(_DECOY_PREFIX) for e in allele.effects]
                    if any(decoy) and not all(decoy):
                        msgs.append(("L04", gene, f"{tag}: a decoy allele may only target num.decoy_*"))
                    if not any(decoy):
                        neutral = all(mag is None or mag.median == (0.0 if e.kind == "shift" else 1.0)
                                      for e in allele.effects if e.kind != "set" for mag in (e.het, e.hom))
                        if not neutral or any(e.kind == "set" for e in allele.effects):
                            msgs.append(("L04", gene, f"{tag}: a sham allele must have every multiplier equal to 1"))
                if allele.screen != (allele.id in core_set):
                    msgs.append(("L02", gene, f"{tag}: screen is {str(allele.screen).lower()} but the allele is "
                                              f"{'in' if allele.id in core_set else 'not in'} panel core"))
                if allele.id in core_set:
                    if gene.evidence_grade in (None, "D"):
                        msgs.append(("L02", gene, f"{tag}: panel core holds an allele of evidence grade "
                                                  f"{gene.evidence_grade} (loader rule 5)"))
                    if not self.module_enabled(allele.requires_module):
                        msgs.append(("L02", gene, f"{tag}: panel core holds an allele of the disabled module "
                                                  f"{allele.requires_module} (loader rule 5)"))
                    if gene.acts_in != "beta_cell":
                        msgs.append(("L02", gene, f"{tag}: panel core holds an allele of a gene acting in "
                                                  f"{gene.acts_in}"))
                    if any(not mag.stated for _, mag in allele.effects_at(allele.screen_zygosity)):
                        msgs.append(("L02", gene, f"{tag}: the screen zygosity {allele.screen_zygosity} uses a "
                                                  "magnitude that the SPEC does not state"))
        for complex_id, members in complex_members.items():
            if len(members) < 2:
                gene = self.genes[next(iter(members))]
                msgs.append(("L05", gene, f"complex {complex_id} has a single member gene"))
        for allele_id, zygosity in self._anchors:
            if allele_id in core_set and self.alleles[allele_id].screen_zygosity == zygosity:
                msgs.append(("L10", self._gene_of[allele_id], f"anchor {allele_id} ({zygosity}) is also a core locus"))
        out = []
        for code, gene, text in msgs:
            if gene is not None and code in gene.lint_waive:
                continue
            where = f"{gene.source or 'catalog'}: gene {gene.gene}: " if gene is not None else ""
            out.append(f"{code} {where}{text}")
        return out


# ---------------------------------------------------------------------------------------------------------------------
# loader
# ---------------------------------------------------------------------------------------------------------------------
def _packaged_files() -> list[tuple[str, bytes]]:
    """(name, bytes) of the packaged catalog: the 19 module files in the order of SPEC 6.1, then panels.yaml."""
    base = data_path("genes")
    present = {entry.name for entry in base.iterdir() if entry.name.endswith(".yaml")}
    names = [f"{module}.yaml" for module in MODULES]
    missing = [n for n in names + [PANELS_FILE] if n not in present]
    if missing:
        raise CatalogError(f"packaged catalog is incomplete: missing {missing}")
    extra = sorted(present - set(names) - {PANELS_FILE})
    if extra:
        raise CatalogError(f"unexpected files in the packaged catalog: {extra} (one file per module, SPEC 6.1)")
    return [(n, base.joinpath(n).read_bytes()) for n in names + [PANELS_FILE]]


def load_catalog(paths: Sequence[Path] | None = None, registry: ParamRegistry | None = None, *,
                 passing_tests: Collection[str] = ()) -> Catalog:
    """Load and validate a gene catalog (SPEC 6.2, 8.4).

    ``paths``: catalog files; default = the packaged ``data/genes`` (19 module files + ``panels.yaml``). A file
    whose top level is a list holds gene entries; a file whose top level is a mapping is the panels file (at most
    one). ``registry``: the parameter registry to validate against and whose profile resolves per-species values;
    default ``ParamRegistry.load("human")``. ``passing_tests``: acceptance-test ids that currently pass (loader
    rule 3). Raises :class:`CatalogError` naming file and gene on the first violation.
    """
    if registry is None:
        registry = ParamRegistry.load("human")
    if paths is None:
        files = _packaged_files()
    else:
        files = []
        for path in paths:
            path = Path(path)
            try:
                files.append((path.name, path.read_bytes()))
            except OSError as err:
                raise CatalogError(f"cannot read catalog file {path}: {err}") from None
        if len({name for name, _ in files}) != len(files):
            raise CatalogError("catalog files must have distinct names")
    genes: list[Gene] = []
    panels: Mapping[str, Any] | None = None
    panels_source = PANELS_FILE
    sources: dict[str, str] = {}
    for name, blob in files:
        sources[name] = hashlib.sha256(blob).hexdigest()
        try:
            doc = yaml.load(blob.decode("utf-8"), Loader=_YAML_LOADER)
        except (yaml.YAMLError, UnicodeDecodeError) as err:
            raise CatalogError(f"{name}: not valid YAML: {err}") from None
        if isinstance(doc, Mapping):
            if panels is not None:
                raise CatalogError(f"{name}: a second panels file (the first was {panels_source})")
            panels, panels_source = doc, name
            continue
        if doc is None:
            doc = []
        if not isinstance(doc, list):
            raise CatalogError(f"{name}: a catalog file is a list of gene entries (or the panels mapping)")
        stem = name.rsplit(".", 1)[0]
        for entry in doc:
            gene = Gene.from_mapping(entry, registry, source=name, passing_tests=passing_tests)
            if stem in MODULES and gene.module != stem:
                raise CatalogError(f"{name}: gene {gene.gene}: module {gene.module!r} does not match the file "
                                   "(one file per module, SPEC 6.1)")
            genes.append(gene)
    return Catalog(genes, registry, panels=panels, sources=sources, panels_source=panels_source)
