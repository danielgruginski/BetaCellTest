"""Gene-catalog schema (SPEC 6.2): dataclasses, the strict parser with loader rules 1-3, dosage defaults (6.3).

A catalog file is a YAML list of gene entries in the exact format of SPEC 6.2. This module turns one entry into a
:class:`Gene` and raises :class:`CatalogError` (with file and gene) on any violation of the loader rules:

1. every ``effects[*].param`` exists in the registry with ``role: gene_handle``; ``scale`` medians > 0; ``gsd >= 1``;
   every effect and every gene has a provenance block with a known tag;
2. genes with ``acts_in != beta_cell`` may only target ``env.*``, ``init.B0`` or ``org.G_ren``;
3. ``mapping_confidence`` sets a minimum ``gsd`` (high 1.15, medium 1.5, low 2.0, unknown 3.0 and
   ``sign_flip_prob >= 0.3``); a magnitude tagged ``ASSUMED`` or ``RECALLED`` needs ``gsd >= 1.5`` unless a listed
   ``calibrated_by`` test currently passes.

Rules 4 (species transfer) and 6 (conflicting ``set`` effects) act at sampling and composition time; rule 5 (panel
membership) lives in :mod:`betacell.genes.catalog`.

Conventions beyond the worked example of SPEC 6.2 (documented at the top of every data file):

* a ``het`` / ``hom`` magnitude may be ``null``: the effect is absent at that zygosity (e.g. ``slow.calp`` of
  ``WFS1_lof`` acts in homozygotes only; ``x0.5 ; =0`` is written as a ``scale`` effect with ``hom: null`` plus a
  ``set`` effect with ``het: null``);
* ``stated: false`` marks a magnitude that SPEC 6.6 does not give and that was carried over from the other zygosity;
* ``median`` and ``mapping_confidence`` may be ``{human: ..., mouse: ...}`` where the species differ.

This module contains no gene name (SPEC 6.1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Collection, Mapping

from ..params import PROFILES, ParamRegistry
from ..provenance import Provenance, ProvenanceError, Tag
from .genotype import is_symbol

__all__ = [
    "CatalogError", "ACTS_IN", "EVIDENCE_GRADES", "ALLELE_CLASSES", "CONTROL_CLASS", "LOSS_CLASSES", "KINDS",
    "ZYGOSITIES", "MAPPING_CONFIDENCE", "MIN_GSD", "MIN_FLIP_UNKNOWN", "ASSUMED_MIN_GSD", "SPECIES_TRANSFER",
    "NEAR_NEUTRAL_LN", "CAVEAT_KINDS", "MODULES", "CONTROL_MODULE", "DOSAGE_MODELS", "Magnitude", "Effect",
    "Caveat", "OddsRatio", "Allele", "Gene", "derive_dosage", "weakest_confidence", "weakest_evidence",
]

#: Where a gene acts (SPEC 6.2).
ACTS_IN: tuple[str, ...] = ("beta_cell", "organism_insulin_action", "organism_immune", "developmental")
#: A monogenic + mechanism | B strong functional | C GWAS / suggestive | D speculative.
EVIDENCE_GRADES: tuple[str, ...] = ("A", "B", "C", "D")
#: Allele classes of SPEC 6.2.
ALLELE_CLASSES: tuple[str, ...] = ("LoF", "hypomorph", "GoF", "dominant_negative", "derepression", "risk_common",
                                   "protective")
#: Class of sham and decoy alleles; legal only in the ``controls`` section of ``panels.yaml`` (SPEC 6.7).
CONTROL_CLASS = "control"
#: Classes whose ``scale`` effects fall under the complex-minimum rule (SPEC 6.4).
LOSS_CLASSES: tuple[str, ...] = ("LoF", "hypomorph")
KINDS: tuple[str, ...] = ("scale", "shift", "set")
ZYGOSITIES: tuple[str, ...] = ("het", "hom")
#: Mapping confidence, weakest first ("parameter, direction AND magnitude", SPEC 6.2).
MAPPING_CONFIDENCE: tuple[str, ...] = ("unknown", "low", "medium", "high")
#: Loader rule 3: minimum geometric SD per mapping confidence.
MIN_GSD: dict[str, float] = {"high": 1.15, "medium": 1.5, "low": 2.0, "unknown": 3.0}
#: Loader rule 3: minimum sign-flip probability for mapping confidence ``unknown``.
MIN_FLIP_UNKNOWN = 0.3
#: Loader rule 3: minimum geometric SD of a magnitude tagged ASSUMED or RECALLED.
ASSUMED_MIN_GSD = 1.5
#: Loader rule 4: factor on ln(gsd) when the run's profile is not in ``species_of_evidence``.
SPECIES_TRANSFER = 1.5
#: SPEC 6.5: scale medians with ``|ln median|`` below this are sampled on the deviation from 1.
NEAR_NEUTRAL_LN = 0.1
#: Kinds of caveat of SPEC 9.6.
CAVEAT_KINDS: tuple[str, ...] = ("quarantined", "direction_only", "calibrated_severity")
#: The 19 module files of SPEC 6.1.
MODULES: tuple[str, ...] = (
    "glucose_sensing", "mitochondria", "katp_channels", "ion_channels", "ca_handling", "exocytosis", "insulin_gene",
    "er_upr", "proteostasis_autophagy", "redox", "apoptosis", "cell_cycle", "identity_tf", "incretin_gpcr",
    "insulin_signalling", "immune_interface", "amyloid", "out_of_cell", "developmental",
)
#: Module name of the sham and decoy pseudo-genes of ``panels.yaml``.
CONTROL_MODULE = "controls"
#: Dosage models of SPEC 6.3.
DOSAGE_MODELS: tuple[str, ...] = ("additive", "haplosufficient", "dominant_negative")

_OUT_OF_CELL_PARAMS = ("init.B0", "org.G_ren")          # plus every env.* (loader rule 2)
_GENE_KEYS = frozenset({"gene", "hgnc_id", "module", "complex", "acts_in", "evidence_grade", "evidence_note",
                        "aliases", "disease", "inheritance", "provenance_gene", "caveats", "notes", "excluded",
                        "lint_waive", "alleles"})
_GENE_REQUIRED = ("gene", "module", "acts_in", "evidence_grade", "provenance_gene", "alleles")
_ALLELE_KEYS = frozenset({"id", "class", "screen", "screen_zygosity", "species_of_evidence", "mapping_confidence",
                          "requires_module", "odds_ratio", "mechanism", "caveats", "effects", "notes"})
_ALLELE_REQUIRED = ("id", "class", "screen", "screen_zygosity", "species_of_evidence", "mapping_confidence",
                    "mechanism", "effects")
_EFFECT_KEYS = frozenset({"param", "kind", "het", "hom", "sign_flip_prob", "calibrated_by", "provenance"})
_EFFECT_REQUIRED = ("param", "kind", "het", "hom", "sign_flip_prob", "provenance")
_MAGNITUDE_KEYS = frozenset({"median", "gsd", "stated"})
_CAVEAT_KEYS = frozenset({"kind", "id", "profiles", "tests", "note"})
_ODDS_KEYS = frozenset({"value", "tag", "ref"})
_GSD_EPS = 1e-12


class CatalogError(ValueError):
    """A catalog entry violates the schema or a loader rule of SPEC 6.2; the message names file and gene."""


# ---------------------------------------------------------------------------------------------------------------------
# dataclasses
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Magnitude:
    """Median effect at one zygosity with its lognormal prior width (SPEC 6.2, 6.5).

    ``stated`` is False when SPEC 6.6 gives no value for this zygosity and the value of the other zygosity was
    carried over; composition flags rows that use such a magnitude.
    """

    median: float
    gsd: float = 1.0
    stated: bool = True

    @property
    def ln_gsd(self) -> float:
        return math.log(self.gsd)


@dataclass(frozen=True)
class Effect:
    """One parameter effect of an allele (SPEC 6.2): ``scale`` multiplies, ``shift`` adds, ``set`` replaces."""

    param: str
    kind: str
    het: Magnitude | None
    hom: Magnitude | None
    sign_flip_prob: float
    calibrated_by: tuple[str, ...]
    provenance: Provenance

    def magnitude(self, zygosity: str) -> Magnitude | None:
        """Magnitude at ``"het"`` or ``"hom"``; None = no effect at that zygosity."""
        if zygosity not in ZYGOSITIES:
            raise ValueError(f"zygosity must be one of {ZYGOSITIES}, got {zygosity!r}")
        return self.het if zygosity == "het" else self.hom

    @property
    def developmental(self) -> bool:
        """True for a start-value effect: developmental defects enter only as ``init.B0`` (SPEC 5.1)."""
        return self.param == "init.B0"


@dataclass(frozen=True)
class Caveat:
    """A quarantine or label of SPEC 9.6 attached to a gene or an allele; empty ``profiles`` = every profile."""

    kind: str
    id: str
    profiles: tuple[str, ...]
    tests: tuple[str, ...]
    note: str

    def applies(self, profile: str) -> bool:
        return not self.profiles or profile in self.profiles


@dataclass(frozen=True)
class OddsRatio:
    """Odds ratio of a common allele with the tag of the number (used by the liability calibration G30)."""

    value: float
    provenance: Provenance


@dataclass(frozen=True)
class Allele:
    """An allele CLASS of a gene (not a specific variant unless named), resolved for one profile (SPEC 6.2)."""

    id: str
    cls: str
    screen: bool
    screen_zygosity: str
    species_of_evidence: tuple[str, ...]
    mapping_confidence: str
    mechanism: str
    effects: tuple[Effect, ...]
    requires_module: str | None = None
    odds_ratio: OddsRatio | None = None
    caveats: tuple[Caveat, ...] = ()
    notes: str = ""

    def effects_at(self, zygosity: str) -> tuple[tuple[Effect, Magnitude], ...]:
        """The effects that act at ``zygosity`` with their magnitudes."""
        out = []
        for effect in self.effects:
            mag = effect.magnitude(zygosity)
            if mag is not None:
                out.append((effect, mag))
        return tuple(out)

    def species_factor(self, profile: str) -> float:
        """Factor on ln(gsd): 1.5 if ``profile`` is not in ``species_of_evidence`` (loader rule 4), else 1."""
        return 1.0 if profile in self.species_of_evidence else SPECIES_TRANSFER

    @property
    def max_flip_prob(self) -> float:
        return max((e.sign_flip_prob for e in self.effects), default=0.0)

    @property
    def params(self) -> tuple[str, ...]:
        """Distinct target parameters, in file order."""
        return tuple(dict.fromkeys(e.param for e in self.effects))

    @property
    def developmental(self) -> bool:
        return any(e.developmental for e in self.effects)


@dataclass(frozen=True)
class Gene:
    """One catalog gene with its alleles (SPEC 6.2). ``evidence_grade`` is None where SPEC 6.6 gives none
    (developmental table, control pseudo-genes)."""

    gene: str
    module: str
    acts_in: str
    evidence_grade: str | None
    provenance: Provenance
    alleles: tuple[Allele, ...]
    hgnc_id: str | None = None
    complex: str | None = None
    disease: tuple[str, ...] = ()
    inheritance: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    evidence_note: str = ""
    caveats: tuple[Caveat, ...] = ()
    notes: str = ""
    excluded: str = ""
    lint_waive: tuple[str, ...] = ()
    source: str = ""

    def allele(self, allele_id: str) -> Allele:
        for allele in self.alleles:
            if allele.id == allele_id:
                return allele
        raise KeyError(f"gene {self.gene} has no allele {allele_id!r}")

    @property
    def is_control(self) -> bool:
        return self.module == CONTROL_MODULE

    @classmethod
    def from_mapping(cls, obj: Any, registry: ParamRegistry, *, source: str = "",
                     passing_tests: Collection[str] = (), control: bool = False) -> "Gene":
        """Parse and validate one gene entry of a catalog file for the profile of ``registry``.

        ``passing_tests``: ids of acceptance tests that currently pass (relaxes the ASSUMED / RECALLED width floor
        of loader rule 3 for magnitudes that list one of them in ``calibrated_by``). ``control``: the entry comes
        from the ``controls`` section of ``panels.yaml`` (module ``controls``, class ``control`` are legal there
        and nowhere else). Raises :class:`CatalogError`.
        """
        return _parse_gene(obj, registry, source, frozenset(passing_tests), control)


# ---------------------------------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------------------------------
def weakest_confidence(values: Collection[str]) -> str:
    """The weakest mapping confidence of a set of loci (``summary.confidence`` of SPEC 7.9)."""
    if not values:
        raise ValueError("no mapping confidence given")
    return min(values, key=MAPPING_CONFIDENCE.index)


def weakest_evidence(values: Collection[str | None]) -> str | None:
    """The weakest evidence grade of a set of loci; None (ungraded) counts as weakest."""
    if not values:
        raise ValueError("no evidence grade given")
    if any(v is None for v in values):
        return None
    return max(values, key=EVIDENCE_GRADES.index)       # type: ignore[arg-type]


def derive_dosage(activity: float = 0.0, model: str = "additive", e: float | None = None) -> tuple[float, float]:
    """Default ``(het, hom)`` scale multipliers of an allele with residual ``activity`` (0 = null) - SPEC 6.3.

    ``dose`` is the mean activity of the two copies: ``(1 + activity) / 2`` for a heterozygote, ``activity`` for a
    homozygote.

    * ``additive``: multiplier = dose (null het 0.5) - enzymes and channels with clinically visible carriers;
    * ``haplosufficient``: multiplier = dose^e, ``e`` = 0.3 by default (null het 0.5^0.3 = 0.81) - recessive disease
      genes with clinically normal carriers;
    * ``dominant_negative``: an ``n``-mer (``n = e``, default 2) is functional only if all subunits are wild type;
      poisoned assemblies keep ``activity``: het = 0.5^n + (1 - 0.5^n) activity (null het 0.5^n).

    The SPEC table gives the null-allele heterozygote only; the extension to ``activity > 0`` and to homozygotes is
    the ASSUMED reading stated above. A calibrated magnitude (GCK het 0.70) is entered as a number with
    ``calibrated_by``, not derived here.
    """
    if not 0.0 <= activity <= 1.0:
        raise ValueError(f"activity must be in [0, 1], got {activity}")
    het_dose = 0.5 * (1.0 + activity)
    if model == "additive":
        return het_dose, activity
    if model == "haplosufficient":
        exponent = 0.3 if e is None else float(e)
        if exponent <= 0.0:
            raise ValueError("the haplosufficiency exponent e must be positive")
        return het_dose ** exponent, activity ** exponent
    if model == "dominant_negative":
        n = 2.0 if e is None else float(e)
        if n < 1.0:
            raise ValueError("dominant_negative needs an assembly size n >= 1")
        intact = 0.5 ** n
        return intact + (1.0 - intact) * activity, activity
    raise ValueError(f"unknown dosage model {model!r}; known: {DOSAGE_MODELS} (calibrated magnitudes are entered "
                     "as numbers with calibrated_by)")


# ---------------------------------------------------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------------------------------------------------
def _fail(where: str, message: str) -> CatalogError:
    return CatalogError(f"{where}: {message}")


def _check_keys(obj: Any, allowed: frozenset[str], required: tuple[str, ...], where: str, what: str) -> None:
    if not isinstance(obj, Mapping):
        raise _fail(where, f"{what} must be a mapping, got {type(obj).__name__}")
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise _fail(where, f"unknown {what} keys {unknown}")
    missing = [k for k in required if k not in obj]
    if missing:
        raise _fail(where, f"{what} is missing {missing}")


def _number(value: Any, where: str, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(where, f"{what} must be a number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise _fail(where, f"{what} must be finite, got {value!r}")
    return out


def _per_profile(value: Any, profile: str, where: str, what: str) -> Any:
    """Resolve ``{human: ..., mouse: ...}`` for the profile; plain values pass through."""
    if isinstance(value, Mapping):
        if set(value) - set(PROFILES):
            raise _fail(where, f"{what}: per-profile keys must be among {PROFILES}, got {sorted(value)}")
        if profile not in value:
            raise _fail(where, f"{what}: no value for profile {profile!r}")
        return value[profile]
    return value


def _strings(value: Any, where: str, what: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        raise _fail(where, f"{what} must be a list, got {value!r}")
    return tuple(str(v) for v in value)


def _provenance(obj: Any, where: str, what: str) -> Provenance:
    try:
        return Provenance.from_obj(obj, where=what)
    except ProvenanceError as err:
        raise _fail(where, str(err)) from None


def _parse_caveats(obj: Any, where: str) -> tuple[Caveat, ...]:
    if obj is None:
        return ()
    if not isinstance(obj, (list, tuple)):
        raise _fail(where, "caveats must be a list")
    out = []
    for item in obj:
        _check_keys(item, _CAVEAT_KEYS, ("kind", "id"), where, "caveat")
        if item["kind"] not in CAVEAT_KINDS:
            raise _fail(where, f"caveat kind {item['kind']!r} is not one of {CAVEAT_KINDS}")
        profiles = _strings(item.get("profiles"), where, "caveat profiles")
        if set(profiles) - set(PROFILES):
            raise _fail(where, f"caveat profiles {profiles} are not among {PROFILES}")
        out.append(Caveat(item["kind"], str(item["id"]), profiles, _strings(item.get("tests"), where, "caveat tests"),
                          str(item.get("note") or "")))
    return tuple(out)


def _parse_magnitude(obj: Any, kind: str, profile: str, where: str) -> Magnitude | None:
    if obj is None:
        return None
    _check_keys(obj, _MAGNITUDE_KEYS, ("median",), where, "magnitude")
    median = _number(_per_profile(obj["median"], profile, where, "median"), where, "median")
    gsd = _number(obj.get("gsd", 1.0), where, "gsd")
    stated = obj.get("stated", True)
    if not isinstance(stated, bool):
        raise _fail(where, f"stated must be true or false, got {stated!r}")
    if kind == "scale" and median <= 0.0:
        raise _fail(where, f"a scale median must be > 0, got {median} (loader rule 1)")
    if gsd < 1.0:
        raise _fail(where, f"gsd must be >= 1, got {gsd} (loader rule 1)")
    return Magnitude(median, gsd, stated)


def _parse_effect(obj: Any, registry: ParamRegistry, acts_in: str, confidence: str, passing: frozenset[str],
                  where: str) -> Effect:
    _check_keys(obj, _EFFECT_KEYS, _EFFECT_REQUIRED, where, "effect")
    param = obj["param"]
    where = f"{where} effect on {param}"
    # rule 1: registered gene handle
    if not isinstance(param, str) or param not in registry:
        raise _fail(where, f"unknown parameter {param!r}: not in the registry (loader rule 1)")
    if not registry[param].is_gene_handle:
        raise _fail(where, f"parameter {param} has role {registry[param].role!r}, not gene_handle (loader rule 1)")
    # rule 2: out-of-cell genes
    if acts_in != "beta_cell" and not (param.startswith("env.") or param in _OUT_OF_CELL_PARAMS):
        raise _fail(where, f"a gene with acts_in {acts_in!r} may only target env.*, init.B0 or org.G_ren "
                           "(loader rule 2)")
    kind = obj["kind"]
    if kind not in KINDS:
        raise _fail(where, f"kind {kind!r} is not one of {KINDS}")
    het = _parse_magnitude(obj["het"], kind, registry.profile, f"{where} het")
    hom = _parse_magnitude(obj["hom"], kind, registry.profile, f"{where} hom")
    if het is None and hom is None:
        raise _fail(where, "het and hom are both null: the effect never acts")
    if het is not None and hom is not None and not (het.stated or hom.stated):
        raise _fail(where, "het and hom are both marked `stated: false`")
    flip = _number(obj["sign_flip_prob"], where, "sign_flip_prob")
    if not 0.0 <= flip <= 1.0:
        raise _fail(where, f"sign_flip_prob must be in [0, 1], got {flip}")
    calibrated_by = _strings(obj.get("calibrated_by"), where, "calibrated_by")
    provenance = _provenance(obj["provenance"], where, "effect provenance")
    # rule 3: prior width
    if kind != "set":
        floor = MIN_GSD[confidence]
        reason = f"mapping_confidence {confidence}"
        if provenance.tag in (Tag.ASSUMED, Tag.RECALLED) and not passing.intersection(calibrated_by) \
                and ASSUMED_MIN_GSD > floor:
            floor = ASSUMED_MIN_GSD
            reason = f"a magnitude tagged {provenance.tag.value} with no passing calibrated_by test"
        for zygosity, mag in (("het", het), ("hom", hom)):
            if mag is not None and mag.gsd < floor - _GSD_EPS:
                raise _fail(where, f"{zygosity} gsd {mag.gsd} is below the minimum {floor} for {reason} "
                                   "(loader rule 3)")
        if confidence == "unknown" and flip < MIN_FLIP_UNKNOWN - _GSD_EPS:
            raise _fail(where, f"mapping_confidence unknown needs sign_flip_prob >= {MIN_FLIP_UNKNOWN}, got {flip} "
                               "(loader rule 3)")
    return Effect(param, kind, het, hom, flip, calibrated_by, provenance)


def _parse_allele(obj: Any, registry: ParamRegistry, acts_in: str, passing: frozenset[str], control: bool,
                  where: str) -> Allele:
    _check_keys(obj, _ALLELE_KEYS, _ALLELE_REQUIRED, where, "allele")
    allele_id = obj["id"]
    if not is_symbol(allele_id):
        raise _fail(where, f"allele id {allele_id!r} is not a valid id (letters, digits, '_', '.', '-')")
    where = f"{where} allele {allele_id}"
    cls = obj["class"]
    legal = (CONTROL_CLASS,) if control else ALLELE_CLASSES
    if cls not in legal:
        raise _fail(where, f"class {cls!r} is not one of {legal}")
    if not isinstance(obj["screen"], bool):
        raise _fail(where, f"screen must be true or false, got {obj['screen']!r}")
    zygosity = obj["screen_zygosity"]
    if zygosity not in ZYGOSITIES:
        raise _fail(where, f"screen_zygosity {zygosity!r} is not one of {ZYGOSITIES}")
    species = _strings(obj["species_of_evidence"], where, "species_of_evidence")
    if set(species) - set(PROFILES):
        raise _fail(where, f"species_of_evidence {species} is not among {PROFILES}")
    confidence = _per_profile(obj["mapping_confidence"], registry.profile, where, "mapping_confidence")
    if confidence not in MAPPING_CONFIDENCE:
        raise _fail(where, f"mapping_confidence {confidence!r} is not one of {MAPPING_CONFIDENCE}")
    requires = obj.get("requires_module")
    if requires is not None and not isinstance(requires, str):
        raise _fail(where, f"requires_module must be a module name or null, got {requires!r}")
    effects_obj = obj["effects"]
    if not isinstance(effects_obj, (list, tuple)) or not effects_obj:
        raise _fail(where, "effects must be a non-empty list")
    effects = tuple(_parse_effect(e, registry, acts_in, confidence, passing, where) for e in effects_obj)
    for zyg in ZYGOSITIES:                              # at most one effect per parameter and zygosity
        seen: set[str] = set()
        for effect in effects:
            if effect.magnitude(zyg) is not None:
                if effect.param in seen:
                    raise _fail(where, f"two effects act on {effect.param} at zygosity {zyg}")
                seen.add(effect.param)
    odds = None
    if obj.get("odds_ratio") is not None:
        _check_keys(obj["odds_ratio"], _ODDS_KEYS, ("value", "tag"), where, "odds_ratio")
        value = _number(obj["odds_ratio"]["value"], where, "odds_ratio value")
        if value <= 0.0:
            raise _fail(where, f"odds_ratio value must be > 0, got {value}")
        odds = OddsRatio(value, _provenance({"tag": obj["odds_ratio"]["tag"], "ref": obj["odds_ratio"].get("ref")},
                                            where, "odds_ratio"))
    return Allele(
        id=allele_id, cls=cls, screen=obj["screen"], screen_zygosity=zygosity, species_of_evidence=species,
        mapping_confidence=confidence, mechanism=str(obj["mechanism"] or ""), effects=effects,
        requires_module=requires, odds_ratio=odds, caveats=_parse_caveats(obj.get("caveats"), where),
        notes=str(obj.get("notes") or ""),
    )


def _parse_gene(obj: Any, registry: ParamRegistry, source: str, passing: frozenset[str], control: bool) -> Gene:
    where = source or "catalog"
    if isinstance(obj, Mapping) and "gene" in obj:
        where = f"{where}: gene {obj['gene']}"
    _check_keys(obj, _GENE_KEYS, _GENE_REQUIRED, where, "gene")
    name = obj["gene"]
    if not is_symbol(name):
        raise _fail(where, f"gene name {name!r} is not a valid symbol (letters, digits, '_', '.', '-')")
    module = obj["module"]
    legal_modules = (CONTROL_MODULE,) if control else MODULES
    if module not in legal_modules:
        raise _fail(where, f"module {module!r} is not one of {legal_modules}")
    acts_in = obj["acts_in"]
    if acts_in not in ACTS_IN:
        raise _fail(where, f"acts_in {acts_in!r} is not one of {ACTS_IN}")
    grade = obj["evidence_grade"]
    if grade is not None and grade not in EVIDENCE_GRADES:
        raise _fail(where, f"evidence_grade {grade!r} is not one of {EVIDENCE_GRADES} (or null where the SPEC "
                           "gives none)")
    if "provenance_gene" not in obj or obj["provenance_gene"] is None:
        raise _fail(where, "missing provenance_gene (loader rule 1)")
    provenance = _provenance(obj["provenance_gene"], where, "provenance_gene")
    complex_id = obj.get("complex")
    if complex_id is not None and not isinstance(complex_id, str):
        raise _fail(where, f"complex must be an id or null, got {complex_id!r}")
    hgnc = obj.get("hgnc_id")
    if hgnc is not None and not isinstance(hgnc, str):
        raise _fail(where, f"hgnc_id must be a string or null, got {hgnc!r}")
    alleles_obj = obj["alleles"]
    if alleles_obj is None:
        alleles_obj = []
    if not isinstance(alleles_obj, (list, tuple)):
        raise _fail(where, "alleles must be a list")
    alleles = tuple(_parse_allele(a, registry, acts_in, passing, control, where) for a in alleles_obj)
    ids = [a.id for a in alleles]
    if len(set(ids)) != len(ids):
        raise _fail(where, f"duplicate allele ids {sorted(i for i in set(ids) if ids.count(i) > 1)}")
    return Gene(
        gene=name, module=module, acts_in=acts_in, evidence_grade=grade, provenance=provenance, alleles=alleles,
        hgnc_id=hgnc, complex=complex_id, disease=_strings(obj.get("disease"), where, "disease"),
        inheritance=_strings(obj.get("inheritance"), where, "inheritance"),
        aliases=_strings(obj.get("aliases"), where, "aliases"), evidence_note=str(obj.get("evidence_note") or ""),
        caveats=_parse_caveats(obj.get("caveats"), where), notes=str(obj.get("notes") or ""),
        excluded=str(obj.get("excluded") or ""), lint_waive=_strings(obj.get("lint_waive"), where, "lint_waive"),
        source=source,
    )
