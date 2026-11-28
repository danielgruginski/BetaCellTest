"""Acceptance targets, known interactions and the protocol registry (SPEC 9).

Targets are data (``data/validation/targets.yaml``). One *test* of SPEC 9.1-9.5 (``F04``, ``G12``, ``E09`` ...) is
one entry of that file; it expands into one :class:`Target` row per (profile, model, metric), each with its own
tier, pass range, units and provenance, and with the value and status recorded in SPEC Appendix B.3 (``RUN-V``)::

    targets = load_targets(profile="human")          # TargetSet
    targets.rows("O01")                               # the four rows of test O01
    targets.select(tiers=("hard",), split=("calibration",))

A *protocol* is the code that measures the metrics of one test. ``validation/protocols_*.py`` register them::

    @protocol("F02", model="R")
    def threshold_r(ctx: ProtocolContext) -> dict[str, float]:
        return {"threshold_mM": ...}                  # keys = metric names of the test's rows

Split guard (SPEC 9, 9.7): calibration may read calibration-split rows only. :func:`calibration_targets` returns
such a view; in addition every loader here refuses to hand hold-out rows (and the known interactions, which are
all hold-out evidence) to a caller inside ``betacell.calibration`` unless that code states why inside
``with holdout_unlocked("reason"):`` - the one sanctioned use is the single hold-out run after the calibrated
overlay is frozen (SPEC 9.7 step 5).
"""
from __future__ import annotations

import hashlib
import math
import re
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, Sequence

import yaml

from ..params import PROFILES, ParamRegistry, ParamSet, data_path
from ..provenance import Provenance, ProvenanceError, Tag

__all__ = [
    "TIERS", "SPLITS", "LAYERS", "MODELS", "REF_STATUSES", "RESULTS", "LABEL_KINDS", "RELATIONS", "TARGET_PROFILES",
    "TargetsError", "HoldoutAccessError", "ProtocolError",
    "Target", "TestInfo", "RecordedStatus", "QuarantineScope", "Label", "TargetSet",
    "parse_targets", "load_targets", "calibration_targets", "holdout_unlocked", "unlock_reason", "calibration_caller",
    "Partner", "Interaction", "parse_interactions", "load_interactions", "known_allele_pairs",
    "Measurement", "ProtocolContext", "ProtocolSpec", "ProtocolRegistry", "PROTOCOLS", "protocol",
]

#: Tiers of SPEC 9: hard = must pass (failure blocks screens of the profile); hard-q = must pass for its module
#: (failure quarantines the module, 9.6); soft = quantitative window, reported; info = reported only.
TIERS: tuple[str, ...] = ("hard", "hard-q", "soft", "info")
#: ``calibration`` = calibration may use the row; ``holdout`` = the calibrator refuses to read it; ``none`` = the
#: SPEC table gives no split (unit / control tests, expected failures, interface checks): never calibration input.
SPLITS: tuple[str, ...] = ("calibration", "holdout", "none")
LAYERS: tuple[str, ...] = ("numerics", "control", "fast", "slow", "organism", "gene", "interaction")
#: What is exercised: Tier R, Tier F, both (audit), hours mode, days mode, any mode, or the software itself.
MODELS: tuple[str, ...] = ("R", "F", "R-vs-F", "hours", "days", "any", "software")
#: A row belongs to one species profile or, for profile-independent software tests, to ``any``.
TARGET_PROFILES: tuple[str, ...] = PROFILES + ("any",)
#: Recorded status of one row at the defaults of the SPEC (Appendix B.3): n/r = not run by any prototype;
#: info = a value is recorded for a row without a pass range.
REF_STATUSES: tuple[str, ...] = ("pass", "fail", "info", "n/r")
#: Recorded result of a whole test as worded in Appendix B.3 (p, f, partly, weak, info, n/r).
RESULTS: tuple[str, ...] = ("pass", "fail", "partial", "weak", "info", "n/r")
#: Labels of SPEC 9.6 that are not quarantines.
LABEL_KINDS: tuple[str, ...] = ("direction_only", "calibrated_severity")

_SPLIT_ALIASES = {"cal": "calibration", "calibration": "calibration", "hold": "holdout", "holdout": "holdout",
                  "hold-out": "holdout", "-": "none", "none": "none"}
_ID_RE = re.compile(r"^(?:[A-Z]\d{2}F?|AUD)$")
_METRIC_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

_TOP_KEYS = frozenset({"schema", "description", "quarantine_scopes", "labels", "targets"})
_TEST_REQUIRED = ("id", "title", "layer", "spec", "tier", "split", "protocol", "provenance", "status", "checks")
_TEST_KEYS = frozenset(_TEST_REQUIRED) | frozenset({
    "profile", "model", "was_split", "calibrates", "quarantine", "labels", "genotype", "mapping", "scenario",
    "drug", "interaction", "owner", "pytest", "notes"})
_CHECK_KEYS = frozenset({"metric", "profile", "model", "tier", "lo", "hi", "gt", "ge", "lt", "le", "units", "ref",
                         "ref_status", "ref_run", "expected_fail", "doc", "provenance"})
_STATUS_KEYS = frozenset({"result", "run", "source", "measured"})
_SCOPE_KEYS = frozenset({"id", "label", "modules", "whole_module", "handles", "genes", "alleles", "combination",
                         "profiles", "tests", "note"})
_LABEL_KEYS = frozenset({"id", "kind", "alleles", "profiles", "tests", "until_pass", "note"})
_INTERACTION_TOP_KEYS = frozenset({"schema", "description", "interactions"})
_INTERACTION_REQUIRED = ("id", "name", "profile", "a", "b", "relation", "expected", "statistic", "provenance")
_INTERACTION_KEYS = frozenset(_INTERACTION_REQUIRED) | frozenset({
    "phenotype", "sign", "score_metrics", "scenario", "mapped", "same_as", "notes"})
_PARTNER_KEYS = frozenset({"allele", "zygosity", "any_of", "all_of", "environment", "param", "change", "label"})
#: Relations of SPEC 9.5 ("Expected" column) in a closed vocabulary.
RELATIONS: tuple[str, ...] = ("suppression", "rescue", "synergy", "sign_epistasis", "lower_hazard", "monotone_dose",
                              "earlier_onset", "worse_than_either", "synthetic_at_environment")


class TargetsError(ValueError):
    """``targets.yaml`` or ``interactions.yaml`` violates the schema (unknown key, missing provenance ...)."""


class HoldoutAccessError(PermissionError):
    """Calibration code asked for hold-out rows (SPEC 9: the calibrator refuses to read them)."""


class ProtocolError(ValueError):
    """A protocol registration is inconsistent (duplicate, unknown profile ...)."""


# ---------------------------------------------------------------------------------------------------------------------
# dataclasses
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RecordedStatus:
    """Result of a whole test at the defaults of the SPEC: ``result`` in :data:`RESULTS`, the run that produced it
    (``RUN-V`` = Appendix B.3), where the SPEC prints it, and the measured numbers as printed there."""

    result: str
    run: str
    source: str
    measured: str


@dataclass(frozen=True)
class TestInfo:
    """Fields shared by all rows of one test of SPEC 9.1-9.5."""

    __test__ = False                    # not a pytest class

    id: str
    title: str
    layer: str
    spec: str                           #: SPEC section of the table row ("9.2")
    tier: str                           #: tier of the test (rows may override, e.g. F04 hard / soft)
    split: str
    protocol: str                       #: protocol -> metric, as worded in the SPEC table
    provenance: Provenance              #: provenance of the pass ranges
    status: RecordedStatus
    was_split: str = ""                 #: earlier split of a row moved by Appendix B.1 item 14 ("holdout")
    calibrates: tuple[str, ...] = ()    #: constants that were set on this test
    quarantine: tuple[str, ...] = ()    #: quarantine scopes of a hard-q test
    labels: tuple[str, ...] = ()        #: 9.6 labels that depend on this test
    genotype: str = ""                  #: genotype string(s) of a gene anchor (SPEC 3.2 syntax)
    mapping: str = ""                   #: handle changes as printed in SPEC 9.4
    scenario: str = ""                  #: scenario id(s) of ``data/environments.toml``
    drug: str = ""                      #: drug clamp id(s) of ``data/environments.toml``
    interaction: str = ""               #: id in ``interactions.yaml`` (9.5 rows)
    owner: str = ""                     #: build unit whose pytest file carries a 9.1 test
    pytest: str = ""                    #: that pytest file
    notes: str = ""


@dataclass(frozen=True)
class Target:
    """One acceptance row: a metric of a test in one profile and model with its tier and pass range.

    The range is ``lo .. hi`` with each bound closed unless ``lo_open`` / ``hi_open`` (the SPEC's ``>`` and ``<``);
    a missing bound is unbounded. ``units == "bool"`` rows expect 1 (true) or 0. ``ref`` / ``ref_status`` /
    ``ref_run`` are the value and status recorded in the SPEC at its defaults (Appendix B.3 unless ``ref_run``
    says otherwise); they are the *current status* shown while a protocol is not implemented. ``ref_status`` is
    ``pass`` / ``fail`` (computed from ``ref`` and the range, or stated for rows without a printed number),
    ``info`` (value recorded, no pass range) or ``n/r`` (not run by any prototype).
    """

    id: str
    metric: str
    layer: str
    profile: str
    model: str
    tier: str
    split: str
    protocol: str
    lo: float | None
    hi: float | None
    units: str
    provenance: Provenance
    lo_open: bool = False
    hi_open: bool = False
    expected_fail: bool = False
    quarantine: tuple[str, ...] = ()
    ref: float | None = None
    ref_status: str = "n/r"
    ref_run: str = ""
    doc: str = ""
    title: str = ""

    @property
    def key(self) -> str:
        """Unique key of the row: ``"F04/mouse/R/PF_11mM"``."""
        return f"{self.id}/{self.profile}/{self.model}/{self.metric}"

    @property
    def is_hard(self) -> bool:
        """True for tiers ``hard`` and ``hard-q`` (must pass)."""
        return self.tier in ("hard", "hard-q")

    @property
    def has_range(self) -> bool:
        return self.lo is not None or self.hi is not None

    @property
    def range_text(self) -> str:
        """Pass range as text: ``[5, 8]``, ``> 0.95``, ``<= 1.2``, ``true``, ``-`` (report only)."""
        if not self.has_range:
            return "-"
        if self.units == "bool":
            return "true" if self.lo == 1.0 else "false"
        if self.lo is not None and self.hi is not None:
            if self.lo == self.hi:
                return f"= {self.lo:g}"
            return f"{'(' if self.lo_open else '['}{self.lo:g}, {self.hi:g}{')' if self.hi_open else ']'}"
        if self.lo is not None:
            return f"{'>' if self.lo_open else '>='} {self.lo:g}"
        return f"{'<' if self.hi_open else '<='} {self.hi:g}"

    def check(self, value: float | bool | None) -> bool | None:
        """True / False = ``value`` inside / outside the pass range; None if there is no range or no finite value."""
        if value is None or not self.has_range:
            return None
        x = float(value)
        if not math.isfinite(x):
            return None
        if self.lo is not None and (x <= self.lo if self.lo_open else x < self.lo):
            return False
        if self.hi is not None and (x >= self.hi if self.hi_open else x > self.hi):
            return False
        return True

    def applies(self, profile: str) -> bool:
        """True if the row belongs to ``profile`` (rows with profile ``any`` belong to every profile)."""
        return self.profile == "any" or self.profile == profile


@dataclass(frozen=True)
class QuarantineScope:
    """What a failing hard-q test quarantines (SPEC 9.6).

    ``whole_module``: every gene of ``modules``. Otherwise the scope is a part of those modules: every allele with
    an effect on one of ``handles`` ("every gene whose effects target the module's handles"), plus the listed
    ``genes`` / ``alleles`` (the sets named in SPEC 9.6). ``combination``: the quarantine holds only for sets that
    contain all of ``alleles`` together. Empty ``profiles`` = every profile.
    """

    id: str
    label: str
    modules: tuple[str, ...]
    tests: tuple[str, ...]
    note: str
    whole_module: bool = False
    handles: tuple[str, ...] = ()
    genes: tuple[str, ...] = ()
    alleles: tuple[str, ...] = ()
    combination: bool = False
    profiles: tuple[str, ...] = ()

    def applies(self, profile: str) -> bool:
        return not self.profiles or profile in self.profiles or profile == "any"


@dataclass(frozen=True)
class Label:
    """A 9.6 label that is not a quarantine: ``direction_only`` (until the ``until_pass`` tests pass) or
    ``calibrated_severity`` (the allele passes its anchor only through a magnitude calibrated on that anchor)."""

    id: str
    kind: str
    alleles: tuple[str, ...]
    note: str
    profiles: tuple[str, ...] = ()
    tests: tuple[str, ...] = ()
    until_pass: tuple[str, ...] = ()

    def applies(self, profile: str) -> bool:
        return not self.profiles or profile in self.profiles or profile == "any"


# ---------------------------------------------------------------------------------------------------------------------
# split guard
# ---------------------------------------------------------------------------------------------------------------------
_CALIBRATION_PACKAGE = "betacell.calibration"
_UNLOCK: ContextVar[str | None] = ContextVar("betacell_holdout_unlock", default=None)


def calibration_caller() -> str | None:
    """Name of the innermost module of ``betacell.calibration`` on the call stack, or None.

    This is how the loaders recognise calibration code (SPEC 9: "the calibrator refuses to read" hold-out rows).
    """
    frame = sys._getframe(1)
    while frame is not None:
        name = frame.f_globals.get("__name__", "")
        if name == _CALIBRATION_PACKAGE or name.startswith(_CALIBRATION_PACKAGE + "."):
            return name
        frame = frame.f_back
    return None


@contextmanager
def holdout_unlocked(reason: str) -> Iterator[None]:
    """Let calibration code read hold-out rows inside the block; ``reason`` is mandatory and is recorded on the
    scoreboard. The one sanctioned use: the single hold-out run after the overlay is frozen (SPEC 9.7 step 5).
    A hold-out row used for tuning must instead be moved to the calibration split in ``targets.yaml``."""
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("holdout_unlocked needs a written reason")
    token = _UNLOCK.set(reason.strip())
    try:
        yield
    finally:
        _UNLOCK.reset(token)


def unlock_reason() -> str | None:
    """Reason of the active :func:`holdout_unlocked` block, or None."""
    return _UNLOCK.get()


def _guarded() -> str | None:
    """Calibration module that must be refused hold-out rows right now, or None if access is free."""
    return None if _UNLOCK.get() is not None else calibration_caller()


# ---------------------------------------------------------------------------------------------------------------------
# TargetSet
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TargetSet:
    """Immutable collection of :class:`Target` rows with the test table, quarantine scopes and labels.

    A set with ``purpose == "calibration"`` holds calibration-split rows only and knows the ids it withholds:
    asking it for one of them raises :class:`HoldoutAccessError` instead of returning nothing.
    """

    rows_: tuple[Target, ...]
    tests: Mapping[str, TestInfo]
    scopes: Mapping[str, QuarantineScope]
    labels: tuple[Label, ...]
    sha256: str
    source: str
    purpose: str = "validation"
    withheld: frozenset[str] = frozenset()      #: test ids with rows this set may not show (ids only, no numbers)
    _by_id: Mapping[str, tuple[Target, ...]] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        by_id: dict[str, list[Target]] = {}
        for row in self.rows_:
            by_id.setdefault(row.id, []).append(row)
        object.__setattr__(self, "_by_id", {k: tuple(v) for k, v in by_id.items()})

    def __iter__(self) -> Iterator[Target]:
        return iter(self.rows_)

    def __len__(self) -> int:
        return len(self.rows_)

    def __contains__(self, test_id: object) -> bool:
        return test_id in self._by_id

    @property
    def ids(self) -> tuple[str, ...]:
        """Test ids with at least one row in this set, in file order."""
        return tuple(self._by_id)

    def rows(self, test_id: str) -> tuple[Target, ...]:
        """Rows of one test. Raises ``KeyError`` for an id without rows here, :class:`HoldoutAccessError` for an
        id this (calibration) view withholds."""
        if test_id in self._by_id:
            return self._by_id[test_id]
        if test_id in self.withheld:
            raise HoldoutAccessError(f"test {test_id} is not in the calibration split; calibration code may not "
                                     "read it (SPEC 9). Move it to split 'calibration' in targets.yaml if it is "
                                     "used for tuning - it then stops being hold-out evidence.")
        raise KeyError(f"no target rows for test {test_id!r}")

    def __getitem__(self, test_id: str) -> tuple[Target, ...]:
        return self.rows(test_id)

    def get(self, key: str) -> Target:
        """Row by its :attr:`Target.key` (``"F04/mouse/R/PF_11mM"``)."""
        test_id = key.split("/", 1)[0]
        for row in self.rows(test_id):
            if row.key == key:
                return row
        raise KeyError(f"no target row {key!r}")

    def test(self, test_id: str) -> TestInfo:
        """Test-level record (title, protocol text, recorded status ...)."""
        self.rows(test_id)                      # same errors as rows()
        return self.tests[test_id]

    def select(self, *, profile: str | None = None, tiers: Collection[str] | None = None,
               split: Collection[str] | None = None, layers: Collection[str] | None = None,
               models: Collection[str] | None = None, ids: Collection[str] | None = None) -> "TargetSet":
        """Sub-set by profile (rows of profile ``any`` always match), tier, split, layer, model and test id.

        ``tiers`` containing ``"hard"`` also selects ``hard-q`` rows (both must pass). Selecting a split this set
        withholds raises :class:`HoldoutAccessError`.
        """
        tiers_ = _tier_filter(tiers)
        split_ = None if split is None else {_split(s, "split filter") for s in _as_tuple(split)}
        if self.purpose == "calibration" and split_ is not None and split_ - {"calibration"}:
            raise HoldoutAccessError("a calibration view holds calibration-split rows only (SPEC 9)")
        if profile is not None and profile not in TARGET_PROFILES:
            raise TargetsError(f"profile must be one of {TARGET_PROFILES}, got {profile!r}")
        ids_ = None if ids is None else set(_as_tuple(ids))
        if ids_ is not None and self.purpose == "calibration" and ids_ & self.withheld:
            raise HoldoutAccessError(f"tests {sorted(ids_ & self.withheld)} are not in the calibration split")
        keep = tuple(
            r for r in self.rows_
            if (profile is None or r.applies(profile))
            and (tiers_ is None or r.tier in tiers_)
            and (split_ is None or r.split in split_)
            and (layers is None or r.layer in layers)
            and (models is None or r.model in models)
            and (ids_ is None or r.id in ids_))
        kept_ids = {r.id for r in keep}
        return TargetSet(keep, {k: v for k, v in self.tests.items() if k in kept_ids}, self.scopes, self.labels,
                         self.sha256, self.source, self.purpose, self.withheld)

    def passing_tests(self, profile: str | None = None) -> frozenset[str]:
        """Ids of tests that pass according to the recorded status (Appendix B.3): the test's result is ``pass``
        and, among its rows with a pass range (of ``profile``; registered expected failures aside), at least one
        is recorded as a pass and none as a fail. Feeds catalog loader rule 3 (SPEC 6.2: a ``calibrated_by`` test
        that currently passes)."""
        out = set()
        for test_id, rows in self._by_id.items():
            gate = [r.ref_status for r in rows
                    if (profile is None or r.applies(profile)) and r.has_range and not r.expected_fail]
            if self.tests[test_id].status.result == "pass" and "pass" in gate and "fail" not in gate:
                out.add(test_id)
        return frozenset(out)

    def require_calibration(self, test_ids: Iterable[str]) -> None:
        """Raise :class:`HoldoutAccessError` unless every id is a calibration-split test (use it on the test ids a
        calibrated value cites: a ``CAL`` provenance must not name hold-out evidence)."""
        bad = []
        for test_id in test_ids:
            info = self.tests.get(test_id)
            if info is None:
                if test_id in self.withheld:
                    bad.append(test_id)
                    continue
                raise KeyError(f"unknown test id {test_id!r}")
            if any(r.split != "calibration" for r in self._by_id.get(test_id, ())) or info.split != "calibration":
                bad.append(test_id)
        if bad:
            raise HoldoutAccessError(f"tests {sorted(bad)} are not in the calibration split (SPEC 9)")

    def to_frame(self):
        """One row per target: id, metric, layer, profile, model, tier, split, lo, hi, range, units, expected_fail,
        quarantine, ref, ref_status, ref_run, provenance, protocol, doc (a ``pandas.DataFrame``)."""
        import pandas as pd

        return pd.DataFrame([{
            "id": r.id, "metric": r.metric, "layer": r.layer, "profile": r.profile, "model": r.model,
            "tier": r.tier, "split": r.split, "lo": _nan(r.lo), "hi": _nan(r.hi), "range": r.range_text,
            "units": r.units, "expected_fail": r.expected_fail, "quarantine": ",".join(r.quarantine),
            "ref": _nan(r.ref), "ref_status": r.ref_status, "ref_run": r.ref_run,
            "provenance": str(r.provenance), "protocol": r.protocol, "doc": r.doc,
        } for r in self.rows_], columns=["id", "metric", "layer", "profile", "model", "tier", "split", "lo", "hi",
                                         "range", "units", "expected_fail", "quarantine", "ref", "ref_status",
                                         "ref_run", "provenance", "protocol", "doc"])


def _nan(x: float | None) -> float:
    return float("nan") if x is None else float(x)


def _as_tuple(obj: Any) -> tuple:
    if obj is None:
        return ()
    if isinstance(obj, (str, bytes)):
        return (obj,)
    return tuple(obj)


def _tier_filter(tiers: Collection[str] | None) -> set[str] | None:
    if tiers is None:
        return None
    out = set()
    for tier in _as_tuple(tiers):
        if tier not in TIERS:
            raise TargetsError(f"tier must be one of {TIERS}, got {tier!r}")
        out.add(tier)
        if tier == "hard":
            out.add("hard-q")
    return out


def _split(value: Any, where: str) -> str:
    try:
        return _SPLIT_ALIASES[str(value).strip().lower()]
    except KeyError:
        raise TargetsError(f"{where}: split must be one of {SPLITS} (or cal / hold / -), got {value!r}") from None


# ---------------------------------------------------------------------------------------------------------------------
# parsing targets.yaml
# ---------------------------------------------------------------------------------------------------------------------
def _number(value: Any, where: str) -> float | None:
    """YAML number -> float; accepts numeric strings (YAML 1.1 reads ``1e-4`` as text); None stays None."""
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise TargetsError(f"{where}: {value!r} is not a number") from None
    if math.isnan(x):
        raise TargetsError(f"{where}: NaN is not a valid number")
    return x


def _per_profile(value: Any, profile: str, where: str, convert: Callable[[Any, str], Any]) -> Any:
    """Scalar, or a ``{human: ..., mouse: ...}`` mapping resolved for ``profile`` (missing profile -> None)."""
    if isinstance(value, Mapping):
        extra = set(value) - set(PROFILES)
        if extra:
            raise TargetsError(f"{where}: per-profile mapping has unknown keys {sorted(extra)}")
        return convert(value.get(profile), where)
    return convert(value, where)


def _strings(value: Any, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, Sequence) or not all(isinstance(v, str) for v in value):
        raise TargetsError(f"{where}: expected a list of strings")
    return tuple(value)


def _check_keys(obj: Any, allowed: frozenset[str], required: Sequence[str], where: str) -> None:
    if not isinstance(obj, Mapping):
        raise TargetsError(f"{where}: expected a mapping, got {type(obj).__name__}")
    unknown = set(obj) - allowed
    if unknown:
        raise TargetsError(f"{where}: unknown keys {sorted(unknown)}")
    missing = [k for k in required if k not in obj or obj[k] in (None, "")]
    if missing:
        raise TargetsError(f"{where}: missing {missing}")


def _provenance(obj: Any, where: str) -> Provenance:
    try:
        return Provenance.from_obj(obj, where=where)
    except ProvenanceError as err:
        raise TargetsError(str(err)) from None


def _run_tag(value: Any, where: str) -> str:
    try:
        return Tag.parse(value).value
    except ProvenanceError as err:
        raise TargetsError(f"{where}: {err}") from None


def _parse_status(obj: Any, where: str) -> RecordedStatus:
    _check_keys(obj, _STATUS_KEYS, ("result", "run", "source"), where)
    if obj["result"] not in RESULTS:
        raise TargetsError(f"{where}: result must be one of {RESULTS}, got {obj['result']!r}")
    return RecordedStatus(obj["result"], _run_tag(obj["run"], where), str(obj["source"]),
                          str(obj.get("measured") or ""))


def _parse_bounds(check: Mapping[str, Any], profile: str, where: str) -> tuple[float | None, float | None, bool, bool]:
    lows = [k for k in ("lo", "ge", "gt") if check.get(k) is not None]
    highs = [k for k in ("hi", "le", "lt") if check.get(k) is not None]
    if len(lows) > 1 or len(highs) > 1:
        raise TargetsError(f"{where}: give at most one lower (lo / ge / gt) and one upper (hi / le / lt) bound")
    lo = _per_profile(check[lows[0]], profile, where, _number) if lows else None
    hi = _per_profile(check[highs[0]], profile, where, _number) if highs else None
    lo_open, hi_open = bool(lows and lows[0] == "gt"), bool(highs and highs[0] == "lt")
    if lo is not None and hi is not None and (lo > hi or (lo == hi and (lo_open or hi_open))):
        raise TargetsError(f"{where}: empty pass range ({lo:g} .. {hi:g})")
    return lo, hi, lo_open, hi_open


def _ref_status(value: Any, where: str) -> str | None:
    if value is None:
        return None
    if value not in REF_STATUSES:
        raise TargetsError(f"{where}: ref_status must be one of {REF_STATUSES}, got {value!r}")
    return value


def _expand_check(test: TestInfo, check: Mapping[str, Any], defaults: Mapping[str, Any], where: str) -> list[Target]:
    _check_keys(check, _CHECK_KEYS, ("metric", "units"), where)
    metric = str(check["metric"])
    if not _METRIC_RE.match(metric):
        raise TargetsError(f"{where}: metric name {metric!r} must be an identifier")
    where = f"{where} {metric}"
    profile = check.get("profile", defaults.get("profile"))
    model = check.get("model", defaults.get("model"))
    tier = check.get("tier", test.tier)
    if profile not in TARGET_PROFILES + ("both",):
        raise TargetsError(f"{where}: profile must be one of {TARGET_PROFILES + ('both',)}, got {profile!r}")
    if model not in MODELS:
        raise TargetsError(f"{where}: model must be one of {MODELS}, got {model!r}")
    if tier not in TIERS:
        raise TargetsError(f"{where}: tier must be one of {TIERS}, got {tier!r}")
    units = str(check["units"])
    provenance = _provenance(check["provenance"], where) if "provenance" in check else test.provenance
    expected_fail = bool(check.get("expected_fail", False))
    quarantine = test.quarantine if tier == "hard-q" else ()
    if tier == "hard-q" and not quarantine:
        raise TargetsError(f"{where}: a hard-q row needs the quarantine scope(s) of its test")
    ref_run = _run_tag(check["ref_run"], where) if check.get("ref_run") else test.status.run
    rows = []
    for prof in (PROFILES if profile == "both" else (profile,)):
        lo, hi, lo_open, hi_open = _parse_bounds(check, prof, where)
        if units == "bool" and not (lo == hi and lo in (0.0, 1.0)):
            raise TargetsError(f"{where}: a bool row needs lo = hi = 1 (true) or 0 (false)")
        if lo is None and hi is None and tier != "info":
            raise TargetsError(f"{where}: only info rows may be without a pass range")
        ref = _per_profile(check.get("ref"), prof, where, _number)
        stated = _per_profile(check.get("ref_status"), prof, where, _ref_status)
        row = Target(id=test.id, metric=metric, layer=test.layer, profile=prof, model=model, tier=tier,
                     split=test.split, protocol=test.protocol, lo=lo, hi=hi, units=units, provenance=provenance,
                     lo_open=lo_open, hi_open=hi_open, expected_fail=expected_fail, quarantine=quarantine, ref=ref,
                     ref_run=ref_run, doc=str(check.get("doc") or ""), title=test.title)
        computed = None if ref is None else row.check(ref)
        if computed is None:
            status = stated or ("info" if ref is not None else "n/r")
            if (status == "info") != (ref is not None and not row.has_range):
                raise TargetsError(f"{where} ({prof}): ref_status info is for a recorded value without a pass range")
        else:
            status = "pass" if computed else "fail"
            if stated is not None and stated != status:
                raise TargetsError(f"{where} ({prof}): ref {ref:g} is a {status} against {row.range_text} but "
                                   f"ref_status says {stated}")
        rows.append(replace(row, ref_status=status))
    return rows


def _parse_test(obj: Any, index: int, scopes: Mapping[str, QuarantineScope], label_ids: Collection[str],
                source: str) -> tuple[TestInfo, list[Target]]:
    where = f"{source} targets[{index}]"
    _check_keys(obj, _TEST_KEYS, _TEST_REQUIRED, where)
    test_id = str(obj["id"])
    where = f"{source} {test_id}"
    if not _ID_RE.match(test_id):
        raise TargetsError(f"{where}: test ids look like F02, G12, F08F or AUD")
    if obj["layer"] not in LAYERS:
        raise TargetsError(f"{where}: layer must be one of {LAYERS}, got {obj['layer']!r}")
    if obj["tier"] not in TIERS:
        raise TargetsError(f"{where}: tier must be one of {TIERS}, got {obj['tier']!r}")
    split = _split(obj["split"], where)
    was_split = _split(obj["was_split"], where) if obj.get("was_split") else ""
    if was_split and not (was_split == "holdout" and split == "calibration"):
        raise TargetsError(f"{where}: was_split records a hold-out row moved to calibration (SPEC B.1 item 14)")
    quarantine = _strings(obj.get("quarantine"), f"{where} quarantine")
    for scope_id in quarantine:
        if scope_id not in scopes:
            raise TargetsError(f"{where}: unknown quarantine scope {scope_id!r}")
    labels = _strings(obj.get("labels"), f"{where} labels")
    for label_id in labels:
        if label_id not in label_ids:
            raise TargetsError(f"{where}: unknown label {label_id!r}")
    test = TestInfo(
        id=test_id, title=str(obj["title"]), layer=obj["layer"], spec=str(obj["spec"]), tier=obj["tier"],
        split=split, protocol=str(obj["protocol"]), provenance=_provenance(obj["provenance"], where),
        status=_parse_status(obj["status"], f"{where} status"), was_split=was_split,
        calibrates=_strings(obj.get("calibrates"), f"{where} calibrates"), quarantine=quarantine, labels=labels,
        genotype=str(obj.get("genotype") or ""), mapping=str(obj.get("mapping") or ""),
        scenario=str(obj.get("scenario") or ""), drug=str(obj.get("drug") or ""),
        interaction=str(obj.get("interaction") or ""), owner=str(obj.get("owner") or ""),
        pytest=str(obj.get("pytest") or ""), notes=str(obj.get("notes") or ""))
    checks = obj["checks"]
    if not isinstance(checks, Sequence) or isinstance(checks, str) or not checks:
        raise TargetsError(f"{where}: checks must be a non-empty list")
    defaults = {"profile": obj.get("profile"), "model": obj.get("model")}
    rows: list[Target] = []
    for check in checks:
        rows.extend(_expand_check(test, check, defaults, where))
    keys = [r.key for r in rows]
    if len(set(keys)) != len(keys):
        dup = sorted({k for k in keys if keys.count(k) > 1})
        raise TargetsError(f"{where}: duplicate rows {dup}")
    if quarantine and not any(r.tier == "hard-q" for r in rows):
        raise TargetsError(f"{where}: quarantine scopes are given but no row is hard-q")
    return test, rows


def _parse_scope(obj: Any, index: int, source: str) -> QuarantineScope:
    where = f"{source} quarantine_scopes[{index}]"
    _check_keys(obj, _SCOPE_KEYS, ("id", "label", "modules", "tests", "note"), where)
    profiles = _strings(obj.get("profiles"), where)
    if set(profiles) - set(PROFILES):
        raise TargetsError(f"{where}: profiles must be among {PROFILES}")
    scope = QuarantineScope(
        id=str(obj["id"]), label=str(obj["label"]), modules=_strings(obj["modules"], where),
        tests=_strings(obj["tests"], where), note=str(obj["note"]), whole_module=bool(obj.get("whole_module", False)),
        handles=_strings(obj.get("handles"), where), genes=_strings(obj.get("genes"), where),
        alleles=_strings(obj.get("alleles"), where), combination=bool(obj.get("combination", False)),
        profiles=profiles)
    if scope.whole_module and (scope.handles or scope.genes or scope.alleles or scope.combination):
        raise TargetsError(f"{where}: a whole-module scope lists no handles, genes or alleles")
    if not scope.whole_module and not (scope.handles or scope.genes or scope.alleles):
        raise TargetsError(f"{where}: a partial scope needs handles, genes or alleles")
    if scope.combination and len(scope.alleles) < 2:
        raise TargetsError(f"{where}: a combination scope needs at least two alleles")
    return scope


def _parse_label(obj: Any, index: int, source: str) -> Label:
    where = f"{source} labels[{index}]"
    _check_keys(obj, _LABEL_KEYS, ("id", "kind", "alleles", "note"), where)
    if obj["kind"] not in LABEL_KINDS:
        raise TargetsError(f"{where}: kind must be one of {LABEL_KINDS}, got {obj['kind']!r}")
    profiles = _strings(obj.get("profiles"), where)
    if set(profiles) - set(PROFILES):
        raise TargetsError(f"{where}: profiles must be among {PROFILES}")
    return Label(id=str(obj["id"]), kind=obj["kind"], alleles=_strings(obj["alleles"], where), note=str(obj["note"]),
                 profiles=profiles, tests=_strings(obj.get("tests"), where),
                 until_pass=_strings(obj.get("until_pass"), where))


def parse_targets(text: str | bytes, *, source: str = "targets.yaml") -> TargetSet:
    """Parse and validate the text of a targets file; raises :class:`TargetsError` with the offending entry."""
    raw = text.encode("utf-8") if isinstance(text, str) else text
    try:
        doc = yaml.load(raw, Loader=_YAML_LOADER)
    except yaml.YAMLError as err:
        raise TargetsError(f"{source}: invalid YAML: {err}") from None
    _check_keys(doc, _TOP_KEYS, ("schema", "targets"), source)
    if doc["schema"] != 1:
        raise TargetsError(f"{source}: unsupported schema {doc['schema']!r}")
    scopes: dict[str, QuarantineScope] = {}
    for i, item in enumerate(doc.get("quarantine_scopes") or []):
        scope = _parse_scope(item, i, source)
        if scope.id in scopes:
            raise TargetsError(f"{source}: duplicate quarantine scope {scope.id!r}")
        scopes[scope.id] = scope
    labels = tuple(_parse_label(item, i, source) for i, item in enumerate(doc.get("labels") or []))
    label_ids = [lab.id for lab in labels]
    if len(set(label_ids)) != len(label_ids):
        raise TargetsError(f"{source}: duplicate label ids")
    tests: dict[str, TestInfo] = {}
    rows: list[Target] = []
    if not isinstance(doc["targets"], Sequence):
        raise TargetsError(f"{source}: targets must be a list")
    for i, item in enumerate(doc["targets"]):
        test, test_rows = _parse_test(item, i, scopes, label_ids, source)
        if test.id in tests:
            raise TargetsError(f"{source}: duplicate test id {test.id}")
        tests[test.id] = test
        rows.extend(test_rows)
    for scope in scopes.values():                       # scopes and hard-q tests must name each other
        for test_id in scope.tests:
            if test_id not in tests or scope.id not in tests[test_id].quarantine:
                raise TargetsError(f"{source}: scope {scope.id} names test {test_id}, which does not quarantine it")
    for test in tests.values():
        for scope_id in test.quarantine:
            if test.id not in scopes[scope_id].tests:
                raise TargetsError(f"{source}: test {test.id} quarantines {scope_id}, which does not list it")
    for lab in labels:
        for test_id in lab.tests + lab.until_pass:
            if test_id not in tests:
                raise TargetsError(f"{source}: label {lab.id} names unknown test {test_id}")
    return TargetSet(tuple(rows), tests, scopes, labels, hashlib.sha256(raw).hexdigest(), source)


_TARGETS_CACHE: dict[tuple[str, str], TargetSet] = {}      # pure memo keyed by file content


def _read(path: Any, default_name: str) -> tuple[bytes, str]:
    if path is None:
        return data_path("validation", default_name).read_bytes(), default_name
    with open(path, "rb") as fh:
        return fh.read(), str(path)


def _load_all(path: Any) -> TargetSet:
    raw, source = _read(path, "targets.yaml")
    key = (source, hashlib.sha256(raw).hexdigest())
    if key not in _TARGETS_CACHE:
        if len(_TARGETS_CACHE) >= 8:
            _TARGETS_CACHE.clear()
        _TARGETS_CACHE[key] = parse_targets(raw, source=source)
    return _TARGETS_CACHE[key]


def _calibration_view(full: TargetSet) -> TargetSet:
    keep = tuple(r for r in full.rows_ if r.split == "calibration")
    kept_ids = {r.id for r in keep}
    withheld = frozenset(t for t in full.tests if t not in kept_ids)
    return TargetSet(keep, {k: v for k, v in full.tests.items() if k in kept_ids}, full.scopes, full.labels,
                     full.sha256, full.source, "calibration", withheld)


def load_targets(path: Any = None, *, profile: str | None = None, tiers: Collection[str] | None = None,
                 split: Collection[str] | None = None, purpose: str = "validation") -> TargetSet:
    """Load ``data/validation/targets.yaml`` (or ``path``), optionally filtered (see :meth:`TargetSet.select`).

    ``purpose="calibration"`` returns the calibration view (calibration-split rows only). Called from inside
    ``betacell.calibration`` the result is always that view unless the caller is inside
    :func:`holdout_unlocked`; asking there for a split other than ``calibration`` raises
    :class:`HoldoutAccessError`.
    """
    if purpose not in ("validation", "calibration"):
        raise ValueError("purpose must be 'validation' or 'calibration'")
    full = _load_all(path)
    guarded = _guarded()
    if purpose == "calibration" or guarded is not None:
        wanted = None if split is None else {_split(s, "split filter") for s in _as_tuple(split)}
        if wanted is not None and wanted - {"calibration"}:
            who = guarded or "a calibration-purpose load"
            raise HoldoutAccessError(
                f"{who} asked for split {sorted(wanted)}: calibration reads calibration-split rows only (SPEC 9). "
                "The single hold-out run after freezing goes inside `with holdout_unlocked(reason):`.")
        full = _calibration_view(full)
    if profile is None and tiers is None and split is None:
        return full
    return full.select(profile=profile, tiers=tiers, split=split)


def calibration_targets(profile: str | None = None, *, tiers: Collection[str] | None = None,
                        path: Any = None) -> TargetSet:
    """The rows calibration may use (SPEC 9.7): split ``calibration`` only; hold-out ids raise on access."""
    return load_targets(path, profile=profile, tiers=tiers, purpose="calibration")


# ---------------------------------------------------------------------------------------------------------------------
# interactions.yaml
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Partner:
    """One side of a known interaction (SPEC 9.5).

    ``kind``: ``allele`` (``alleles`` are alternatives - any one of them stands for this side), ``background``
    (all ``alleles`` together), ``environment`` (``scenario`` of ``data/environments.toml``) or ``parameter``
    (a registry parameter changed as described in ``change``). ``alleles`` are ``(allele_id, zygosity)`` pairs.
    """

    kind: str
    label: str
    alleles: tuple[tuple[str, str], ...] = ()
    scenario: str = ""
    param: str = ""
    change: str = ""

    @property
    def allele_ids(self) -> tuple[str, ...]:
        return tuple(a for a, _ in self.alleles)


@dataclass(frozen=True)
class Interaction:
    """A known interaction or rescue of SPEC 9.5; its tier, metric and pass range are the rows of the test with
    the same id in ``targets.yaml``. ``sign`` is the expected sign of ``statistic`` (None if the expectation is
    not a sign); ``score_metrics`` name the target rows that score the sign (all must pass); ``mapped`` = both
    sides have a catalog or environment representation."""

    id: str
    name: str
    profile: str
    a: Partner
    b: Partner
    relation: str
    expected: str
    statistic: str
    provenance: Provenance
    phenotype: str = ""
    sign: int | None = None
    score_metrics: tuple[str, ...] = ()
    scenario: str = ""
    mapped: bool = True
    same_as: str = ""
    notes: str = ""

    def allele_pairs(self) -> tuple[frozenset[str], ...]:
        """Allele x allele pairs this interaction stands for (every alternative of ``a`` with every alternative
        of ``b``); empty if a side is an environment, a parameter or a multi-allele background."""
        if self.a.kind != "allele" or self.b.kind != "allele":
            return ()
        return tuple(frozenset((x, y)) for x in self.a.allele_ids for y in self.b.allele_ids if x != y)

    @property
    def allele_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.a.allele_ids + self.b.allele_ids))


def _parse_allele(obj: Any, where: str) -> tuple[str, str]:
    if not isinstance(obj, Mapping) or set(obj) - {"allele", "zygosity"} or "allele" not in obj:
        raise TargetsError(f"{where}: an allele is {{allele: ID, zygosity: het | hom}}")
    zygosity = str(obj.get("zygosity") or "")
    if zygosity not in ("het", "hom"):
        raise TargetsError(f"{where}: zygosity must be het or hom, got {zygosity!r}")
    return str(obj["allele"]), zygosity


def _parse_partner(obj: Any, where: str) -> Partner:
    _check_keys(obj, _PARTNER_KEYS, (), where)
    forms = [k for k in ("allele", "any_of", "all_of", "environment", "param") if k in obj]
    if len(forms) != 1:
        raise TargetsError(f"{where}: give exactly one of allele, any_of, all_of, environment, param")
    form = forms[0]
    label = str(obj.get("label") or "")
    if form == "allele":
        allele = _parse_allele({k: obj[k] for k in ("allele", "zygosity") if k in obj}, where)
        return Partner("allele", label or allele[0], (allele,))
    if form in ("any_of", "all_of"):
        items = obj[form]
        if not isinstance(items, Sequence) or isinstance(items, str) or not items:
            raise TargetsError(f"{where}: {form} must be a non-empty list of alleles")
        alleles = tuple(_parse_allele(item, where) for item in items)
        if not label:
            raise TargetsError(f"{where}: {form} needs a label")
        return Partner("allele" if form == "any_of" else "background", label, alleles)
    if form == "environment":
        return Partner("environment", label or str(obj["environment"]), scenario=str(obj["environment"]))
    param = str(obj["param"])
    return Partner("parameter", label or param, param=param, change=str(obj.get("change") or ""))


def parse_interactions(text: str | bytes, *, source: str = "interactions.yaml") -> tuple[Interaction, ...]:
    """Parse and validate the text of an interactions file; raises :class:`TargetsError`."""
    raw = text.encode("utf-8") if isinstance(text, str) else text
    try:
        doc = yaml.load(raw, Loader=_YAML_LOADER)
    except yaml.YAMLError as err:
        raise TargetsError(f"{source}: invalid YAML: {err}") from None
    _check_keys(doc, _INTERACTION_TOP_KEYS, ("schema", "interactions"), source)
    if doc["schema"] != 1:
        raise TargetsError(f"{source}: unsupported schema {doc['schema']!r}")
    out: list[Interaction] = []
    seen: set[str] = set()
    for i, obj in enumerate(doc["interactions"]):
        where = f"{source} interactions[{i}]"
        _check_keys(obj, _INTERACTION_KEYS, _INTERACTION_REQUIRED, where)
        iid = str(obj["id"])
        where = f"{source} {iid}"
        if not re.match(r"^E\d{2}$", iid) or iid in seen:
            raise TargetsError(f"{where}: interaction ids are unique and look like E01")
        seen.add(iid)
        if obj["profile"] not in PROFILES:
            raise TargetsError(f"{where}: profile must be one of {PROFILES}, got {obj['profile']!r}")
        if obj["relation"] not in RELATIONS:
            raise TargetsError(f"{where}: relation must be one of {RELATIONS}, got {obj['relation']!r}")
        sign = obj.get("sign")
        if sign is not None and sign not in (-1, 1):
            raise TargetsError(f"{where}: sign must be -1, +1 or absent")
        score_metrics = _strings(obj.get("score_metrics"), f"{where} score_metrics")
        if (sign is None) != (not score_metrics):
            raise TargetsError(f"{where}: an expected sign and score_metrics go together")
        out.append(Interaction(
            id=iid, name=str(obj["name"]), profile=obj["profile"], a=_parse_partner(obj["a"], f"{where} a"),
            b=_parse_partner(obj["b"], f"{where} b"), relation=obj["relation"], expected=str(obj["expected"]),
            statistic=str(obj["statistic"]), provenance=_provenance(obj["provenance"], where),
            phenotype=str(obj.get("phenotype") or ""), sign=sign, score_metrics=score_metrics,
            scenario=str(obj.get("scenario") or ""), mapped=bool(obj.get("mapped", True)),
            same_as=str(obj.get("same_as") or ""), notes=str(obj.get("notes") or "")))
    return tuple(out)


_INTERACTIONS_CACHE: dict[tuple[str, str], tuple[Interaction, ...]] = {}      # pure memo keyed by file content


def load_interactions(path: Any = None, *, profile: str | None = None) -> tuple[Interaction, ...]:
    """Known interactions and rescues E01-E16 (``data/validation/interactions.yaml``), optionally of one profile.

    They are evidence the model is scored against and none of them is a calibration target (SPEC 9.7), so
    calibration code is refused (:class:`HoldoutAccessError`) outside :func:`holdout_unlocked`.
    """
    guarded = _guarded()
    if guarded is not None:
        raise HoldoutAccessError(f"{guarded} may not read the known interactions: they are hold-out evidence "
                                 "(SPEC 9.5, 9.7)")
    raw, source = _read(path, "interactions.yaml")
    key = (source, hashlib.sha256(raw).hexdigest())
    if key not in _INTERACTIONS_CACHE:
        if len(_INTERACTIONS_CACHE) >= 8:
            _INTERACTIONS_CACHE.clear()
        _INTERACTIONS_CACHE[key] = parse_interactions(raw, source=source)
    items = _INTERACTIONS_CACHE[key]
    if profile is None:
        return items
    if profile not in PROFILES:
        raise TargetsError(f"profile must be one of {PROFILES}, got {profile!r}")
    return tuple(i for i in items if i.profile == profile)


def known_allele_pairs(profile: str | None = None, *, path: Any = None) -> frozenset[frozenset[str]]:
    """Listed allele x allele interactions as unordered pairs of allele ids (= catalog locus ids): the pairs that
    always enter the ensemble stage of the screen (SPEC 7.3 stage E)."""
    return frozenset(pair for inter in load_interactions(path, profile=profile) for pair in inter.allele_pairs())


# ---------------------------------------------------------------------------------------------------------------------
# protocol registry
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Measurement:
    """A measured metric with a note for the scoreboard (protocols may also return the bare number)."""

    value: float | bool | None
    note: str = ""


@dataclass(frozen=True)
class ProtocolContext:
    """What a protocol receives: the test, the profile, the model of the rows to measure and those rows.

    ``calibrated`` says whether the calibrated overlay is applied (:meth:`registry`); ``options`` are run-level
    settings passed through ``run_validation(options=...)`` (e.g. ``K``, ``dt``).
    """

    test_id: str
    profile: str
    model: str
    targets: tuple[Target, ...]
    calibrated: bool = True
    options: Mapping[str, Any] = field(default_factory=dict)

    @property
    def metrics(self) -> tuple[str, ...]:
        """Metric names the scoreboard wants from this call."""
        return tuple(t.metric for t in self.targets)

    def wants(self, metric: str) -> bool:
        return metric in self.metrics

    def registry(self) -> ParamRegistry:
        """Parameter registry of the profile (with the calibrated overlay if ``calibrated``)."""
        return ParamRegistry.load(self.profile, calibrated=self.calibrated)

    def params(self) -> ParamSet:
        """One-row wild-type :class:`ParamSet` of the profile."""
        return self.registry().defaults()


ProtocolFn = Callable[[ProtocolContext], Mapping[str, Any]]


@dataclass(frozen=True)
class ProtocolSpec:
    """A registered protocol: ``fn(ctx)`` returns ``{metric: value}`` for the rows in ``ctx.targets``."""

    test_id: str
    model: str | None               #: None = every model of the test (called once per model)
    fn: ProtocolFn
    profiles: tuple[str, ...]
    slow: bool                      #: skipped unless ``run_validation(include_slow=True)``

    @property
    def name(self) -> str:
        return f"{self.fn.__module__}.{getattr(self.fn, '__qualname__', repr(self.fn))}"


class ProtocolRegistry:
    """Protocols by (test id, model). ``validation/protocols_*.py`` fill the default instance :data:`PROTOCOLS`
    through :func:`protocol`; tests inject their own instance into ``run_validation(protocols=...)``."""

    def __init__(self) -> None:
        self._specs: dict[tuple[str, str | None], ProtocolSpec] = {}

    def register(self, test_id: str, fn: ProtocolFn, *, model: str | None = None,
                 profiles: Sequence[str] = PROFILES, slow: bool = False) -> ProtocolSpec:
        """Register ``fn`` for ``test_id`` (and ``model``); re-registering the same function is a no-op."""
        if not _ID_RE.match(str(test_id)):
            raise ProtocolError(f"{test_id!r} is not a test id (F02, G12, AUD ...)")
        if model is not None and model not in MODELS:
            raise ProtocolError(f"{test_id}: model must be one of {MODELS} or None, got {model!r}")
        profiles = _as_tuple(profiles)
        if not profiles or set(profiles) - set(PROFILES):
            raise ProtocolError(f"{test_id}: profiles must be among {PROFILES}")
        if not callable(fn):
            raise ProtocolError(f"{test_id}: a protocol is a callable")
        spec = ProtocolSpec(str(test_id), model, fn, profiles, bool(slow))
        old = self._specs.get((spec.test_id, model))
        if old is not None and old.name != spec.name:
            raise ProtocolError(f"{test_id} (model {model}): already registered by {old.name}")
        self._specs[(spec.test_id, model)] = spec
        return spec

    def protocol(self, test_id: str, *, model: str | None = None, profiles: Sequence[str] = PROFILES,
                 slow: bool = False) -> Callable[[ProtocolFn], ProtocolFn]:
        """Decorator form of :meth:`register`; returns the function unchanged."""
        def decorate(fn: ProtocolFn) -> ProtocolFn:
            self.register(test_id, fn, model=model, profiles=profiles, slow=slow)
            return fn
        return decorate

    def find(self, test_id: str, model: str, profile: str | None = None) -> ProtocolSpec | None:
        """Protocol for the rows of ``test_id`` with ``model``: an exact (id, model) registration wins over a
        model-independent one; None if there is none or it does not cover ``profile``."""
        for key in ((test_id, model), (test_id, None)):
            spec = self._specs.get(key)
            if spec is not None and (profile is None or profile == "any" or profile in spec.profiles):
                return spec
        return None

    def specs(self) -> tuple[ProtocolSpec, ...]:
        return tuple(self._specs.values())

    def ids(self) -> tuple[str, ...]:
        """Test ids with at least one protocol."""
        return tuple(dict.fromkeys(k[0] for k in self._specs))

    def unknown(self, targets: TargetSet) -> tuple[str, ...]:
        """Registrations that match no row of ``targets`` (a typo in a test id or model): ``"F99"``, ``"F02/hours"``."""
        known = {(r.id, r.model) for r in targets} | {(r.id, None) for r in targets}
        return tuple(f"{k[0]}/{k[1]}" if k[1] else k[0] for k in self._specs if k not in known)

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, test_id: object) -> bool:
        return any(k[0] == test_id for k in self._specs)


#: Default registry, filled when ``betacell.validation.protocols_*`` are imported.
PROTOCOLS = ProtocolRegistry()


def protocol(test_id: str, *, model: str | None = None, profiles: Sequence[str] = PROFILES, slow: bool = False,
             registry: ProtocolRegistry | None = None) -> Callable[[ProtocolFn], ProtocolFn]:
    """``@protocol("F02", model="R")``: register the decorated function as the protocol of a test (SPEC 8.1).

    The function takes a :class:`ProtocolContext` and returns ``{metric: value}`` with the metric names of the
    test's rows in ``targets.yaml`` (values: number, bool, :class:`Measurement`, or None / NaN for "not
    measured"). ``slow=True`` marks protocols that take minutes (Tier F staircases); the scoreboard skips them
    unless asked. ``registry`` defaults to :data:`PROTOCOLS`.
    """
    return (PROTOCOLS if registry is None else registry).protocol(test_id, model=model, profiles=profiles, slow=slow)
