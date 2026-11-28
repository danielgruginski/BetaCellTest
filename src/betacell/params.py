"""Parameter registry: :class:`ParamSpec`, :class:`ParamRegistry`, :class:`ParamSet` (SPEC 3.2, 3.4, 8.2, 8.4).

Every model constant is registered once in ``data/params/registry.yaml`` under ``fast.``, ``fastF.``, ``slow.``,
``org.``, ``env.``, ``init.`` or ``num.``. Equation code reads parameters only through a :class:`ParamSet`::

    reg = ParamRegistry.load("human")          # registry + profile overlay + calibrated overlay (if present)
    p = reg.defaults()                         # one row
    p["slow.K_P"]                              # float64 array of shape (N, 1), read-only
    q = p.replace({"fast.v_GK": [1.0, 0.7]})   # new ParamSet with N = 2 rows

A :class:`ParamSet` is immutable. Axis 0 is the trajectory axis ``N`` (SPEC 3.3); every parameter broadcasts as
``(N, 1)`` against slow-state arrays ``(N, K)`` and fast outputs ``(2, N, K)``.
"""
from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass
from importlib import resources
from types import MappingProxyType
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np
import yaml

from .provenance import EQUATIONS_VERSION, Provenance, ProvenanceError, default_gsd
from .units import ALLOWED_UNITS

__all__ = [
    "PROFILES", "ROLES", "NAMESPACES", "RegistryError", "ParamSpec", "ParamRegistry", "ParamSet",
    "data_path", "model_version", "param_names_in_source",
]

PROFILES: tuple[str, ...] = ("human", "mouse")
ROLES: tuple[str, ...] = ("constant", "baseline", "gene_handle", "environment", "numeric", "derived")
NAMESPACES: tuple[str, ...] = ("fast", "fastF", "slow", "org", "env", "init", "num")

_NAME_RE = re.compile(r"^(?:%s)\.[A-Za-z][A-Za-z0-9_]*$" % "|".join(NAMESPACES))
_ENTRY_KEYS = frozenset({"name", "default", "unit", "bounds", "bounds_rel", "domain", "role", "ensemble", "gsd",
                         "provenance", "doc"})
_OVERRIDE_KEYS = _ENTRY_KEYS - {"unit", "role"}
_OVERLAY_TOP_KEYS = frozenset({"profile", "description", "overrides"})
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_REGISTRY_CACHE: dict[tuple, "ParamRegistry"] = {}      # pure memo keyed by file contents; see ParamRegistry.load
_REGISTRY_CACHE_MAX = 8


class RegistryError(ValueError):
    """The registry or an overlay violates SPEC 8.2 (unknown key, missing provenance, default outside bounds ...)."""


# ---------------------------------------------------------------------------------------------------------------------
# package data
# ---------------------------------------------------------------------------------------------------------------------
def data_path(*parts: str):
    """Traversable for a file or directory under ``betacell/data`` (``data_path("params", "registry.yaml")``)."""
    return resources.files("betacell").joinpath("data", *parts)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def model_version() -> str:
    """``MODEL_VERSION``: hash of ``EQUATIONS_VERSION`` and of the registry and profile files (SPEC 8.1).

    Calibrated overlays are not part of it; they change parameter values, which every row key already contains.
    """
    h = hashlib.sha256(EQUATIONS_VERSION.encode())
    for fname in ("registry.yaml",) + tuple(f"profile_{p}.yaml" for p in PROFILES):
        h.update(b"\x00" + fname.encode() + b"\x00")
        h.update(data_path("params", fname).read_bytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------------------------------------------------
# ParamSpec
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ParamSpec:
    """One registered parameter, resolved for a profile (SPEC 8.2).

    ``lo``/``hi`` are the hard limits (composition clips to them and sets ``clipped``); ``domain_lo``/``domain_hi``
    the calibrated domain (leaving it sets ``extrapolated``; equal to the hard limits when the registry gives none).
    """

    name: str
    default: float
    unit: str
    lo: float
    hi: float
    role: str
    provenance: Provenance
    domain_lo: float
    domain_hi: float
    ensemble: bool = False
    gsd: float | None = None
    doc: str = ""

    @property
    def bounds(self) -> tuple[float, float]:
        return (self.lo, self.hi)

    @property
    def domain(self) -> tuple[float, float]:
        return (self.domain_lo, self.domain_hi)

    @property
    def fixed(self) -> bool:
        """True if the hard bounds leave no freedom (SPEC tables: "fixed")."""
        return self.lo == self.hi

    @property
    def namespace(self) -> str:
        return self.name.split(".", 1)[0]

    @property
    def short(self) -> str:
        """Name without the namespace prefix (as written in the SPEC equations)."""
        return self.name.split(".", 1)[1]

    @property
    def is_gene_handle(self) -> bool:
        return self.role == "gene_handle"

    @property
    def prior_gsd(self) -> float:
        """Geometric SD of the background prior: the registry override or the tag default (SPEC 7.7)."""
        return float(self.gsd) if self.gsd is not None else default_gsd(self.provenance.tag)


# ---------------------------------------------------------------------------------------------------------------------
# registry construction helpers
# ---------------------------------------------------------------------------------------------------------------------
def _num(value: Any, where: str) -> float:
    """YAML number -> float. Accepts numeric strings (YAML 1.1 reads ``1e9`` as a string)."""
    if isinstance(value, bool) or value is None:
        raise RegistryError(f"{where}: expected a number, got {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
    raise RegistryError(f"{where}: expected a number, got {value!r}")


def _per_profile(value: Any, profile: str, where: str) -> Any:
    """Resolve ``{human: x, mouse: y}`` for ``profile``; anything else is returned unchanged."""
    if isinstance(value, Mapping):
        extra = set(value) - set(PROFILES)
        if extra:
            raise RegistryError(f"{where}: unknown profile keys {sorted(extra)}")
        if profile not in value:
            raise RegistryError(f"{where}: no value for profile {profile!r}")
        return value[profile]
    return value


def _pair(value: Any, where: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise RegistryError(f"{where}: expected [lo, hi], got {value!r}")
    lo, hi = _num(value[0], where), _num(value[1], where)
    if not lo <= hi:
        raise RegistryError(f"{where}: lo {lo} > hi {hi}")
    return lo, hi


def _bounds_rule(rec: Mapping[str, Any], profile: str, where: str) -> tuple | None:
    """Unresolved bounds rule of an entry or override: ("abs", lo, hi) | ("rel", a, b) | ("fixed",) | None."""
    has_abs, has_rel = "bounds" in rec, "bounds_rel" in rec
    if has_abs and has_rel:
        raise RegistryError(f"{where}: give either bounds or bounds_rel, not both")
    if has_abs:
        raw = _per_profile(rec["bounds"], profile, f"{where}: bounds")
        if isinstance(raw, str):
            if raw.strip() != "fixed":
                raise RegistryError(f"{where}: bounds must be [lo, hi] or the word fixed, got {raw!r}")
            return ("fixed",)
        return ("abs",) + _pair(raw, f"{where}: bounds")
    if has_rel:
        a, b = _pair(_per_profile(rec["bounds_rel"], profile, f"{where}: bounds_rel"), f"{where}: bounds_rel")
        return ("rel", a, b)
    return None


def _resolve_bounds(rule: tuple, default: float) -> tuple[float, float]:
    if rule[0] == "fixed":
        return default, default
    if rule[0] == "rel":
        lo, hi = rule[1] * default, rule[2] * default
        return (lo, hi) if lo <= hi else (hi, lo)
    return rule[1], rule[2]


def _parse_overlay(doc: Any, profile: str, where: str) -> list[Mapping[str, Any]]:
    """Validate an overlay document (profile_*.yaml / calibrated_*.yaml) and return its override list."""
    if doc is None:
        return []
    if not isinstance(doc, Mapping):
        raise RegistryError(f"{where}: an overlay must be a mapping with keys {sorted(_OVERLAY_TOP_KEYS)}")
    extra = set(doc) - _OVERLAY_TOP_KEYS
    if extra:
        raise RegistryError(f"{where}: unknown keys {sorted(extra)}")
    if "profile" in doc and doc["profile"] != profile:
        raise RegistryError(f"{where}: overlay is for profile {doc['profile']!r}, not {profile!r}")
    overrides = doc.get("overrides") or []
    if not isinstance(overrides, list):
        raise RegistryError(f"{where}: overrides must be a list")
    return overrides


def _build_specs(entries: Any, profile: str, profile_overrides: Sequence[Mapping[str, Any]],
                 calibrated_overrides: Sequence[Mapping[str, Any]], where: str) -> list[ParamSpec]:
    """Merge registry entries with the two overlays and validate everything (SPEC 8.2)."""
    if profile not in PROFILES:
        raise RegistryError(f"unknown profile {profile!r}; known: {PROFILES}")
    if not isinstance(entries, list) or not entries:
        raise RegistryError(f"{where}: the registry must be a non-empty list of entries")

    recs: dict[str, dict[str, Any]] = {}
    for i, entry in enumerate(entries):
        if not isinstance(entry, Mapping) or "name" not in entry:
            raise RegistryError(f"{where}: entry {i} is not a mapping with a name")
        name = entry["name"]
        ctx = f"{where}: {name}"
        if not isinstance(name, str) or not _NAME_RE.match(name):
            raise RegistryError(f"{ctx}: name must be <namespace>.<identifier> with namespace in {NAMESPACES}")
        if name in recs:
            raise RegistryError(f"{ctx}: registered twice")
        extra = set(entry) - _ENTRY_KEYS
        if extra:
            raise RegistryError(f"{ctx}: unknown keys {sorted(extra)}")
        for key in ("default", "unit", "role"):
            if key not in entry:
                raise RegistryError(f"{ctx}: missing {key}")
        rule = _bounds_rule(entry, profile, ctx)
        if rule is None:
            raise RegistryError(f"{ctx}: missing bounds (give bounds, bounds_rel or `bounds: fixed`)")
        if entry.get("provenance") is None:
            raise RegistryError(f"{ctx}: missing provenance")
        recs[name] = {
            "default": _num(_per_profile(entry["default"], profile, f"{ctx}: default"), f"{ctx}: default"),
            "unit": entry["unit"], "role": entry["role"], "rule": rule, "bounds": None,
            "domain": entry.get("domain"), "ensemble": entry.get("ensemble"), "gsd": entry.get("gsd"),
            "provenance": entry["provenance"], "doc": entry.get("doc", ""),
        }

    def apply(overrides: Sequence[Mapping[str, Any]], label: str, calibrated: bool) -> None:
        seen: set[str] = set()
        for i, ov in enumerate(overrides):
            if not isinstance(ov, Mapping) or "name" not in ov:
                raise RegistryError(f"{label}: override {i} is not a mapping with a name")
            name = ov["name"]
            ctx = f"{label}: {name}"
            if name not in recs:
                raise RegistryError(f"{ctx}: not a registered parameter")
            if name in seen:
                raise RegistryError(f"{ctx}: overridden twice")
            seen.add(name)
            extra = set(ov) - _OVERRIDE_KEYS
            if extra:
                raise RegistryError(f"{ctx}: unknown or non-overridable keys {sorted(extra)}")
            if calibrated and ov.get("provenance") is None:
                raise RegistryError(f"{ctx}: a calibrated value needs a provenance block (tag CAL + test ids)")
            rec = recs[name]
            if "default" in ov:
                rec["default"] = _num(_per_profile(ov["default"], profile, f"{ctx}: default"), f"{ctx}: default")
            rule = _bounds_rule(ov, profile, ctx)
            if rule is not None:
                rec["rule"], rec["bounds"] = rule, None
            for key in ("domain", "ensemble", "gsd", "provenance", "doc"):
                if key in ov:
                    rec[key] = ov[key]

    apply(profile_overrides, f"{where} [profile overlay]", calibrated=False)
    for rec in recs.values():                      # bounds are fixed BEFORE calibration moves a default
        rec["bounds"] = _resolve_bounds(rec["rule"], rec["default"])
    apply(calibrated_overrides, f"{where} [calibrated overlay]", calibrated=True)

    specs: list[ParamSpec] = []
    for name, rec in recs.items():
        ctx = f"{where}: {name}"
        lo, hi = rec["bounds"] if rec["bounds"] is not None else _resolve_bounds(rec["rule"], rec["default"])
        default = rec["default"]
        if not np.isfinite(default):
            raise RegistryError(f"{ctx}: default {default} is not finite")
        if not lo <= default <= hi:
            raise RegistryError(f"{ctx}: default {default} outside bounds [{lo}, {hi}]")
        if rec["unit"] not in ALLOWED_UNITS:
            raise RegistryError(f"{ctx}: unit {rec['unit']!r} is not in the allowed list (units.ALLOWED_UNITS)")
        if rec["role"] not in ROLES:
            raise RegistryError(f"{ctx}: role {rec['role']!r} is not one of {ROLES}")
        try:
            prov = Provenance.from_obj(rec["provenance"], where=ctx)
        except ProvenanceError as err:
            raise RegistryError(str(err)) from None
        if rec["domain"] is None:
            dlo, dhi = lo, hi
        else:
            dlo, dhi = _pair(_per_profile(rec["domain"], profile, f"{ctx}: domain"), f"{ctx}: domain")
            if not (lo <= dlo and dhi <= hi):
                raise RegistryError(f"{ctx}: domain [{dlo}, {dhi}] is not inside the bounds [{lo}, {hi}]")
            if not dlo <= default <= dhi:
                raise RegistryError(f"{ctx}: default {default} outside its calibrated domain [{dlo}, {dhi}]")
        ensemble = rec["ensemble"]
        if ensemble is None:
            ensemble = rec["role"] == "baseline"
        if not isinstance(ensemble, bool):
            raise RegistryError(f"{ctx}: ensemble must be true or false")
        gsd = rec["gsd"]
        if gsd is not None:
            gsd = _num(gsd, f"{ctx}: gsd")
            if gsd < 1.0:
                raise RegistryError(f"{ctx}: gsd {gsd} < 1")
        if rec["role"] == "gene_handle" and lo == hi:
            raise RegistryError(f"{ctx}: a gene handle cannot have fixed bounds")
        if ensemble:
            if lo == hi or default <= 0.0:
                raise RegistryError(f"{ctx}: an ensemble parameter needs a positive default and non-degenerate bounds")
            if gsd is None:
                try:
                    default_gsd(prov.tag)
                except ProvenanceError as err:
                    raise RegistryError(f"{ctx}: {err}") from None
        if not isinstance(rec["doc"], str):
            raise RegistryError(f"{ctx}: doc must be a string")
        specs.append(ParamSpec(name=name, default=default, unit=rec["unit"], lo=lo, hi=hi, role=rec["role"],
                               provenance=prov, domain_lo=dlo, domain_hi=dhi, ensemble=ensemble, gsd=gsd,
                               doc=rec["doc"]))
    return specs


def _frozen(values: Iterable[float]) -> np.ndarray:
    arr = np.array(list(values), dtype=np.float64)
    arr.setflags(write=False)
    return arr


# ---------------------------------------------------------------------------------------------------------------------
# ParamRegistry
# ---------------------------------------------------------------------------------------------------------------------
class ParamRegistry:
    """The registered parameters of one profile, in file order (SPEC 8.2). Immutable.

    Attributes
    ----------
    profile : str
    names : tuple[str, ...]            registry order; the column order of :meth:`ParamSet.to_matrix`
    lo, hi, domain_lo, domain_hi : ndarray (P,)    hard bounds and calibrated domain in registry order (read-only)
    default_vector : ndarray (P,)
    sources : dict[str, str]           SHA-256 of each source file that was merged (for the run manifest)
    calibrated : bool                  True if a calibrated overlay was applied
    sha256 : str                       hash of the resolved content (names, defaults, bounds, roles)
    """

    def __init__(self, specs: Sequence[ParamSpec], profile: str, *, sources: Mapping[str, str] | None = None,
                 calibrated: bool = False) -> None:
        self.profile = profile
        self._specs: dict[str, ParamSpec] = {s.name: s for s in specs}
        if len(self._specs) != len(specs):
            raise RegistryError("duplicate parameter names")
        self.names: tuple[str, ...] = tuple(self._specs)
        self._index: dict[str, int] = {n: i for i, n in enumerate(self.names)}
        self.default_vector = _frozen(s.default for s in specs)
        self.lo = _frozen(s.lo for s in specs)
        self.hi = _frozen(s.hi for s in specs)
        self.domain_lo = _frozen(s.domain_lo for s in specs)
        self.domain_hi = _frozen(s.domain_hi for s in specs)
        self.sources: dict[str, str] = dict(sources or {})
        self.calibrated = calibrated
        h = hashlib.sha256(profile.encode())
        for s in specs:
            h.update(repr((s.name, s.default, s.lo, s.hi, s.domain_lo, s.domain_hi, s.role, s.unit, s.ensemble,
                           s.gsd)).encode())
        self.sha256 = h.hexdigest()
        self._default_cols: dict[str, np.ndarray] = {}
        for s in specs:
            col = np.full((1, 1), s.default, dtype=np.float64)
            col.setflags(write=False)
            self._default_cols[s.name] = col

    # ---- construction
    @classmethod
    def load(cls, profile: str = "human", *, calibrated: bool = True) -> "ParamRegistry":
        """Merge ``registry.yaml``, ``profile_<profile>.yaml`` and, if present and ``calibrated``, the calibrated
        overlay ``calibrated_<profile>.yaml`` (applied last, SPEC 3.4).

        Raises :class:`RegistryError` on unknown keys, missing provenance, defaults outside bounds or a unit that
        is not in the allowed list. Results are memoised on the SHA-256 of the files read, so a calibrated overlay
        written during the session is picked up by the next call.
        """
        if profile not in PROFILES:
            raise RegistryError(f"unknown profile {profile!r}; known: {PROFILES}")
        files = ["registry.yaml", f"profile_{profile}.yaml"]
        if calibrated and data_path("params", f"calibrated_{profile}.yaml").is_file():
            files.append(f"calibrated_{profile}.yaml")
        blobs = {f: data_path("params", f).read_bytes() for f in files}
        sources = {f: _sha256(b) for f, b in blobs.items()}
        key = (profile,) + tuple(sorted(sources.items()))
        cached = _REGISTRY_CACHE.get(key)
        if cached is not None:
            return cached
        docs = {f: yaml.load(b.decode("utf-8"), Loader=_YAML_LOADER) for f, b in blobs.items()}
        prof = _parse_overlay(docs[files[1]], profile, files[1])
        cal = _parse_overlay(docs[files[2]], profile, files[2]) if len(files) == 3 else []
        reg = cls(_build_specs(docs["registry.yaml"], profile, prof, cal, "registry.yaml"), profile,
                  sources=sources, calibrated=len(files) == 3)
        if len(_REGISTRY_CACHE) >= _REGISTRY_CACHE_MAX:
            _REGISTRY_CACHE.pop(next(iter(_REGISTRY_CACHE)))
        _REGISTRY_CACHE[key] = reg
        return reg

    @classmethod
    def from_entries(cls, entries: Sequence[Mapping[str, Any]], profile: str = "human", *,
                     profile_overrides: Sequence[Mapping[str, Any]] = (),
                     calibrated_overrides: Sequence[Mapping[str, Any]] = ()) -> "ParamRegistry":
        """Build a registry from in-memory entries in the YAML schema (tests, tools); same validation as
        :meth:`load`."""
        specs = _build_specs(list(entries), profile, list(profile_overrides), list(calibrated_overrides), "entries")
        return cls(specs, profile, calibrated=bool(calibrated_overrides))

    # ---- lookup
    def __getitem__(self, name: str) -> ParamSpec:
        try:
            return self._specs[name]
        except KeyError:
            raise KeyError(f"unregistered parameter {name!r}") from None

    def __contains__(self, name: object) -> bool:
        return name in self._specs

    def __iter__(self) -> Iterator[ParamSpec]:
        return iter(self._specs.values())

    def __len__(self) -> int:
        return len(self.names)

    def __repr__(self) -> str:
        return f"ParamRegistry(profile={self.profile!r}, n={len(self)}, calibrated={self.calibrated})"

    def index(self, name: str) -> int:
        """Column index of ``name`` in registry order."""
        try:
            return self._index[name]
        except KeyError:
            raise KeyError(f"unregistered parameter {name!r}") from None

    def by_role(self, role: str) -> tuple[str, ...]:
        """Names of the parameters with ``role`` (registry order)."""
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}; known: {ROLES}")
        return tuple(s.name for s in self if s.role == role)

    def gene_handles(self) -> tuple[str, ...]:
        """Names with ``role: gene_handle`` - the only legal targets of catalog effects (SPEC 8.2)."""
        return self.by_role("gene_handle")

    def ensemble_names(self) -> tuple[str, ...]:
        """Names sampled in the background ensemble (SPEC 7.7)."""
        return tuple(s.name for s in self if s.ensemble)

    def namespace(self, prefix: str) -> tuple[str, ...]:
        """Names in one namespace (``"fast"``, ``"slow"`` ...)."""
        return tuple(n for n in self.names if n.split(".", 1)[0] == prefix)

    # ---- parameter sets
    def defaults(self) -> "ParamSet":
        """One-row :class:`ParamSet` of the defaults (reference individual, wild type)."""
        return ParamSet(self, dict(self._default_cols), 1)

    def to_frame(self):
        """pandas DataFrame, one row per parameter (CLI ``betacell params show|provenance``)."""
        import pandas as pd

        rows = [{
            "name": s.name, "default": s.default, "unit": s.unit, "lo": s.lo, "hi": s.hi,
            "domain_lo": s.domain_lo, "domain_hi": s.domain_hi, "role": s.role, "ensemble": s.ensemble,
            "gsd": s.gsd, "tag": s.provenance.tag.value, "ref": s.provenance.ref, "note": s.provenance.note,
            "doc": s.doc,
        } for s in self]
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# ParamSet
# ---------------------------------------------------------------------------------------------------------------------
class ParamSet:
    """Values of all registered parameters for ``N`` trajectories (SPEC 8.4). Immutable.

    ``p[name]`` returns a read-only float64 array of shape ``(N, 1)``. Columns that are equal for all rows are
    stored once, so a set with a few varied parameters over many rows is cheap. Create sets with
    :meth:`ParamRegistry.defaults` and derive new ones with :meth:`replace`, :meth:`scale`, :meth:`tile`,
    :meth:`repeat`, :meth:`take`, :meth:`concat`.

    Bounds are NOT enforced by :meth:`replace` (protocols and tests legitimately leave them, e.g. a drug clamp);
    use :meth:`clip`, :meth:`out_of_bounds` and :meth:`extrapolated` where SPEC 6.4 asks for flags.
    """

    __slots__ = ("_registry", "_cols", "_n", "_views", "_memo")

    def __init__(self, registry: ParamRegistry, columns: dict[str, np.ndarray], n: int) -> None:
        self._registry = registry
        self._cols = columns            # name -> float64 (1, 1) or (n, 1), read-only
        self._n = int(n)
        self._views: dict[str, np.ndarray] = {}
        self._memo: dict[str, Any] = {}

    # ---- pickling (worker processes): drop the caches
    def __getstate__(self):
        return (self._registry, self._cols, self._n)

    def __setstate__(self, state) -> None:
        self._registry, self._cols, self._n = state
        self._views = {}
        self._memo = {}
        for col in self._cols.values():
            col.setflags(write=False)

    # ---- basic access
    @property
    def registry(self) -> ParamRegistry:
        return self._registry

    @property
    def profile(self) -> str:
        return self._registry.profile

    @property
    def n(self) -> int:
        """Number of rows (trajectories) ``N``."""
        return self._n

    @property
    def names(self) -> tuple[str, ...]:
        return self._registry.names

    def __len__(self) -> int:
        return self._n

    def __contains__(self, name: object) -> bool:
        return name in self._cols

    def __getitem__(self, name: str) -> np.ndarray:
        view = self._views.get(name)
        if view is None:
            col = self._cols.get(name)
            if col is None:
                raise KeyError(f"unregistered parameter {name!r}")
            view = np.broadcast_to(col, (self._n, 1))
            self._views[name] = view
        return view

    def __repr__(self) -> str:
        return f"ParamSet(profile={self.profile!r}, n={self._n}, varying={len(self.varying())})"

    @property
    def columns(self) -> Mapping[str, np.ndarray]:
        """Read-only mapping ``name -> stored column`` for hot paths: ``(1, 1)`` for a value shared by all rows,
        ``(N, 1)`` otherwise. Same values as ``p[name]``; a shared column enters numpy arithmetic as a scalar
        operand instead of ``N`` identical values (bitwise the same results, less work)."""
        return MappingProxyType(self._cols)

    def memo(self, key: str, factory: Callable[[], Any]) -> Any:
        """A value derived from this set, computed once: ``factory()`` on first use of ``key``, the stored
        value afterwards. Sound because a ``ParamSet`` is immutable; equation modules use it for quantities
        that depend on parameters only. The memo is not pickled."""
        try:
            return self._memo[key]
        except KeyError:
            value = self._memo[key] = factory()
            return value

    def scalar(self, name: str) -> float:
        """Value of ``name`` as a Python float; raises if it differs between rows (use for ``num.*`` settings)."""
        col = self._cols.get(name)
        if col is None:
            raise KeyError(f"unregistered parameter {name!r}")
        first = float(col[0, 0])
        if col.shape[0] > 1 and not np.all(col == first):
            raise ValueError(f"parameter {name!r} differs between rows; it has no scalar value")
        return first

    def varying(self) -> tuple[str, ...]:
        """Names stored per row (a superset of the names whose values actually differ between rows)."""
        return tuple(n for n, c in self._cols.items() if c.shape[0] > 1)

    def as_dict(self, row: int = 0) -> dict[str, float]:
        """``{name: value}`` of one row."""
        if not -self._n <= row < self._n:
            raise IndexError(f"row {row} out of range for {self._n} rows")
        return {n: float(c[row if c.shape[0] > 1 else 0, 0]) for n, c in self._cols.items()}

    def to_matrix(self, names: Sequence[str] | None = None) -> np.ndarray:
        """Dense float64 array ``(N, len(names))``; default all parameters in registry order."""
        names = self.names if names is None else tuple(names)
        out = np.empty((self._n, len(names)), dtype=np.float64)
        for j, name in enumerate(names):
            out[:, j] = self[name][:, 0]
        return out

    def to_frame(self, names: Sequence[str] | None = None):
        """pandas DataFrame ``(N, len(names))``; default: the varying parameters."""
        import pandas as pd

        names = self.varying() if names is None else tuple(names)
        return pd.DataFrame(self.to_matrix(names), columns=list(names))

    # ---- derivation
    def _coerce(self, values: Mapping[str, Any]) -> tuple[dict[str, np.ndarray], int]:
        new: dict[str, np.ndarray] = {}
        n = self._n
        for name, value in values.items():
            if name not in self._cols:
                raise KeyError(f"unregistered parameter {name!r}")
            arr = np.array(value, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] == 1:
                arr = arr[:, 0]
            if arr.ndim > 1:
                raise ValueError(f"{name}: value must be a scalar, (M,) or (M, 1); got shape {np.shape(value)}")
            arr = arr.reshape(-1, 1)
            if np.isnan(arr).any():
                raise ValueError(f"{name}: NaN is not a parameter value")
            m = arr.shape[0]
            if m != 1:
                if n == 1:
                    n = m
                elif m != n:
                    raise ValueError(f"{name}: {m} values do not broadcast to {n} rows")
            new[name] = arr
        for name, arr in new.items():
            if arr.shape[0] not in (1, n):
                raise ValueError(f"{name}: {arr.shape[0]} values do not broadcast to {n} rows")
            arr.setflags(write=False)
        return new, n

    def replace(self, values: Mapping[str, Any]) -> "ParamSet":
        """New set with ``values`` (``{name: scalar | (M,) | (M, 1)}``) replacing the current ones.

        A one-row set broadcasts to ``M`` rows; otherwise ``M`` must be 1 or ``N``. Unregistered names raise
        ``KeyError``. Bounds are not enforced here.
        """
        new, n = self._coerce(values)
        cols = dict(self._cols)
        cols.update(new)
        return ParamSet(self._registry, cols, n)

    def scale(self, factors: Mapping[str, Any]) -> "ParamSet":
        """New set with each named parameter multiplied by its factor (drug clamps, ``scale_param`` events)."""
        fac, _ = self._coerce(factors)
        return self.replace({name: self._cols[name] * f for name, f in fac.items()})

    def shift(self, deltas: Mapping[str, Any]) -> "ParamSet":
        """New set with each named parameter increased by its delta."""
        dlt, _ = self._coerce(deltas)
        return self.replace({name: self._cols[name] + d for name, d in dlt.items()})

    def _map_rows(self, fn, n_new: int) -> "ParamSet":
        cols = {}
        for name, col in self._cols.items():
            if col.shape[0] > 1:
                col = np.ascontiguousarray(fn(col), dtype=np.float64).reshape(-1, 1)
                col.setflags(write=False)
            cols[name] = col
        return ParamSet(self._registry, cols, n_new)

    def tile(self, n: int) -> "ParamSet":
        """Repeat the whole block ``n`` times (``numpy.tile``): row ``i`` of the result is row ``i % N``."""
        if n < 1:
            raise ValueError("n must be >= 1")
        return self._map_rows(lambda c: np.tile(c, (n, 1)), self._n * n)

    def repeat(self, n: int) -> "ParamSet":
        """Repeat each row ``n`` times consecutively (``numpy.repeat``): row ``i`` of the result is row ``i // n``."""
        if n < 1:
            raise ValueError("n must be >= 1")
        return self._map_rows(lambda c: np.repeat(c, n, axis=0), self._n * n)

    def take(self, idx: Any) -> "ParamSet":
        """Rows selected by an integer array, a boolean mask or a slice (in that order)."""
        rows = np.arange(self._n)[idx]
        rows = np.atleast_1d(rows)
        return self._map_rows(lambda c: c[rows], int(rows.shape[0]))

    @classmethod
    def concat(cls, sets: Sequence["ParamSet"]) -> "ParamSet":
        """Stack the rows of several sets of the same registry."""
        if not sets:
            raise ValueError("nothing to concatenate")
        reg = sets[0]._registry
        for s in sets[1:]:
            if s._registry is not reg and s._registry.sha256 != reg.sha256:
                raise ValueError("cannot concatenate ParamSets of different registries")
        n = sum(s._n for s in sets)
        cols: dict[str, np.ndarray] = {}
        for name in reg.names:
            parts = [s._cols[name] for s in sets]
            first = parts[0][0, 0]
            if all(c.shape[0] == 1 and c[0, 0] == first for c in parts):
                cols[name] = parts[0]
                continue
            col = np.concatenate([np.broadcast_to(c, (s._n, 1)) for c, s in zip(parts, sets)], axis=0)
            col.setflags(write=False)
            cols[name] = col
        return ParamSet(reg, cols, n)

    # ---- bounds and domain (SPEC 6.4)
    def _outside(self, lo: np.ndarray, hi: np.ndarray, names: Sequence[str] | None) -> np.ndarray:
        flag = np.zeros(self._n, dtype=bool)
        index = self._registry._index
        for name in (self.names if names is None else names):
            if name not in self._cols:
                raise KeyError(f"unregistered parameter {name!r}")
            col = self._cols[name]
            j = index[name]
            bad = (col[:, 0] < lo[j]) | (col[:, 0] > hi[j])
            if bad.any():
                flag |= np.broadcast_to(bad, (self._n,))
        return flag

    def out_of_bounds(self, names: Sequence[str] | None = None) -> np.ndarray:
        """Bool ``(N,)``: the row has a parameter outside its hard bounds."""
        return self._outside(self._registry.lo, self._registry.hi, names)

    def extrapolated(self, names: Sequence[str] | None = None) -> np.ndarray:
        """Bool ``(N,)``: the row has a parameter outside its calibrated domain (flag ``extrapolated``, SPEC 6.4)."""
        return self._outside(self._registry.domain_lo, self._registry.domain_hi, names)

    def clip(self, names: Sequence[str] | None = None) -> tuple["ParamSet", np.ndarray]:
        """Clip to the hard bounds. Returns the clipped set and bool ``(N,)`` ``clipped`` (SPEC 6.4)."""
        reg = self._registry
        flag = np.zeros(self._n, dtype=bool)
        new: dict[str, np.ndarray] = {}
        for name in (self.names if names is None else names):
            if name not in self._cols:
                raise KeyError(f"unregistered parameter {name!r}")
            col = self._cols[name]
            j = reg._index[name]
            bad = (col[:, 0] < reg.lo[j]) | (col[:, 0] > reg.hi[j])
            if bad.any():
                flag |= np.broadcast_to(bad, (self._n,))
                new[name] = np.clip(col, reg.lo[j], reg.hi[j])
        return (self.replace(new) if new else self), flag

    # ---- row hashing (SPEC 7.5 deduplication)
    def row_keys(self, *, extra: str = "", chunk: int = 4096) -> np.ndarray:
        """SHA-256 hex key per row: ``sha256(MODEL_VERSION, profile, extra, rounded parameter vector)``.

        The vector is all registered parameters in registry order; a positive value enters as ``ln(value)`` rounded
        to 9 decimals, a non-positive value as the value rounded to 9 decimals, together with the sign mask. Rows
        with equal keys are the same model and may be simulated once. ``extra`` lets the caller add what is not a
        parameter (scenario id, events). A row's key does not depend on the other rows of the set.
        """
        names = self.names
        head = hashlib.sha256("\x1f".join((model_version(), self.profile, extra) + names).encode())
        keys: list[str] = []
        for start in range(0, self._n, chunk):
            stop = min(start + chunk, self._n)
            mat = np.empty((stop - start, len(names)), dtype="<f8")
            for j, name in enumerate(names):
                col = self._cols[name]
                mat[:, j] = col[start:stop, 0] if col.shape[0] > 1 else col[0, 0]
            pos = mat > 0.0
            canon = np.where(pos, np.round(np.log(np.where(pos, mat, 1.0)), 9), np.round(mat, 9)) + 0.0
            canon = np.ascontiguousarray(canon, dtype="<f8")
            mask = np.ascontiguousarray(pos, dtype=np.uint8)
            for i in range(stop - start):
                h = head.copy()
                h.update(mask[i].tobytes())
                h.update(canon[i].tobytes())
                keys.append(h.hexdigest())
        return np.array(keys, dtype="U64")


# ---------------------------------------------------------------------------------------------------------------------
# AST check of test N01
# ---------------------------------------------------------------------------------------------------------------------
_READ_METHODS = frozenset({"scalar", "index", "replace", "scale", "shift"})


def param_names_in_source(source: str) -> set[str]:
    """Parameter names a module reads or writes, found syntactically (test N01).

    Collects string constants shaped like ``<namespace>.<identifier>`` that are used as a subscript
    (``p["slow.K_P"]``), as a dict key (``p.replace({"fast.serca": 0.02})``) or as the first argument of
    ``.scalar`` / ``.index`` / ``.replace`` / ``.scale`` / ``.shift``. Every such name must be registered.
    """
    found: set[str] = set()

    def add(node: ast.AST | None) -> None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and _NAME_RE.match(node.value):
            found.add(node.value)

    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Subscript):
            add(node.slice)
        elif isinstance(node, ast.Dict):
            for key in node.keys:
                add(key)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _READ_METHODS:
            if node.args:
                add(node.args[0])
    return found
