"""Run configuration (SPEC 8.5): frozen dataclasses, the TOML loader and the config hash.

One TOML file per run with three tables, each optional::

    [run]        # RunConfig: profile, seed, numerics overrides, registry overrides
    [ensemble]   # EnsembleConfig: background ensemble and acceptance filter (SPEC 7.7)
    [screen]     # every other field of ScreenConfig: panel, stages, thresholds (SPEC 7.3-7.8)

Unknown tables or keys raise :class:`ConfigError`. The SHA-256 of the normalised content prefixes the run id.
Fields that only steer execution (``screen.workers``, ``run.out_dir``) are excluded from the hash, so results and
run ids do not depend on worker count or output location.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import tomllib
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .params import PROFILES

__all__ = [
    "ConfigError", "RunConfig", "EnsembleConfig", "ScreenConfig", "STAGES", "KERNELS", "IMMUNE_MODES",
    "ACCEPTANCE_LEVELS",
    "load_config", "config_from_mapping", "config_to_dict", "config_hash", "run_id", "run_dir",
]

#: Screen stages of SPEC 7.3: N nominal singles + pairs, E ensemble, T triples, B beam expansion (order >= 4).
STAGES: tuple[str, ...] = ("N", "E", "T", "B")
#: Evaluation kernels: the real engine or the closed-form toy kernel (``engine/toy.py``).
KERNELS: tuple[str, ...] = ("engine", "toy")
#: When the ``IMM`` ladder is run: "auto" = singles and genotypes with an immune-interface or apoptosis locus (7.2).
IMMUNE_MODES: tuple[str, ...] = ("auto", "all", "none")
#: What the acceptance scoreboard must say before a screen of the model runs (SPEC 9, 8.4.1): "pass" = every hard
#: row judged and passing; "unverified" = explicit override that also accepts hard rows that were not judged (a hard
#: failure still blocks); "any" = explicit override that runs whatever the scoreboard says. The override in force
#: is written to the run manifest.
ACCEPTANCE_LEVELS: tuple[str, ...] = ("pass", "unverified", "any")

_HASH_EXCLUDED = {"run": ("out_dir",), "screen": ("workers",)}


class ConfigError(ValueError):
    """A run configuration has an unknown key or an invalid value."""


@dataclass(frozen=True)
class RunConfig:
    """What defines a model run independently of the screen design."""

    name: str = "run"                       #: label appended to the run id
    profile: str = "human"                  #: "human" or "mouse" (SPEC 3.4)
    seed: int = 0                           #: seed of the run's SeedSequence (``betacell.rng``)
    calibrated: bool = True                 #: apply ``calibrated_<profile>.yaml`` if present
    K: int | None = None                    #: classes; None = stage default (``K_nominal`` / ``K_ensemble``)
    dt: float | None = None                 #: time step, days; None = ``num.dt`` of the profile
    horizon_y: float | None = None          #: horizon, years; None = ``num.horizon_y``
    bisect_rounds: int | None = None        #: None = ``num.bisect_rounds``
    params: tuple[tuple[str, float], ...] = ()   #: registry overrides applied to every row, sorted by name
    out_dir: str = "runs"                   #: parent of ``runs/<run_id>/`` (not hashed)


@dataclass(frozen=True)
class EnsembleConfig:
    """Background ensemble of "virtual individuals" and its acceptance filter (SPEC 7.7)."""

    n_members: int = 64                     #: accepted backgrounds ``N_bg``
    K: int = 3                              #: classes used for the acceptance runs
    max_candidates: int = 2048              #: Sobol candidates tried before giving up
    m11_wt_lo: float = 1.5                  #: accept only ``m11_wt_lo < M11_wt < m11_wt_hi``
    m11_wt_hi: float = 4.0
    hard_tests: tuple[str, ...] = ("F02|F03", "F11", "F15|F16", "O01", "O02", "O03", "S05", "S10")
    #: wild-type hard tests a member must pass; ``"A|B"`` = whichever applies to the profile
    sample_effects: bool = True             #: draw effect sizes (SPEC 6.5); False = median effects in every member
    gsd_scale: float = 1.0                  #: multiplies ln(GSD) of every background prior
    morris_r: int = 20                      #: Morris trajectories of the screening before the first screen
    sobol_top: int = 15                     #: constants kept for ``scipy.stats.sobol_indices``


@dataclass(frozen=True)
class ScreenConfig:
    """A combinatorial screen (SPEC 7). Defaults are the values stated in SPEC 7.3-7.8."""

    run: RunConfig = field(default_factory=RunConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    kernel: str = "engine"                  #: one of :data:`KERNELS`
    panel: str = "core"                     #: panel of ``data/genes/panels.yaml``
    loci: tuple[str, ...] = ()              #: allele ids restricting the panel; empty = the whole panel
    stages: tuple[str, ...] = ("N",)        #: subset of :data:`STAGES`
    max_order: int = 2                      #: highest exhaustive order in stage N
    K_nominal: int = 1                      #: classes in nominal stages (SPEC 7.5)
    K_ensemble: int = 3                     #: classes in the ensemble stage and for hits
    chunk_rows: int | None = None           #: None = ``num.chunk_rows``
    workers: int | None = None              #: None = ``os.cpu_count()`` (not hashed)
    immune: str = "auto"                    #: one of :data:`IMMUNE_MODES`
    require_acceptance: str = "pass"        #: one of :data:`ACCEPTANCE_LEVELS` (the screen gate of SPEC 9)
    parameter_map: bool = False             #: also compute the parameter-space map (SPEC 7.4)
    map_levels: tuple[float, float] = (0.7, 1.4)    #: multipliers of each gene handle in the map
    tau: float = 0.15                       #: noise floor of ``eps_M`` (SPEC 7.6)
    relevance: float = 0.25                 #: relevance floor for robust calls; ``P_syn = P(eps_M < -relevance)``
    f_floor: float = 1.0e-3                 #: floor of functional mass in ``eps_F``
    stage_e_eps: float = 0.1                #: pairs with ``|eps_M|`` above this in stage N go to stage E
    stage_e_random_frac: float = 0.10       #: uniform random share of the remaining pairs sent to stage E
    triple_random_frac: float = 0.02        #: random share of triples evaluated nominally
    beam_width: int = 2000                  #: sets kept per order in the beam expansion
    beam_max_order: int = 6
    p_robust: float = 0.8                   #: robust call: ``P_syn`` or ``P_res`` at least this
    class_agreement: float = 0.8            #: ... and the same ``eps_min`` class in this share of members
    max_censored_frac: float = 0.2          #: ... and at most this share of censored members
    p_fail_single_max: float = 0.1          #: table 1: every locus fails alone in fewer members than this
    p_fail_set_min: float = 0.5             #: table 1: the set fails in at least this share
    n_permutations: int = 200               #: mapping permutations for the false-discovery baseline
    top_hits: int = 50                      #: hits per table sent to confirmation (SPEC 7.8); 0 = no confirmation
    K_confirm: int = 7                      #: classes in the numerical confirmation of hits (SPEC 7.7, 7.8)
    confirm_dt_factor: float = 0.5          #: confirmation step = this times the run's step ("half step")
    confirm_extra_rounds: int = 2           #: additional bisection rounds in the confirmation
    dose_response_points: int = 9           #: points of the single-parameter curve ``M(theta_p)`` (SPEC 6.4)
    overcoupling_frac: float = 0.05         #: banner if more common-variant pairs than this are robust


# ---------------------------------------------------------------------------------------------------------------------
# coercion
# ---------------------------------------------------------------------------------------------------------------------
def _coerce(value: Any, hint: Any, where: str) -> Any:
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        options = typing.get_args(hint)
        if value is None:
            if type(None) in options:
                return None
            raise ConfigError(f"{where}: None is not allowed")
        (inner,) = [o for o in options if o is not type(None)]
        return _coerce(value, inner, where)
    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected true or false, got {value!r}")
        return value
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
        return value
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        return float(value)
    if hint is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a string, got {value!r}")
        return value
    if origin is tuple:
        args = typing.get_args(hint)
        if isinstance(value, Mapping):             # {"slow.K_P" = 3.8} -> (("slow.K_P", 3.8),) sorted by key
            value = sorted(value.items())
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(v, args[0], f"{where}[{i}]") for i, v in enumerate(value))
        if len(value) != len(args):
            raise ConfigError(f"{where}: expected {len(args)} items, got {len(value)}")
        return tuple(_coerce(v, a, f"{where}[{i}]") for i, (v, a) in enumerate(zip(value, args)))
    raise ConfigError(f"{where}: unsupported field type {hint!r}")


def _build(cls: type, table: Mapping[str, Any], where: str, **fixed: Any) -> Any:
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)} - set(fixed)
    extra = set(table) - names
    if extra:
        raise ConfigError(f"[{where}]: unknown keys {sorted(extra)}; known: {sorted(names)}")
    kwargs = {key: _coerce(value, hints[key], f"[{where}] {key}") for key, value in table.items()}
    return cls(**kwargs, **fixed)


def _validate(cfg: ScreenConfig) -> None:
    run, ens = cfg.run, cfg.ensemble
    if run.profile not in PROFILES:
        raise ConfigError(f"[run] profile {run.profile!r} is not one of {PROFILES}")
    if run.seed < 0:
        raise ConfigError("[run] seed must be >= 0")
    if not run.name or any(c in run.name for c in "/\\ \t\n"):
        raise ConfigError("[run] name must be non-empty without blanks or path separators")
    if len({k for k, _ in run.params}) != len(run.params):
        raise ConfigError("[run] params names a parameter twice")
    for label, value in (("[run] K", run.K), ("[run] dt", run.dt), ("[run] horizon_y", run.horizon_y),
                         ("[ensemble] n_members", ens.n_members), ("[ensemble] K", ens.K),
                         ("[screen] K_nominal", cfg.K_nominal), ("[screen] K_ensemble", cfg.K_ensemble),
                         ("[screen] chunk_rows", cfg.chunk_rows), ("[screen] workers", cfg.workers),
                         ("[screen] max_order", cfg.max_order), ("[ensemble] max_candidates", ens.max_candidates),
                         ("[ensemble] morris_r", ens.morris_r), ("[ensemble] sobol_top", ens.sobol_top),
                         ("[screen] K_confirm", cfg.K_confirm), ("[screen] confirm_dt_factor", cfg.confirm_dt_factor),
                         ("[screen] dose_response_points", cfg.dose_response_points)):
        if value is not None and value <= 0:
            raise ConfigError(f"{label} must be positive")
    if (run.bisect_rounds is not None and run.bisect_rounds < 0) or cfg.confirm_extra_rounds < 0 or cfg.top_hits < 0:
        raise ConfigError("[run] bisect_rounds, [screen] confirm_extra_rounds and [screen] top_hits must be >= 0")
    if not ens.m11_wt_lo < ens.m11_wt_hi:
        raise ConfigError("[ensemble] m11_wt_lo must be below m11_wt_hi")
    if cfg.kernel not in KERNELS:
        raise ConfigError(f"[screen] kernel {cfg.kernel!r} is not one of {KERNELS}")
    if cfg.immune not in IMMUNE_MODES:
        raise ConfigError(f"[screen] immune {cfg.immune!r} is not one of {IMMUNE_MODES}")
    if cfg.require_acceptance not in ACCEPTANCE_LEVELS:
        raise ConfigError(f"[screen] require_acceptance {cfg.require_acceptance!r} is not one of {ACCEPTANCE_LEVELS}")
    if not cfg.stages or any(s not in STAGES for s in cfg.stages) or len(set(cfg.stages)) != len(cfg.stages):
        raise ConfigError(f"[screen] stages must be a non-empty subset of {STAGES}")
    for label, value in (("stage_e_random_frac", cfg.stage_e_random_frac),
                         ("triple_random_frac", cfg.triple_random_frac), ("p_robust", cfg.p_robust),
                         ("class_agreement", cfg.class_agreement), ("max_censored_frac", cfg.max_censored_frac),
                         ("p_fail_single_max", cfg.p_fail_single_max), ("p_fail_set_min", cfg.p_fail_set_min),
                         ("overcoupling_frac", cfg.overcoupling_frac)):
        if not 0.0 <= value <= 1.0:
            raise ConfigError(f"[screen] {label} must be in [0, 1]")
    if cfg.tau < 0.0 or cfg.relevance < 0.0 or cfg.f_floor <= 0.0:
        raise ConfigError("[screen] tau and relevance must be >= 0 and f_floor > 0")
    if cfg.beam_max_order < cfg.max_order:
        raise ConfigError("[screen] beam_max_order must be >= max_order")


# ---------------------------------------------------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------------------------------------------------
def config_from_mapping(data: Mapping[str, Any]) -> ScreenConfig:
    """Build and validate a :class:`ScreenConfig` from parsed TOML (tables ``run``, ``ensemble``, ``screen``)."""
    extra = set(data) - {"run", "ensemble", "screen"}
    if extra:
        raise ConfigError(f"unknown tables {sorted(extra)}; known: ['ensemble', 'run', 'screen']")
    for key in ("run", "ensemble", "screen"):
        if not isinstance(data.get(key, {}), Mapping):
            raise ConfigError(f"[{key}] must be a table")
    run = _build(RunConfig, data.get("run", {}), "run")
    run = dataclasses.replace(run, params=tuple(sorted(run.params)))
    ens = _build(EnsembleConfig, data.get("ensemble", {}), "ensemble")
    cfg = _build(ScreenConfig, data.get("screen", {}), "screen", run=run, ensemble=ens)
    _validate(cfg)
    return cfg


def load_config(path: str | Path) -> ScreenConfig:
    """Parse a TOML run config into frozen dataclasses (SPEC 8.5)."""
    with open(path, "rb") as fh:
        try:
            data = tomllib.load(fh)
        except tomllib.TOMLDecodeError as err:
            raise ConfigError(f"{path}: {err}") from None
    return config_from_mapping(data)


def config_to_dict(cfg: ScreenConfig) -> dict[str, dict[str, Any]]:
    """JSON-ready ``{"run": {...}, "ensemble": {...}, "screen": {...}}`` (tuples as lists); the inverse of
    :func:`config_from_mapping` and the ``config`` entry of ``manifest.json``."""
    def plain(value: Any) -> Any:
        if isinstance(value, tuple):
            return [plain(v) for v in value]
        return value

    out: dict[str, dict[str, Any]] = {"run": {}, "ensemble": {}, "screen": {}}
    for f in dataclasses.fields(RunConfig):
        out["run"][f.name] = plain(getattr(cfg.run, f.name))
    for f in dataclasses.fields(EnsembleConfig):
        out["ensemble"][f.name] = plain(getattr(cfg.ensemble, f.name))
    for f in dataclasses.fields(ScreenConfig):
        if f.name not in ("run", "ensemble"):
            out["screen"][f.name] = plain(getattr(cfg, f.name))
    return out


def config_hash(cfg: ScreenConfig) -> str:
    """SHA-256 of the normalised config. ``screen.workers`` and ``run.out_dir`` are not hashed."""
    data = config_to_dict(cfg)
    for table, keys in _HASH_EXCLUDED.items():
        for key in keys:
            data[table].pop(key, None)
    blob = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def run_id(cfg: ScreenConfig) -> str:
    """``<first 12 hex digits of the config hash>-<run name>``."""
    return f"{config_hash(cfg)[:12]}-{cfg.run.name}"


def run_dir(cfg: ScreenConfig) -> Path:
    """``<out_dir>/<run_id>`` (SPEC 7.9); not created here."""
    return Path(cfg.run.out_dir) / run_id(cfg)
