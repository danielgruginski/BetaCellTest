"""Environment schedules, events and the standard scenarios of the organism layer (SPEC 4.5).

Three prescribed knobs act on the model (SPEC 4, coupling table):

* insulin-resistance fold ``S(t) = S_mult * S_target^min(t/ramp, 1)`` - a geometric ramp from 1 that starts at
  t = 0 and reaches ``S_target`` after ``ramp_y`` years;
* lipid load ``FFA(t) = clip(FFA_env + FFA_add, 0, 1)`` with ``FFA_env`` = 0 (mode ``"off"``), ``FFA`` (``"const"``)
  or ``(S - 1)/(S + 2)`` with the current ``S`` (``"obesity"``);
* autoimmune pressure ``E(t) = E_env(t) + E_add`` (also the cytokine level ``cyt``), ``E_env`` constant or a
  piecewise-constant schedule.

The scenario side (``S_target``, ``ramp_y``, ``ffa_mode``, ``FFA``, ``E``, ``E_schedule``, events) lives in an
:class:`~betacell.types.Environment`; the genotype's out-of-cell contributions ``env.S_mult``, ``env.FFA_add``,
``env.E_add`` are gene handles read from the ``ParamSet``. :func:`env_at` combines the two at one time.

Scenarios are data (``data/environments.toml``, owned by the core-contracts unit): :func:`load_scenario` turns a
``days``-mode table into an ``Environment``; ladder scenarios (``DEM``, ``OB``, ``IMM``) are families of
environments, one per level ``knob = 2^level`` (:func:`load_ladder`, :func:`ladder_environment`, :func:`at_level`);
``hours``-mode tables are read by :func:`load_hours_scenario`. Events (cell removal, drug clamps) are snapped to
the time grid by :func:`event_schedule` and applied by :func:`apply_events`.

Time: ``t_days`` in days since t = 0; event and ramp times in years (365-day year).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike

from ..params import ParamRegistry, ParamSet
from ..types import FFA_MODES, EnvNow, Environment, Event, SlowState, load_environments
from ..units import D_PER_Y

__all__ = [
    "LADDER_KNOBS", "Ladder", "HoursScenario",
    "scenario_ids", "load_scenario", "load_ladder", "ladder_levels", "at_level", "ladder_environment",
    "load_hours_scenario", "environment_from_params", "horizon_years",
    "resistance", "env_at", "event_step", "event_schedule", "apply_events", "drug_event",
]

#: Environment fields a ladder may run over (``knob = 2^level``).
LADDER_KNOBS: tuple[str, ...] = ("S_target", "E")

_DAYS_KEYS = frozenset({"profiles", "mode", "use", "S_target", "ramp_y", "ffa_mode", "FFA", "E", "E_schedule",
                        "events", "horizon_y", "ladder", "margin"})
_HOURS_KEYS = frozenset({"profiles", "mode", "use", "glucose_mM", "hours", "FFA", "stimuli"})
_LADDER_KEYS = frozenset({"knob", "log2_lo", "log2_hi", "log2_step"})
_EVENT_DRUG_KINDS = ("set_param", "scale_param")


# ---------------------------------------------------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Ladder:
    """Levels of a ladder scenario (SPEC 5.3): the environment family ``knob = 2^level``."""

    scenario: str               #: scenario id (``"DEM"``, ``"OB"``, ``"IMM"``)
    knob: str                   #: ``"S_target"`` or ``"E"``
    levels: np.ndarray          #: log2 levels, ascending  (L,)
    margins: tuple[str, ...]    #: margin phenotypes read from the ladder (``("M7", "M11")``, ``("M_imm",)`` ...)

    @property
    def values(self) -> np.ndarray:
        """Knob values ``2^level`` ``(L,)``."""
        return np.exp2(self.levels)

    @property
    def lo(self) -> float:
        return float(self.levels[0])

    @property
    def hi(self) -> float:
        return float(self.levels[-1])

    @property
    def step(self) -> float:
        return float(self.levels[1] - self.levels[0])

    def __len__(self) -> int:
        return int(self.levels.shape[0])


@dataclass(frozen=True)
class HoursScenario:
    """An hours-mode (in-vitro) protocol of ``data/environments.toml`` (SPEC 4.3.6, scenarios ``VITRO-*``).

    ``stimuli`` are mappings ``{t_hours, kind, name, value}`` as ``slow.hours.simulate_hours`` accepts them.
    """

    name: str
    glucose_mM: float                           #: medium glucose, mM
    hours: float                                #: protocol length, hours
    FFA: float = 0.0                            #: lipid load during the protocol, in [0, 1]
    stimuli: tuple[Mapping[str, Any], ...] = ()


def _table(scenario_id: str, profile: str, mode: str) -> Mapping[str, Any]:
    """The scenario table after checking id, profile, mode and key names."""
    scenarios = load_environments()["scenario"]
    if scenario_id not in scenarios:
        raise KeyError(f"unknown scenario {scenario_id!r}; known: {sorted(scenarios)}")
    table = scenarios[scenario_id]
    if profile not in table["profiles"]:
        raise ValueError(f"scenario {scenario_id!r} is not defined for profile {profile!r} "
                         f"(profiles: {list(table['profiles'])})")
    if table["mode"] != mode:
        raise ValueError(f"scenario {scenario_id!r} is a {table['mode']!r}-mode scenario, not {mode!r}")
    unknown = set(table) - (_DAYS_KEYS if mode == "days" else _HOURS_KEYS)
    if unknown:
        raise ValueError(f"scenario {scenario_id!r}: unknown keys {sorted(unknown)}")
    return table


def scenario_ids(profile: str | None = None, mode: str | None = None) -> tuple[str, ...]:
    """Scenario ids of ``data/environments.toml`` in file order, optionally only those of a profile and a mode
    (``"days"`` or ``"hours"``)."""
    return tuple(sid for sid, table in load_environments()["scenario"].items()
                 if (profile is None or profile in table["profiles"]) and (mode is None or table["mode"] == mode))


def ladder_levels(lo: float, hi: float, step: float) -> np.ndarray:
    """Levels ``lo, lo + step, ..., hi`` (inclusive) ``(L,)``; ``hi - lo`` must be a multiple of ``step``."""
    if not step > 0.0 or hi < lo:
        raise ValueError(f"bad ladder: lo={lo}, hi={hi}, step={step}")
    count = (hi - lo) / step
    if abs(count - round(count)) > 1e-9:
        raise ValueError(f"ladder range {hi - lo} is not a multiple of the step {step}")
    return lo + step * np.arange(int(round(count)) + 1, dtype=np.float64)


def _ladder(scenario_id: str, table: Mapping[str, Any]) -> Ladder | None:
    spec = table.get("ladder")
    if spec is None:
        return None
    if set(spec) != _LADDER_KEYS:
        raise ValueError(f"scenario {scenario_id!r}: ladder needs exactly the keys {sorted(_LADDER_KEYS)}")
    if spec["knob"] not in LADDER_KNOBS:
        raise ValueError(f"scenario {scenario_id!r}: ladder knob {spec['knob']!r} is not one of {LADDER_KNOBS}")
    levels = ladder_levels(float(spec["log2_lo"]), float(spec["log2_hi"]), float(spec["log2_step"]))
    levels.setflags(write=False)
    margins = tuple(m.strip() for m in str(table.get("margin", "")).split(",") if m.strip())
    return Ladder(scenario=scenario_id, knob=spec["knob"], levels=levels, margins=margins)


def load_ladder(scenario_id: str, profile: str) -> Ladder:
    """The ladder of a ladder scenario (``DEM``, ``OB``: ``log2 S_target``; ``IMM``: ``log2 E``; SPEC 4.5, 5.3)."""
    ladder = _ladder(scenario_id, _table(scenario_id, profile, "days"))
    if ladder is None:
        raise ValueError(f"scenario {scenario_id!r} has no ladder")
    return ladder


def at_level(env: Environment, knob: str, level: ArrayLike) -> Environment:
    """``env`` with ``knob`` (``"S_target"`` or ``"E"``) set to ``2^level``; ``level`` is a scalar or one log2
    level per row."""
    if knob not in LADDER_KNOBS:
        raise ValueError(f"unknown ladder knob {knob!r}; known: {LADDER_KNOBS}")
    values = np.exp2(np.asarray(level, dtype=np.float64).reshape(-1))
    if values.shape[0] not in (1, env.n):
        raise ValueError(f"{values.shape[0]} levels for an environment of {env.n} rows")
    return env.with_changes(**{knob: np.broadcast_to(values, (env.n,))})


def load_scenario(scenario_id: str, profile: str, n: int = 1, *, level: ArrayLike | None = None,
                  registry: ParamRegistry | None = None) -> Environment:
    """Environment of a ``days``-mode scenario of ``data/environments.toml`` for ``n`` trajectories (SPEC 4.5).

    Knobs the scenario does not set take the profile's registry defaults (``env.S_target``, ``env.ramp_y``,
    ``env.FFA``, ``env.E``, ``init.age0``; lipid mode ``"off"``); ``horizon_y`` stays ``None`` (= ``num.horizon_y``
    of the simulated ``ParamSet``) unless the scenario fixes it. ``registry`` defaults to
    ``ParamRegistry.load(profile)``.

    Ladder scenarios (``DEM``, ``OB``, ``IMM``) are families: ``level`` (log2, scalar or ``(n,)``) selects the
    member ``knob = 2^level``. Without ``level`` the ladder knob keeps its neutral default (``S_target = 1`` or
    ``E = 0``): that is the base environment for :func:`at_level` / :func:`ladder_environment`, not a ladder run.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    table = _table(scenario_id, profile, "days")
    reg = ParamRegistry.load(profile) if registry is None else registry
    if reg.profile != profile:
        raise ValueError(f"registry is for profile {reg.profile!r}, scenario asked for {profile!r}")
    ffa_mode = table.get("ffa_mode", FFA_MODES[0])
    env = Environment(
        S_target=np.full(n, float(table.get("S_target", reg["env.S_target"].default))),
        ramp_y=float(table.get("ramp_y", reg["env.ramp_y"].default)),
        ffa_mode=ffa_mode,
        FFA=np.full(n, float(table.get("FFA", reg["env.FFA"].default))),
        E=np.full(n, float(table.get("E", reg["env.E"].default))),
        E_schedule=tuple((float(t), float(v)) for t, v in table.get("E_schedule", ())),
        events=tuple(Event.from_mapping(e) for e in table.get("events", ())),
        age0=reg["init.age0"].default,
        horizon_y=None if "horizon_y" not in table else float(table["horizon_y"]),
        name=scenario_id,
    )
    ladder = _ladder(scenario_id, table)
    if level is not None:
        if ladder is None:
            raise ValueError(f"scenario {scenario_id!r} has no ladder; level does not apply")
        env = at_level(env, ladder.knob, level)
    return env


def ladder_environment(scenario_id: str, profile: str, n: int = 1, *, levels: ArrayLike | None = None,
                       registry: ParamRegistry | None = None) -> Environment:
    """All levels of a ladder scenario for ``n`` parameter rows: an Environment of ``n * L`` rows.

    Row ``i * L + l`` is parameter row ``i`` at level ``l``, i.e. the order of ``ParamSet.repeat(L)``. ``levels``
    defaults to the scenario's ladder (12 levels for ``DEM`` / ``OB``, 7 for ``IMM``).
    """
    ladder = load_ladder(scenario_id, profile)
    lv = ladder.levels if levels is None else np.asarray(levels, dtype=np.float64).reshape(-1)
    base = load_scenario(scenario_id, profile, n * lv.shape[0], registry=registry)
    return at_level(base, ladder.knob, np.tile(lv, n))


def load_hours_scenario(scenario_id: str, profile: str) -> HoursScenario:
    """An ``hours``-mode protocol of ``data/environments.toml`` (``VITRO-*``; SPEC 4.5, 4.3.6)."""
    table = _table(scenario_id, profile, "hours")
    stimuli = []
    for stim in table.get("stimuli", ()):
        unknown = set(stim) - {"t_hours", "kind", "name", "value"}
        if unknown:
            raise ValueError(f"scenario {scenario_id!r}: unknown stimulus keys {sorted(unknown)}")
        stimuli.append(dict(stim))
    return HoursScenario(name=scenario_id, glucose_mM=float(table["glucose_mM"]), hours=float(table["hours"]),
                         FFA=float(table.get("FFA", 0.0)), stimuli=tuple(stimuli))


def environment_from_params(p: ParamSet, **changes: Any) -> Environment:
    """Environment described by the ``env.*`` values of a ``ParamSet`` (one row per row of ``p``), for runs that
    are not a named scenario: ``env.S_target``, ``env.ramp_y``, ``env.ffa_mode`` (code), ``env.FFA``, ``env.E``,
    ``init.age0``. ``changes`` override fields (``events=...``, ``E_schedule=...``, ``horizon_y=...``).
    """
    code = p.scalar("env.ffa_mode")
    if code not in range(len(FFA_MODES)):
        raise ValueError(f"env.ffa_mode = {code} is not a lipid-mode code (0 .. {len(FFA_MODES) - 1})")
    fields: dict[str, Any] = dict(S_target=p["env.S_target"][:, 0], ramp_y=p.scalar("env.ramp_y"),
                                  ffa_mode=FFA_MODES[int(code)], FFA=p["env.FFA"][:, 0], E=p["env.E"][:, 0],
                                  age0=p.scalar("init.age0"))
    fields.update(changes)
    return Environment(**fields)


def horizon_years(env: Environment, p: ParamSet) -> float:
    """Simulated years of a run: the scenario's ``horizon_y`` if it fixes one, else ``num.horizon_y``."""
    return p.scalar("num.horizon_y") if env.horizon_y is None else float(env.horizon_y)


# ---------------------------------------------------------------------------------------------------------------------
# schedules
# ---------------------------------------------------------------------------------------------------------------------
def _column(x: ArrayLike, n: int, label: str) -> np.ndarray:
    """Per-row quantity -> ``(n, 1)`` (rows of length 1 broadcast)."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1, 1)
    if arr.shape[0] not in (1, n):
        raise ValueError(f"{label}: {arr.shape[0]} rows do not broadcast to {n}")
    return np.broadcast_to(arr, (n, 1))


def _rows(env: Environment, p: ParamSet) -> int:
    if env.n != p.n and 1 not in (env.n, p.n):
        raise ValueError(f"Environment has {env.n} rows, ParamSet {p.n}")
    return max(env.n, p.n)


def resistance(env: Environment, t_days: float, p: ParamSet) -> np.ndarray:
    """Insulin-resistance fold ``S(t) = S_mult * S_target^min(t/ramp, 1)``, ``(N, 1)`` (SPEC 4.5).

    Geometric ramp from 1 at t = 0 to ``S_target`` at ``ramp_y`` years, constant afterwards; ``env.S_mult`` is the
    genotype's out-of-cell contribution and applies from t = 0.
    """
    n = _rows(env, p)
    progress = min(float(t_days) / (D_PER_Y * env.ramp_y), 1.0)
    return np.array(_column(p["env.S_mult"], n, "env.S_mult")
                    * np.power(_column(env.S_target, n, "S_target"), progress))


def env_at(env: Environment, t_days: float, p: ParamSet) -> EnvNow:
    """Environment at time ``t_days`` (days since t = 0): ``EnvNow(S, FFA, E)``, each ``(N, 1)`` (SPEC 4.5,
    4.7 step 0).

    ``t_days`` is a scalar (the time grid is the same for every row). ``N`` is the larger of ``env.n`` and
    ``p.n`` (a one-row side broadcasts). ``E`` is also the cytokine level ``cyt``.
    """
    n = _rows(env, p)
    S = resistance(env, t_days, p)
    if env.ffa_mode == "off":
        FFA_env = np.zeros((n, 1))
    elif env.ffa_mode == "const":
        FFA_env = _column(env.FFA, n, "FFA")
    else:                                               # "obesity": lipid load follows the current resistance
        FFA_env = (S - 1.0) / (S + 2.0)
    FFA = np.clip(FFA_env + _column(p["env.FFA_add"], n, "env.FFA_add"), 0.0, 1.0)
    E_env = _column(env.E, n, "E")
    t_years = float(t_days) / D_PER_Y
    for t_start, value in env.E_schedule:               # ascending: the last started segment wins
        if t_years >= t_start:
            E_env = np.full((n, 1), value)
    return EnvNow(S=S, FFA=FFA, E=E_env + _column(p["env.E_add"], n, "env.E_add"))


# ---------------------------------------------------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------------------------------------------------
def event_step(t_years: float, dt: float) -> int:
    """Index of the grid step ``t = i dt`` (days) an event time is snapped to: the nearest step (SPEC 4.7)."""
    if not dt > 0.0:
        raise ValueError("dt must be positive")
    return int(math.floor(float(t_years) * D_PER_Y / dt + 0.5))


def event_schedule(env: Environment | Sequence[Event], dt: float) -> dict[int, tuple[Event, ...]]:
    """Events by grid step: ``{step index: events applied at the start of that step}`` (SPEC 4.7 step 0).

    Events that fall on one step keep the order of their times, then of the list.
    """
    events = env.events if isinstance(env, Environment) else tuple(env)
    out: dict[int, list[Event]] = {}
    for event in sorted(events, key=lambda e: e.t_years):
        out.setdefault(event_step(event.t_years, dt), []).append(event)
    return {step: tuple(evs) for step, evs in sorted(out.items())}


def apply_events(events: Sequence[Event], p: ParamSet, st: SlowState | None = None) -> ParamSet:
    """Apply events to all rows; returns the parameter set to use from now on (SPEC 4.5).

    ``remove_cells``: ``B *= 1 - value`` in every class, in place on ``st`` (cell removal is not death: ``D_cum``
    and ``births`` are untouched, so the bookkeeping identity ``B = B(0) + births - D_cum`` holds only between
    removals). ``set_param`` / ``scale_param``: a new ``ParamSet`` with parameter ``name`` set to / multiplied
    by ``value`` (drug clamps); ``p`` itself is immutable.
    """
    for event in events:
        if event.kind == "remove_cells":
            if st is None:
                raise ValueError("remove_cells needs the slow state")
            st.B *= 1.0 - float(event.value)
        elif event.kind == "set_param":
            p = p.replace({event.name: float(event.value)})
        else:
            p = p.scale({event.name: float(event.value)})
    return p


def drug_event(drug: str, t_years: float = 0.0) -> Event:
    """A drug clamp of ``data/environments.toml`` (``[drug.<name>]``) as an event from ``t_years`` on (SPEC 4.5).

    Sulfonylurea ``fast.gbar_KATP x0.02``, diazoxide ``fast.f_ATP x10``, nifedipine ``fast.g_Ca x0.1``,
    thapsigargin ``fast.serca = 0.02``. Clamp sizes are protocol assumptions (saturating drug), not gene effects.
    Drugs that are not a clamp of a days-mode parameter (``glp1``: incretin state; ``kcl``: Tier F only) raise.
    """
    drugs = load_environments()["drug"]
    if drug not in drugs:
        raise KeyError(f"unknown drug {drug!r}; known: {sorted(drugs)}")
    table = drugs[drug]
    if table["kind"] not in _EVENT_DRUG_KINDS or str(table.get("name", "")).startswith("fastF."):
        raise ValueError(f"drug {drug!r} is not a parameter clamp of the reduced model")
    return Event(t_years=float(t_years), kind=table["kind"], name=table["name"], value=float(table["value"]))
