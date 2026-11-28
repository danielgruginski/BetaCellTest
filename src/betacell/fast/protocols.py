"""Tier F stimulation protocols (SPEC 4.2, 4.5): glucose time courses and parameter clamps.

A :class:`Protocol` is a sequence of :class:`Segment` objects. Each segment holds glucose constant for a number of
minutes and may carry parameter clamps (:class:`Clamp`: a ``set_param`` or ``scale_param`` on one Tier F
parameter), which is how drugs are represented (SPEC 4.5: saturating-drug clamps are protocol assumptions, not gene
effects). Protocols are plain immutable data; ``fast/iom17.py: simulate_tier_f`` integrates them.

Builders (durations default to the registry values ``num.tierF_*``):

* :func:`constant`  - one glucose level from the file's initial conditions.
* :func:`step`      - equilibration at one level, then a step to another (the Appendix B "level" protocol is
  ``step(3, G, p)``: 60 min at 3 mM, 80 min at ``G``, last 30 min averaged).
* :func:`staircase` - equilibration, then consecutive levels (the hit audit of SPEC 7.8: 3..13 mM).
* :func:`drug_clamp`, :func:`with_drug` - the Tier F twins of the drug clamps in ``data/environments.toml``.

Tier F has no steady state above ``num.tierF_G_steady_max`` (13 mM; F6P grows without bound, SPEC 4.2 point 3):
:func:`staircase` refuses higher levels unless told otherwise and :func:`step` shortens the default duration after a
step above that level to ``num.tierF_step_max_min`` (40 min).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

from ..params import ParamSet
from ..types import load_environments

__all__ = ["CLAMP_KINDS", "BASAL_GLUCOSE_MM", "Clamp", "Segment", "Protocol", "constant", "step", "staircase",
           "drug_clamp", "with_drug"]

#: Clamp kinds understood by Tier F (the parameter kinds of ``types.EVENT_KINDS``).
CLAMP_KINDS: tuple[str, ...] = ("set_param", "scale_param")

#: Glucose of the equilibration segment, mM (SPEC 4.2: "equilibrate 60 simulated minutes at 3 mM"). A protocol
#: setting, not a model constant; every builder takes it as an argument.
BASAL_GLUCOSE_MM: float = 3.0

_TIME_EPS_MIN = 1e-9   # two protocol times closer than this are the same time


@dataclass(frozen=True)
class Clamp:
    """One parameter clamp: ``set_param`` (parameter = value) or ``scale_param`` (parameter *= value).

    ``name`` is a registry name; Tier F clamps act on ``fastF.*`` (or on the ``fast.*`` constants of the optional
    transport front end).
    """

    kind: str
    name: str
    value: float

    def __post_init__(self) -> None:
        if self.kind not in CLAMP_KINDS:
            raise ValueError(f"clamp kind must be one of {CLAMP_KINDS}, got {self.kind!r}")
        if not isinstance(self.name, str) or "." not in self.name:
            raise ValueError(f"clamp name must be a registry name such as 'fastF.g_Ca', got {self.name!r}")
        value = float(self.value)
        if not math.isfinite(value):
            raise ValueError(f"clamp on {self.name}: value must be finite, got {self.value!r}")
        object.__setattr__(self, "value", value)

    @classmethod
    def from_mapping(cls, table: Mapping[str, Any]) -> "Clamp":
        """Clamp from a ``{kind, name, value}`` table (the ``tierF`` entries of ``data/environments.toml``)."""
        unknown = set(table) - {"kind", "name", "value"}
        if unknown:
            raise ValueError(f"unknown clamp keys {sorted(unknown)}")
        return cls(kind=table["kind"], name=table["name"], value=table["value"])


@dataclass(frozen=True)
class Segment:
    """Constant glucose (mM) for ``minutes`` with optional parameter clamps."""

    minutes: float
    glucose_mM: float
    clamps: tuple[Clamp, ...] = ()
    label: str = ""

    def __post_init__(self) -> None:
        minutes, glucose = float(self.minutes), float(self.glucose_mM)
        if not (math.isfinite(minutes) and minutes > 0.0):
            raise ValueError(f"segment duration must be positive and finite, got {self.minutes!r} min")
        if not (math.isfinite(glucose) and glucose >= 0.0):
            raise ValueError(f"segment glucose must be non-negative and finite, got {self.glucose_mM!r} mM")
        clamps = tuple(self.clamps)
        if not all(isinstance(c, Clamp) for c in clamps):
            raise TypeError("segment clamps must be Clamp objects")
        object.__setattr__(self, "minutes", minutes)
        object.__setattr__(self, "glucose_mM", glucose)
        object.__setattr__(self, "clamps", clamps)


@dataclass(frozen=True)
class Protocol:
    """Piecewise-constant glucose protocol for one Tier F cell.

    ``y0`` is the initial state (17 values in the order of ``iom17.STATE_NAMES``); ``None`` means the initial
    conditions of the author file (``fastF.ic_*``). Times are minutes from the start of the protocol.
    """

    segments: tuple[Segment, ...]
    name: str = ""
    y0: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        segments = tuple(self.segments)
        if not segments:
            raise ValueError("a protocol needs at least one segment")
        if not all(isinstance(s, Segment) for s in segments):
            raise TypeError("protocol segments must be Segment objects")
        object.__setattr__(self, "segments", segments)
        if self.y0 is not None:
            y0 = tuple(float(v) for v in self.y0)
            if not all(math.isfinite(v) for v in y0):
                raise ValueError("protocol y0 must be finite")
            object.__setattr__(self, "y0", y0)

    # ---- time axis
    @property
    def total_min(self) -> float:
        """Total duration, minutes."""
        return self.boundaries_min[-1]

    @property
    def boundaries_min(self) -> tuple[float, ...]:
        """Segment boundaries ``(S + 1,)`` in minutes, starting at 0."""
        out = [0.0]
        for seg in self.segments:
            out.append(out[-1] + seg.minutes)
        return tuple(out)

    def window(self, segment: int = -1, last_min: float | None = None) -> tuple[float, float]:
        """Time window ``(from, to)`` in minutes covering the last ``last_min`` minutes of one segment.

        ``last_min = None`` returns the whole segment. This is the ``window_min`` argument of ``summarize``.
        """
        bounds = self.boundaries_min
        index = range(len(self.segments))[segment]
        t0, t1 = bounds[index], bounds[index + 1]
        if last_min is None:
            return t0, t1
        if not 0.0 < last_min <= t1 - t0 + _TIME_EPS_MIN:
            raise ValueError(f"last_min = {last_min} does not fit into a segment of {t1 - t0:g} min")
        return max(t1 - float(last_min), t0), t1

    def windows(self, last_min: float | None = None) -> tuple[tuple[float, float], ...]:
        """:meth:`window` of every segment."""
        return tuple(self.window(i, last_min) for i in range(len(self.segments)))

    def glucose_at(self, t_min: float) -> float:
        """Glucose (mM) at protocol time ``t_min`` (a boundary belongs to the segment that starts there)."""
        bounds = self.boundaries_min
        if not 0.0 <= t_min <= bounds[-1]:
            raise ValueError(f"t = {t_min} min is outside the protocol (0..{bounds[-1]:g} min)")
        for seg, t1 in zip(self.segments, bounds[1:]):
            if t_min < t1:
                return seg.glucose_mM
        return self.segments[-1].glucose_mM

    # ---- derivation (all return new protocols)
    def with_y0(self, y0: Sequence[float] | None) -> "Protocol":
        """Same protocol started from ``y0`` (e.g. the final state of an equilibration run)."""
        return replace(self, y0=None if y0 is None else tuple(float(v) for v in y0))

    def then(self, minutes: float, glucose_mM: float, clamps: Sequence[Clamp] = (), label: str = "") -> "Protocol":
        """Protocol extended by one segment."""
        return replace(self, segments=self.segments + (Segment(minutes, glucose_mM, tuple(clamps), label),))

    def with_clamp(self, clamp: Clamp, *, from_min: float = 0.0, to_min: float | None = None) -> "Protocol":
        """Protocol with ``clamp`` active from ``from_min`` to ``to_min`` (default: to the end).

        Segments are split at the two times where necessary; clamps already present stay and are applied first.
        """
        total = self.total_min
        to_min = total if to_min is None else float(to_min)
        from_min = float(from_min)
        if not 0.0 <= from_min < to_min <= total + _TIME_EPS_MIN:
            raise ValueError(f"clamp window ({from_min}, {to_min}) min must lie inside the protocol (0..{total:g})")
        out: list[Segment] = []
        t0 = 0.0
        for seg in self.segments:
            t1 = t0 + seg.minutes
            cuts = [t0] + [t for t in (from_min, to_min) if t0 + _TIME_EPS_MIN < t < t1 - _TIME_EPS_MIN] + [t1]
            for a, b in zip(cuts[:-1], cuts[1:]):
                inside = a >= from_min - _TIME_EPS_MIN and b <= to_min + _TIME_EPS_MIN
                out.append(replace(seg, minutes=b - a, clamps=seg.clamps + ((clamp,) if inside else ())))
            t0 = t1
        return replace(self, segments=tuple(out))


# ---------------------------------------------------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------------------------------------------------
def _minutes(value: float | None, p: ParamSet, name: str) -> float:
    return p.scalar(name) if value is None else float(value)


def constant(glucose_mM: float, minutes: float, *, clamps: Sequence[Clamp] = (), name: str = "") -> Protocol:
    """One segment at ``glucose_mM`` from the file's initial conditions (F01: 30 min at 1-3 mM)."""
    return Protocol((Segment(minutes, glucose_mM, tuple(clamps)),), name=name or f"constant {glucose_mM:g} mM")


def step(glucose_from_mM: float, glucose_to_mM: float, p: ParamSet, *, pre_min: float | None = None,
         post_min: float | None = None, name: str = "") -> Protocol:
    """Equilibrate at ``glucose_from_mM`` for ``pre_min``, then hold ``glucose_to_mM`` for ``post_min``.

    Defaults (SPEC 4.2): ``pre_min = num.tierF_equil_min`` (60); ``post_min = num.tierF_level_min`` (80), or
    ``num.tierF_step_max_min`` (40) when the step goes above ``num.tierF_G_steady_max`` (13 mM), where F6P has no
    steady state (F17, F20, F25). Pass ``post_min`` explicitly to override (the regression table of 4.2 uses 80 min
    at every level).
    """
    pre = _minutes(pre_min, p, "num.tierF_equil_min")
    if post_min is None:
        above = float(glucose_to_mM) > p.scalar("num.tierF_G_steady_max")
        post = p.scalar("num.tierF_step_max_min") if above else p.scalar("num.tierF_level_min")
    else:
        post = float(post_min)
    segments = (Segment(pre, glucose_from_mM, label="pre"), Segment(post, glucose_to_mM, label="post"))
    return Protocol(segments, name=name or f"step {glucose_from_mM:g} -> {glucose_to_mM:g} mM")


def staircase(levels_mM: Sequence[float], p: ParamSet, *, level_min: float | None = None,
              equil_min: float | None = None, basal_mM: float = BASAL_GLUCOSE_MM,
              allow_unsteady: bool = False, name: str = "") -> Protocol:
    """Equilibrate at ``basal_mM``, then visit ``levels_mM`` consecutively, ``level_min`` minutes each.

    Defaults: ``equil_min = num.tierF_equil_min`` (60), ``level_min = num.tierF_level_min`` (80). The audit
    staircase of SPEC 7.8 is ``staircase(range(3, 14), p)``. Levels above ``num.tierF_G_steady_max`` raise unless
    ``allow_unsteady`` is set: the state carried into later levels would hold an F6P that grew without bound.
    """
    levels = [float(g) for g in levels_mM]
    if not levels:
        raise ValueError("staircase needs at least one glucose level")
    g_max = p.scalar("num.tierF_G_steady_max")
    if not allow_unsteady and max(levels) > g_max:
        raise ValueError(f"Tier F has no steady state above {g_max:g} mM (SPEC 4.2 point 3); "
                         "pass allow_unsteady=True to build this staircase anyway")
    minutes = _minutes(level_min, p, "num.tierF_level_min")
    equil = _minutes(equil_min, p, "num.tierF_equil_min")
    segments = [Segment(equil, basal_mM, label="equilibration")] if equil > 0.0 else []
    segments += [Segment(minutes, g, label=f"{g:g} mM") for g in levels]
    return Protocol(tuple(segments), name=name or f"staircase {levels[0]:g}..{levels[-1]:g} mM")


# ---------------------------------------------------------------------------------------------------------------------
# drug clamps (SPEC 4.5)
# ---------------------------------------------------------------------------------------------------------------------
def drug_clamp(drug: str) -> Clamp:
    """Tier F clamp of a named drug, read from the ``[drug.<name>]`` tables of ``data/environments.toml``.

    sulfonylurea: ``gbar_KATP`` x0.02; diazoxide: ``k_tt`` x10; nifedipine: ``g_Ca`` x0.1; thapsigargin:
    ``nu_SERCA`` x0.02; kcl: ``K_o`` = 30 mM. Drugs without a Tier F twin (GLP-1: Tier F has no incretin input)
    raise ``ValueError``.
    """
    drugs = load_environments()["drug"]
    if drug not in drugs:
        raise ValueError(f"unknown drug {drug!r}; known: {sorted(drugs)}")
    twin = drugs[drug].get("tierF")
    if twin is None:
        raise ValueError(f"drug {drug!r} has no Tier F clamp")
    return Clamp.from_mapping(twin)


def with_drug(protocol: Protocol, drug: str, *, from_min: float = 0.0, to_min: float | None = None) -> Protocol:
    """``protocol`` with the Tier F clamp of ``drug`` applied from ``from_min`` to ``to_min`` (default: the end)."""
    return protocol.with_clamp(drug_clamp(drug), from_min=from_min, to_min=to_min)
