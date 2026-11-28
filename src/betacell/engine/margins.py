"""Safety margins (SPEC 5.3): :func:`critical_margins` and the ladder machinery behind it.

A margin is ``log2`` of the smallest value of an environment knob for which an event occurs before the horizon:
``M7`` / ``M11`` = smallest insulin-resistance fold ``S_target`` on scenario ``DEM`` giving ``dx7`` / ``dx11``;
``M_imm`` = smallest autoimmune pressure ``E`` on scenario ``IMM`` giving ``dx11``.

Algorithm (SPEC 5.3): (1) run all ladder levels of all rows as one batch; (2) per event, the first failing level
gives a bracket one ladder step wide (failing at the lowest level, or at none, censors the margin at that end of
the ladder); (3) ``num.bisect_rounds`` bisection rounds, one trajectory per row and event at the bracket
midpoint; (4) report the midpoint of the final bracket. Failure is assumed monotone in the knob; a non-failing
level above the first failing one sets the flag ``nonmonotone``.

Two implementation points that do not change any result:

* a midpoint asked for by both events of a row (the brackets of ``dx7`` and ``dx11`` often coincide) is
  simulated once;
* for small jobs the whole bisection tree (``2^rounds - 1`` midpoints per bracket) is simulated as ONE batch
  instead of ``rounds`` small ones, because below about a thousand rows the cost of a kernel step hardly depends
  on the batch (Appendix B.2). The bisection then walks the tree; flags are taken only from the trajectories on
  the walked path, so the result is bitwise the one of the sequential search (test N07).

Environment of a row (:func:`scenario_environment`): the scenario table of ``data/environments.toml``, except
that an environment parameter of the row that differs from its registry default (``env.E``, ``env.FFA``,
``env.S_target``, ``env.ffa_mode``, ``init.age0``, and the horizon ``num.horizon_y``) replaces the scenario's value. This is how
environment pseudo-loci (SPEC 6.7, 7.1: lipid mode, a fixed immune pressure) and run-level overrides reach the
margins: as ordinary parameter rows. The ladder's own knob always comes from the ladder.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..organism.environment import Ladder, at_level, horizon_years, load_ladder, load_scenario
from ..params import ParamSet
from ..types import FFA_MODES, Environment, Margin, Reference, Trajectory
from .reference import match_rows
from .simulate import BLOCK_ROWS, simulate

__all__ = ["EVENTS", "LadderResult", "scenario_environment", "scenario_years", "ladder_margins",
           "critical_margins"]

#: Events a ladder can be read for (SPEC 5.2).
EVENTS: tuple[str, ...] = ("dx7", "dx11")

_ROW_KNOBS = (("E", "env.E"), ("FFA", "env.FFA"), ("S_target", "env.S_target"))


@dataclass
class LadderResult:
    """Margins of one ladder scenario for ``n`` rows, with the ladder run they were read from."""

    scenario: str
    ladder: Ladder
    margin: dict[str, np.ndarray]           #: event -> ``log2`` critical knob value (bracket midpoint)  (n,)
    censor: dict[str, np.ndarray]           #: event -> int8: -1 fails at the lowest level, +1 never fails, 0  (n,)
    nonmonotone: dict[str, np.ndarray]      #: event -> bool: a non-failing level above the first failing one  (n,)
    t_event: dict[str, np.ndarray]          #: event -> event time on the ladder, years, NaN = none  (n, L)
    n_fallback: np.ndarray                  #: solver fall-backs over the ladder and the bisection path  (n,)
    invalid: np.ndarray                     #: bool: an invariant failed in one of those trajectories  (n,)
    t_years: np.ndarray                     #: record times of the ladder run  (T,)
    records: dict[str, np.ndarray]          #: name -> record of the ladder run  (T, n, L)

    def level_index(self, level: float) -> int:
        """Index of a ladder level (``log2`` of the knob), e.g. 1.0 = scenario ``STD`` on ``DEM``."""
        hit = np.flatnonzero(np.isclose(self.ladder.levels, level))
        if hit.size != 1:
            raise ValueError(f"scenario {self.scenario!r} has no ladder level {level}")
        return int(hit[0])


# ---------------------------------------------------------------------------------------------------------------------
# environments
# ---------------------------------------------------------------------------------------------------------------------
def scenario_environment(scenario: str, p: ParamSet) -> Environment:
    """Environment of ``scenario`` for the rows of ``p`` (one row per parameter row; see the module docstring).

    Row values of ``env.E``, ``env.FFA``, ``env.S_target`` that differ from the registry default replace the
    scenario's; so do the starting age ``init.age0`` and the lipid mode ``env.ffa_mode``, which must be the same
    for all rows of ``p`` (callers group rows by the lipid mode).
    """
    registry = p.registry
    env = load_scenario(scenario, p.profile, p.n, registry=registry)
    changes: dict[str, object] = {}
    for field, name in _ROW_KNOBS:
        row = p[name][:, 0]
        own = row != registry[name].default
        if own.any():
            changes[field] = np.where(own, row, getattr(env, field))
    age0 = p.scalar("init.age0")
    if age0 != registry["init.age0"].default:
        changes["age0"] = age0
    code = p.scalar("env.ffa_mode")
    if code != registry["env.ffa_mode"].default:
        if code not in range(len(FFA_MODES)):
            raise ValueError(f"env.ffa_mode = {code} is not a lipid-mode code (0 .. {len(FFA_MODES) - 1})")
        changes["ffa_mode"] = FFA_MODES[int(code)]
    return env.with_changes(**changes) if changes else env


def scenario_years(env: Environment, p: ParamSet) -> float:
    """Simulated years: ``num.horizon_y`` of the rows if it was changed from the registry default (a run-level
    override), else the scenario's horizon, else the default."""
    years = p.scalar("num.horizon_y")
    if years != p.registry["num.horizon_y"].default:
        return years
    return horizon_years(env, p)


# ---------------------------------------------------------------------------------------------------------------------
# ladder and bisection
# ---------------------------------------------------------------------------------------------------------------------
def _first_failure(failed: np.ndarray, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bracket of the first failing level per row: ``(lo, hi, censor, nonmonotone)`` from ``failed`` ``(n, L)``."""
    n_levels = levels.shape[0]
    first = np.where(failed.any(axis=1), failed.argmax(axis=1), n_levels)
    above = np.arange(n_levels)[None, :] > first[:, None]
    nonmonotone = (above & ~failed).any(axis=1)
    censor = np.where(first == 0, -1, np.where(first == n_levels, 1, 0)).astype(np.int8)
    lo = levels[np.clip(first - 1, 0, n_levels - 1)]
    hi = levels[np.clip(first, 0, n_levels - 1)]
    return lo, hi, censor, nonmonotone


def _tree_midpoints(lo: np.ndarray, hi: np.ndarray, rounds: int) -> np.ndarray:
    """All midpoints a ``rounds``-deep bisection of the brackets can ask for, ``(m, 2^rounds - 1)``, computed with
    the same expression ``0.5 (lo + hi)`` as the search itself (bitwise equal levels)."""
    los, his, mids = [lo], [hi], []
    for _ in range(rounds):
        next_lo, next_hi = [], []
        for a, b in zip(los, his):
            mid = 0.5 * (a + b)
            mids.append(mid)
            next_lo += [a, mid]
            next_hi += [mid, b]
        los, his = next_lo, next_hi
    return np.stack(mids, axis=1) if mids else np.empty((lo.shape[0], 0))


class _Probe:
    """Runs single ladder points ``(row, level)`` and remembers them, so that no point is simulated twice."""

    def __init__(self, p: ParamSet, ref: Reference, base: Environment, knob: str, years: float, K: int | None):
        self.p, self.ref, self.base, self.knob, self.years, self.K = p, ref, base, knob, years, K
        self.seen: dict[tuple[int, float], tuple[bool, bool, int, bool]] = {}

    def run(self, rows: np.ndarray, levels: np.ndarray) -> None:
        """Simulate the points not seen yet."""
        todo = sorted({(int(r), float(v)) for r, v in zip(rows, levels)} - self.seen.keys())
        if not todo:
            return
        idx = np.array([r for r, _ in todo], dtype=np.int64)
        env = at_level(self.base.take(idx), self.knob, np.array([v for _, v in todo]))
        tr = simulate(self.p.take(idx), env, ref=self.ref.take(idx), years=self.years, K=self.K)
        for j, key in enumerate(todo):
            self.seen[key] = (bool(~np.isnan(tr.t_dx7[j])), bool(~np.isnan(tr.t_dx11[j])),
                              int(tr.flags["n_fallback"][j]), bool(tr.flags["invalid"][j]))


def _ladder_group(p: ParamSet, ref: Reference, scenario: str, events: tuple[str, ...], rounds: int,
                  K: int | None, record: tuple[str, ...]) -> LadderResult:
    """:func:`ladder_margins` for rows that share one lipid mode."""
    n = p.n
    ladder = load_ladder(scenario, p.profile)
    levels = np.array(ladder.levels)
    n_levels = levels.shape[0]
    base = scenario_environment(scenario, p)
    years = scenario_years(base, p)

    # (1) all ladder levels of all rows as one batch; row i * L + l is row i at level l
    env = at_level(base.repeat(n_levels), ladder.knob, np.tile(levels, n))
    tr: Trajectory = simulate(p.repeat(n_levels), env, ref=ref.repeat(n_levels), years=years, K=K, record=record)
    t_event = {"dx7": tr.t_dx7.reshape(n, n_levels), "dx11": tr.t_dx11.reshape(n, n_levels)}
    n_fallback = tr.flags["n_fallback"].reshape(n, n_levels).sum(axis=1)
    invalid = tr.flags["invalid"].reshape(n, n_levels).any(axis=1)

    # (2) first failing level per event
    lo, hi, censor, nonmonotone = {}, {}, {}, {}
    for event in events:
        lo[event], hi[event], censor[event], nonmonotone[event] = _first_failure(~np.isnan(t_event[event]), levels)

    # (3) bisection; small jobs simulate the whole tree of midpoints in one batch
    probe = _Probe(p, ref, base, ladder.knob, years, K)
    column = {"dx7": 0, "dx11": 1}
    if rounds > 0:
        open_rows = {event: np.flatnonzero(censor[event] == 0) for event in events}
        tree_points = sum(rows.shape[0] for rows in open_rows.values()) * (2 ** rounds - 1)
        if 0 < tree_points <= BLOCK_ROWS:
            for event, rows in open_rows.items():
                mids = _tree_midpoints(lo[event][rows], hi[event][rows], rounds)
                probe.run(np.repeat(rows, mids.shape[1]), mids.ravel())
        for _ in range(rounds):
            asked: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for event, rows in open_rows.items():
                asked[event] = (rows, 0.5 * (lo[event][rows] + hi[event][rows]))
            probe.run(np.concatenate([rows for rows, _ in asked.values()]),
                      np.concatenate([mids for _, mids in asked.values()]))
            walked = {(int(r), float(v)) for rows, mids in asked.values() for r, v in zip(rows, mids)}
            for row, level in sorted(walked):
                n_fallback[row] += probe.seen[(row, level)][2]
                invalid[row] |= probe.seen[(row, level)][3]
            for event, (rows, mids) in asked.items():
                failed = np.array([probe.seen[(int(r), float(v))][column[event]] for r, v in zip(rows, mids)],
                                  dtype=bool)
                hi[event][rows] = np.where(failed, mids, hi[event][rows])
                lo[event][rows] = np.where(failed, lo[event][rows], mids)

    # (4) bracket midpoint; a censored margin sits at its end of the ladder
    margin = {}
    for event in events:
        mid = 0.5 * (lo[event] + hi[event])
        margin[event] = np.where(censor[event] == 0, mid, np.where(censor[event] < 0, levels[0], levels[-1]))
    records = {name: values.reshape((values.shape[0], n, n_levels) + values.shape[2:])
               for name, values in tr.records.items()}
    return LadderResult(scenario=scenario, ladder=ladder, margin=margin, censor=censor, nonmonotone=nonmonotone,
                        t_event=t_event, n_fallback=n_fallback, invalid=invalid, t_years=tr.t_years, records=records)


def _scatter(parts: Sequence[tuple[np.ndarray, LadderResult]], n: int) -> LadderResult:
    """Put the results of row groups back in the row order of the batch."""
    first = parts[0][1]

    def rows_first(get):
        out = None
        for rows, part in parts:
            values = get(part)
            if out is None:
                out = np.empty((n,) + values.shape[1:], dtype=values.dtype)
            out[rows] = values
        return out

    def records(name):
        out = None
        for rows, part in parts:
            values = part.records[name]
            if out is None:
                out = np.empty((values.shape[0], n) + values.shape[2:], dtype=values.dtype)
            out[:, rows] = values
        return out

    events = tuple(first.margin)
    return LadderResult(
        scenario=first.scenario, ladder=first.ladder,
        margin={e: rows_first(lambda part, e=e: part.margin[e]) for e in events},
        censor={e: rows_first(lambda part, e=e: part.censor[e]) for e in events},
        nonmonotone={e: rows_first(lambda part, e=e: part.nonmonotone[e]) for e in events},
        t_event={e: rows_first(lambda part, e=e: part.t_event[e]) for e in first.t_event},
        n_fallback=rows_first(lambda part: part.n_fallback), invalid=rows_first(lambda part: part.invalid),
        t_years=first.t_years, records={name: records(name) for name in first.records})


def ladder_margins(p: ParamSet, ref: Reference, scenario: str = "DEM", *, events: Sequence[str] = EVENTS,
                   rounds: int | None = None, K: int | None = None, record: Sequence[str] = ()) -> LadderResult:
    """Margins of the rows of ``p`` on a ladder scenario, with the ladder run itself (SPEC 5.3).

    Parameters
    ----------
    p : composed parameters, ``n`` rows.
    ref : reference constants of the members (``n`` rows or one row).
    scenario : a ladder scenario of ``data/environments.toml`` defined for the profile of ``p`` (``DEM``, ``OB``:
        ``log2 S_target``; ``IMM``: ``log2 E``).
    events : which of ``"dx7"``, ``"dx11"`` to bracket and bisect.
    rounds : bisection rounds; default ``num.bisect_rounds``. 0 reports the midpoint of the ladder bracket.
    K : class count; default that of ``ref``.
    record : record names kept from the ladder run (``LadderResult.records``, ``(T, n, L)``), e.g. to read the
        level ``log2 S = 1`` of ``DEM`` as scenario ``STD``.
    """
    events = tuple(events)
    unknown = set(events) - set(EVENTS)
    if unknown or not events:
        raise ValueError(f"events must be a non-empty subset of {EVENTS}, got {events}")
    n = p.n
    ref = match_rows(ref, n)
    rounds = int(p.scalar("num.bisect_rounds")) if rounds is None else int(rounds)
    if rounds < 0:
        raise ValueError("rounds must be >= 0")
    record = tuple(record)
    mode = p["env.ffa_mode"][:, 0]
    codes = np.unique(mode)
    if codes.shape[0] == 1:
        return _ladder_group(p, ref, scenario, events, rounds, K, record)
    parts = []
    for code in codes:                                      # rows of one lipid mode share an Environment
        rows = np.flatnonzero(mode == code)
        parts.append((rows, _ladder_group(p.take(rows), ref.take(rows), scenario, events, rounds, K, record)))
    return _scatter(parts, n)


def critical_margins(p: ParamSet, ref: Reference, *, scenario: str = "DEM", rounds: int | None = None,
                     K: int | None = None) -> Margin:
    """Safety margins ``M7`` and ``M11`` of every row of ``p`` on a ladder scenario (SPEC 5.3, 8.4).

    ``M7`` / ``M11`` = ``log2`` of the smallest ladder knob (``S_target`` on ``DEM`` / ``OB``) for which ``dx7`` /
    ``dx11`` occurs before the horizon: the midpoint of a bracket of width ``ladder step / 2^rounds`` (0.03 at the
    defaults). ``c7`` / ``c11``: -1 = the row fails already at the lowest level (margin reported at that level,
    meaning "at most"), +1 = it does not fail at the highest (reported there, "at least"). ``nonmonotone``: some
    level above the first failing one did not fail, for either event. ``rounds`` defaults to
    ``num.bisect_rounds``, ``K`` to the class count of ``ref``.

    The wild type of the human profile has ``M7 = M11 = 2.23`` (K = 1) and ``2.17`` (K = 3) (Appendix B.4).
    """
    res = ladder_margins(p, ref, scenario, events=EVENTS, rounds=rounds, K=K)
    return Margin(M7=res.margin["dx7"], c7=res.censor["dx7"], M11=res.margin["dx11"], c11=res.censor["dx11"],
                  nonmonotone=res.nonmonotone["dx7"] | res.nonmonotone["dx11"])
