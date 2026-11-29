"""Protocols of the organism-layer acceptance tests O01-O09 (SPEC 9.3) and the engine context shared by all
``days``-mode protocols (``protocols_slow``, ``protocols_gene``).

Shared context
--------------
:func:`model` gives the wild type of the scoreboard's profile with its reference constants and the gene catalog
(:class:`Model`); :func:`run_panel` simulates a list of :class:`Individual` rows (parameters + fixed
environment) as ONE batch, because a single 40-year trajectory costs seconds alone and milliseconds in a batch
(Appendix B.2). Results that several tests read (the organism panel here, the genotype panel and the margin batch
in ``protocols_gene``) are kept per :class:`Model` for the life of the process: a pure memo keyed by profile,
calibration setting, class count and model version.

Numerics of the scoreboard: ``K = options["K"]`` classes (default 1: the statuses of Appendix B.3 are K = 1),
the registry's step (5 days human, 0.5 day mouse) and horizon (40 years, 1 year). Human records are kept every
73 days (0.2 y), mouse records every 3.5 days; a value "at t" is linearly interpolated between records.

Ensemble rows (O04 ensemble fractions here; G14, G30 in ``protocols_gene``) need the accepted background ensemble
of SPEC 7.7, which is built by unit U10: they are measured when a run passes it as ``options["ensemble"]`` (an
object with ``params``, ``ref``, ``accepted``, as returned by ``screen.ensemble.build_ensemble``) and are reported
as not measured otherwise.

Mouse margins. The SPEC defines the demand ladder for the human profile only (``DEM``), and no prototype computed
a mouse margin. The mouse rows that name one (G02, E01, E09) are measured with :func:`ladder_margins_by_simulation`:
the ladder levels and bisection rounds of ``DEM`` applied to the row's own mouse scenario (0.1-year ramp, 1-year
horizon, mouse event thresholds). That definition is ``ASSUMED``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from ..engine.kernel import init_state, step
from ..engine.margins import critical_margins
from ..engine.reference import calibrate_reference
from ..engine.simulate import simulate
from ..genes.catalog import Catalog, load_catalog
from ..genes.compose import compose
from ..organism.environment import env_at, load_scenario
from ..organism.readouts import READOUT_NAMES, homa, readouts
from ..params import ParamRegistry, ParamSet, model_version
from ..types import Environment, Margin, Reference, Trajectory
from ..units import D_PER_Y
from .registry import Measurement, ProtocolContext, protocol

__all__ = ["WEEKS_PER_Y", "PANEL_RECORDS", "Model", "Individual", "Panel", "model", "run_panel", "organism_panel",
           "wild_type_margins", "ladder_margins_by_simulation", "ensemble", "NEEDS_ENSEMBLE"]

WEEKS_PER_Y: float = D_PER_Y / 7.0

#: Records kept by every panel (``types.STANDARD_RECORDS``).
PANEL_RECORDS: tuple[str, ...] = ("G_fast", "I_fast", "B", "F", "Id", "C", "Bp", "h", "rho", "CHOP", "gamma", "Mh",
                                  "s_ER", "S")
_RECORD_EVERY_D = {"human": 73.0, "mouse": 3.5}

#: Note of a row that needs the background ensemble when none was passed.
NEEDS_ENSEMBLE = ("needs the accepted background ensemble of SPEC 7.7 (unit U10): pass options={'ensemble': "
                  "build_ensemble(...)} to run_validation")

# levels of the organism tests (protocol definitions of SPEC 9.3)
_S_LADDER = (1.0, 2.0 ** 0.5, 2.0, 2.0 ** 1.5, 4.0)     # O02: S_target 1 .. 4 (the DEM levels 0 .. 2)
_S_FAILING = 2.0 ** 2.5                                 # S12-S14, O08: S_target 5.66 (first failing DEM level)
_REMOVED = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85)   # O06: graded removal at t = 0
_E_LEVELS = (0.2, 0.4, 0.8)                             # O07: immune pressures
_MOUSE_S05 = 2.0                                        # S05 (mouse): 2x demand
_WEEK3_Y = 3.0 / WEEKS_PER_Y                            # O05: "within 3 weeks"

_MODELS: dict[tuple, "Model"] = {}                      # pure memo, see the module docstring


# ---------------------------------------------------------------------------------------------------------------------
# shared context
# ---------------------------------------------------------------------------------------------------------------------
class Model:
    """Wild type of one profile at the scoreboard's settings: registry, one-row parameters ``p``, class count
    ``K``, reference constants ``ref`` and the gene catalog (both computed on first use)."""

    def __init__(self, profile: str, calibrated: bool, K: int) -> None:
        self.profile, self.calibrated, self.K = profile, bool(calibrated), int(K)
        self.registry = ParamRegistry.load(profile, calibrated=calibrated)
        self.p = self.registry.defaults()
        self._memo: dict[str, Any] = {}

    def memo(self, key: str, factory: Callable[[], Any]) -> Any:
        """``factory()`` computed once per model and key (shared runs)."""
        if key not in self._memo:
            self._memo[key] = factory()
        return self._memo[key]

    @property
    def ref(self) -> Reference:
        """Reference constants of the wild type (SPEC 4.6)."""
        return self.memo("ref", lambda: calibrate_reference(self.p, self.K))

    @property
    def catalog(self) -> Catalog:
        """The packaged gene catalog resolved for the profile."""
        return self.memo("catalog", lambda: load_catalog(registry=self.registry))

    def genotype(self, text: str, base: ParamSet | None = None) -> ParamSet:
        """One composed parameter row of a genotype string (SPEC 3.2) at median effects, on ``base`` (default:
        the wild type). ``"wt"`` returns the base row."""
        composed, _ = compose(self.p if base is None else base, [text], self.catalog)
        return composed


def model(ctx: ProtocolContext, profile: str | None = None) -> Model:
    """The :class:`Model` of a protocol context (``profile`` overrides the context's profile)."""
    profile = ctx.profile if profile is None else profile
    key = (profile, bool(ctx.calibrated), int(ctx.options.get("K", 1)), model_version())
    if key not in _MODELS:
        if len(_MODELS) >= 8:
            _MODELS.clear()
        _MODELS[key] = Model(profile, ctx.calibrated, key[2])
    return _MODELS[key]


def ensemble(ctx: ProtocolContext) -> Any | None:
    """The background ensemble passed to the run (``options["ensemble"]``), or None."""
    return ctx.options.get("ensemble")


@dataclass(frozen=True)
class Individual:
    """One row of a panel: a label, one parameter row and its fixed environment (final insulin-resistance fold
    ``S_target``, autoimmune pressure ``E``)."""

    label: str
    p: ParamSet
    S_target: float = 1.0
    E: float = 0.0


class Panel:
    """Trajectories of a batch of :class:`Individual` rows, addressed by label."""

    def __init__(self, tr: Trajectory, labels: Sequence[str]) -> None:
        self.tr = tr
        self.t = tr.t_years
        self._index = {label: i for i, label in enumerate(labels)}
        if len(self._index) != len(labels):
            raise ValueError("panel labels must be unique")

    def series(self, label: str, name: str) -> np.ndarray:
        """Record ``name`` of a row at the record times ``self.t``."""
        return self.tr.records[name][:, self._index[label]]

    def at(self, label: str, name: str, t_years: float) -> float:
        """Record ``name`` of a row at ``t_years`` (linear interpolation between records; NaN outside the run)."""
        return float(np.interp(t_years, self.t, self.series(label, name), left=np.nan, right=np.nan))

    def end(self, label: str, name: str) -> float:
        """Record ``name`` of a row at the horizon."""
        return float(self.series(label, name)[-1])

    def t_dx7(self, label: str) -> float:
        """Start of the sustained ``dx7`` run in years (NaN = no event)."""
        return float(self.tr.t_dx7[self._index[label]])

    def t_dx11(self, label: str) -> float:
        return float(self.tr.t_dx11[self._index[label]])


def run_panel(m: Model, rows: Sequence[Individual], *, scenario: str | None = None, years: float | None = None,
              record_every_d: float | None = None, env: Environment | None = None) -> Panel:
    """Simulate ``rows`` as one batch in ``scenario`` (default ``REF`` / ``M-REF``) with each row's ``S_target``
    and ``E``; ``env`` replaces the scenario (its ``S_target`` and ``E`` are still taken from the rows)."""
    if scenario is None:
        scenario = "REF" if m.profile == "human" else "M-REF"
    base = load_scenario(scenario, m.profile, len(rows), registry=m.registry) if env is None else env
    base = base.with_changes(S_target=np.array([row.S_target for row in rows]), E=np.array([row.E for row in rows]))
    every = _RECORD_EVERY_D[m.profile] if record_every_d is None else record_every_d
    tr = simulate(ParamSet.concat([row.p for row in rows]), base, ref=m.ref, years=years, record=PANEL_RECORDS,
                  record_every_d=every)
    return Panel(tr, [row.label for row in rows])


def organism_panel(m: Model) -> Panel:
    """The panel behind the organism and slow-layer ``days`` tests (one batch per model).

    Human (scenario ``REF``, 10-year ramp, 40 years): the wild type at ``S_target`` 1, 1.41, 2, 2.83, 4 and 5.66
    (labels ``wt@<S>``); graded removal of cells at t = 0 through ``init.B0`` (``px<percent>``); immune
    pressures ``E`` 0.2, 0.4, 0.8 (``E<value>``). Mouse (``M-REF``, 0.1-year ramp, 1 year): the wild type at
    ``S_target`` 1 and 2.
    """
    def build() -> Panel:
        if m.profile == "human":
            rows = [Individual(f"wt@{s:.3g}", m.p, S_target=s) for s in _S_LADDER + (_S_FAILING,)]
            rows += [Individual(f"px{round(100 * f)}", m.p.replace({"init.B0": 1.0 - f})) for f in _REMOVED]
            rows += [Individual(f"E{e:g}", m.p, E=e) for e in _E_LEVELS]
        else:
            rows = [Individual("wt@1", m.p), Individual(f"wt@{_MOUSE_S05:g}", m.p, S_target=_MOUSE_S05)]
        return run_panel(m, rows)

    return m.memo("organism_panel", build)


def wild_type_margins(m: Model) -> Margin:
    """``M7`` and ``M11`` of the human wild type on the demand ladder (SPEC 5.3); once per model."""
    return m.memo("wt_margins", lambda: critical_margins(m.p, m.ref))


def ladder_margins_by_simulation(m: Model, p: ParamSet, env: Environment) -> Margin:
    """Demand margins for a profile without a ladder scenario (module docstring; ``ASSUMED`` for the mouse).

    ``M7`` / ``M11`` = ``log2`` of the smallest ``S_target`` among the levels ``num.ladder_lo .. num.ladder_hi``
    (step ``num.ladder_step``), refined by ``num.bisect_rounds`` bisections, for which ``dx7`` / ``dx11`` occurs
    before the horizon in the environment ``env`` (one row; its own ``S_target`` is replaced by the ladder).
    Censoring as in SPEC 5.3: -1 = fails at the lowest level, +1 = fails at none (margin reported at that end).
    """
    lo, hi, width = (p.scalar(f"num.ladder_{name}") for name in ("lo", "hi", "step"))
    levels = lo + width * np.arange(int(round((hi - lo) / width)) + 1)
    n, n_levels = p.n, levels.shape[0]

    def failed_at(rows: np.ndarray, level: np.ndarray) -> np.ndarray:
        """Events ``(len(rows), 2)`` (dx7, dx11) of the given rows at the given log2 levels."""
        batch = env.take(np.zeros(rows.shape[0], dtype=np.int64)).with_changes(S_target=np.exp2(level))
        tr = simulate(p.take(rows), batch, ref=m.ref)
        return np.stack([~np.isnan(tr.t_dx7), ~np.isnan(tr.t_dx11)], axis=1)

    failed = failed_at(np.repeat(np.arange(n), n_levels), np.tile(levels, n)).reshape(n, n_levels, 2)
    first = np.where(failed.any(axis=1), failed.argmax(axis=1), n_levels)               # (n, 2)
    censor = np.where(first == 0, -1, np.where(first == n_levels, 1, 0)).astype(np.int8)
    low = levels[np.clip(first - 1, 0, n_levels - 1)]
    high = levels[np.clip(first, 0, n_levels - 1)]
    for _ in range(int(p.scalar("num.bisect_rounds"))):
        rows, events = np.nonzero(censor == 0)
        if rows.size == 0:
            break
        mid = 0.5 * (low[rows, events] + high[rows, events])
        hit = failed_at(rows, mid)[np.arange(rows.size), events]
        high[rows, events] = np.where(hit, mid, high[rows, events])
        low[rows, events] = np.where(hit, low[rows, events], mid)
    margin = np.where(censor == 0, 0.5 * (low + high), np.where(censor < 0, levels[0], levels[-1]))
    return Margin(M7=margin[:, 0], c7=censor[:, 0], M11=margin[:, 1], c11=censor[:, 1],
                  nonmonotone=np.zeros(n, dtype=bool))


# ---------------------------------------------------------------------------------------------------------------------
# protocols
# ---------------------------------------------------------------------------------------------------------------------
@protocol("O01", model="days", profiles=("human",))
def o01_reference_state(ctx: ProtocolContext) -> dict[str, Any]:
    """O01: fasting glucose, fasting insulin, HOMA-IR and HOMA-B of the reference individual (wild type, scenario
    ``REF``) after one year."""
    m = model(ctx)
    panel = organism_panel(m)
    G, I = panel.at("wt@1", "G_fast", 1.0), panel.at("wt@1", "I_fast", 1.0)
    index = homa(np.array([G]), np.array([I]), m.p)
    return {"G_fast_mM": G, "I_fast_uU_ml": I, "HOMA_IR": float(index.ir[0]), "HOMA_B_pct": float(index.b[0])}


@protocol("O02", model="days", profiles=("human",))
def o02_compensation(ctx: ProtocolContext) -> dict[str, Any]:
    """O02: fasting glucose at 40 y at ``S_target`` 1.41 and 2 (the larger), and the log-log slope of fasting
    insulin at 40 y against ``S_target`` over 1, 1.41, 2, 2.83, 4 (least squares)."""
    panel = organism_panel(model(ctx))
    insulin = [panel.end(f"wt@{s:.3g}", "I_fast") for s in _S_LADDER]
    slope = float(np.polyfit(np.log(_S_LADDER), np.log(insulin), 1)[0])
    glucose = {s: panel.end(f"wt@{s:.3g}", "G_fast") for s in _S_LADDER}
    note = "fasting glucose at 40 y by S_target: " + ", ".join(f"{s:.3g}: {g:.3f}" for s, g in glucose.items())
    return {"G_fast_max_S_le_2_mM": Measurement(max(glucose[_S_LADDER[1]], glucose[_S_LADDER[2]]), note),
            "dlnI_dlnS": slope}


@protocol("O03", model="days", profiles=("human",))
def o03_finite_critical_demand(ctx: ProtocolContext) -> dict[str, Any]:
    """O03: ``M7`` and ``M11`` of the wild type on the demand ladder; a censored margin (no finite critical
    demand inside the bracket) is reported at its bracket end, which is outside the open pass range."""
    margin = wild_type_margins(model(ctx))
    return {"M7": float(margin.M7[0]), "M11": float(margin.M11[0])}


def _px50(m: Model, p: ParamSet, ref: Reference) -> tuple[Trajectory, float, float]:
    """Scenario ``PX50`` for the rows of ``p``, recorded every step until one year after the removal:
    ``(trajectory, removal time in years, removed fraction)``."""
    env = load_scenario("PX50", m.profile, p.n, registry=m.registry)
    (event,) = [e for e in env.events if e.kind == "remove_cells"]
    dt = p.scalar("num.dt")
    tr = simulate(p, env, ref=ref, years=event.t_years + 1.0 + 2.0 * dt / D_PER_Y, record=("G_fast", "B"),
                  record_every_d=dt)
    return tr, float(event.t_years), float(event.value)


@protocol("O04", model="days", profiles=("human",))
def o04_half_removed(ctx: ProtocolContext) -> dict[str, Any]:
    """O04: scenario ``PX50`` (half of the cells removed at age 30, ``S_target = 1``), followed for one year.

    Reference individual: change of fasting glucose from just before the removal to one year after it, fasting
    glucose then, and regrowth ``100 (B one year after / B just after - 1)`` with ``B just after`` = the cell
    number before the removal times the remaining fraction. Ensemble rows: fraction of accepted members with
    impaired fasting glucose (``org.G_ifg`` to below ``org.G_dx7``) one year after the removal, and with ``dx7``
    starting within that year.
    """
    m = model(ctx)

    def at(tr: Trajectory, name: str, t: float) -> np.ndarray:
        return tr.records[name][int(np.argmin(np.abs(tr.t_years - t)))]

    tr, t_cut, removed = _px50(m, m.p, m.ref)
    G0, G1 = float(at(tr, "G_fast", t_cut)[0]), float(at(tr, "G_fast", t_cut + 1.0)[0])
    B0, B1 = float(at(tr, "B", t_cut)[0]), float(at(tr, "B", t_cut + 1.0)[0])
    out: dict[str, Any] = {"dG_fast_1y_mM": G1 - G0, "G_fast_1y_mM": G1,
                           "regrowth_1y_pct": 100.0 * (B1 / (B0 * (1.0 - removed)) - 1.0)}
    ens = ensemble(ctx)
    if ens is None:
        out["ensemble_frac_ifg"] = out["ensemble_frac_diabetes"] = Measurement(None, NEEDS_ENSEMBLE)
        return out
    rows = np.flatnonzero(np.asarray(ens.accepted, dtype=bool))
    p = ens.params.take(rows)
    tr, t_cut, _ = _px50(m, p, ens.ref.take(rows))
    G1 = at(tr, "G_fast", t_cut + 1.0)
    ifg = (G1 >= p["org.G_ifg"][:, 0]) & (G1 < p["org.G_dx7"][:, 0])
    diabetes = (tr.t_dx7 >= t_cut) & (tr.t_dx7 <= t_cut + 1.0)
    out["ensemble_frac_ifg"] = Measurement(float(ifg.mean()), f"{rows.size} accepted members")
    out["ensemble_frac_diabetes"] = Measurement(float(diabetes.mean()), f"{rows.size} accepted members")
    return out


@protocol("O05", model="days", profiles=("mouse",))
def o05_pancreatectomy_mouse(ctx: ProtocolContext) -> dict[str, Any]:
    """O05: scenarios ``M-PX60`` and ``M-PX90`` (60% / 90% of the cells removed at t = 0): fasting glucose at
    week 3, and the start of the sustained run above ``org.G_dx7`` after 90% removal, in weeks."""
    m = model(ctx)
    runs = {}
    for scenario in ("M-PX60", "M-PX90"):
        env = load_scenario(scenario, m.profile, 1, registry=m.registry)
        runs[scenario] = Panel(simulate(m.p, env, ref=m.ref, record=("G_fast", "B"),
                                        record_every_d=_RECORD_EVERY_D["mouse"]), ["wt"])
    px60, px90 = runs["M-PX60"], runs["M-PX90"]
    t7 = px90.t_dx7("wt")
    return {"G_fast_wk3_px60_mM": px60.at("wt", "G_fast", _WEEK3_Y),
            "G_fast_wk3_px90_mM": px90.at("wt", "G_fast", _WEEK3_Y),
            "t_dx7_px90_weeks": Measurement(t7 * WEEKS_PER_Y if np.isfinite(t7) else None,
                                            f"cell number at 1 y: {px60.end('wt', 'B'):.2f} (60%), "
                                            f"{px90.end('wt', 'B'):.2f} (90%)")}


@protocol("O06", model="days", profiles=("human",))
def o06_critical_removed_fraction(ctx: ProtocolContext) -> dict[str, Any]:
    """O06: removed fraction (cells removed at t = 0 through ``init.B0``, ``S_target = 1``) at which fasting
    glucose after one year crosses ``org.G_dx7`` (7.0 mM), linearly interpolated between the tested fractions
    50, 55, ..., 85%."""
    m = model(ctx)
    panel = organism_panel(m)
    target = m.p.scalar("org.G_dx7")
    glucose = [panel.at(f"px{round(100 * f)}", "G_fast", 1.0) for f in _REMOVED]
    note = "fasting glucose at 1 y by removed %: " + ", ".join(f"{round(100 * f)}: {g:.2f}" for f, g in zip(_REMOVED, glucose))
    for (f0, g0), (f1, g1) in zip(zip(_REMOVED, glucose), zip(_REMOVED[1:], glucose[1:])):
        if g0 < target <= g1:
            return {"removed_pct_for_7mM_1y": Measurement(100.0 * (f0 + (f1 - f0) * (target - g0) / (g1 - g0)), note)}
    return {"removed_pct_for_7mM_1y": Measurement(None, "no crossing between the tested fractions; " + note)}


@protocol("O07", model="days", profiles=("human",))
def o07_immune_ladder(ctx: ProtocolContext) -> dict[str, Any]:
    """O07: ``t_dx7`` at autoimmune pressures ``E`` 0.2, 0.4, 0.8 (``S_target = 1``) and whether it falls
    strictly with ``E``."""
    panel = organism_panel(model(ctx))
    onset = [panel.t_dx7(f"E{e:g}") for e in _E_LEVELS]
    falls = bool(np.all(np.isfinite(onset)) and all(b < a for a, b in zip(onset, onset[1:])))
    return {"onset_falls_with_E": falls,
            **{f"t_dx7_E{str(e).replace('.', 'p')}_y": (t if np.isfinite(t) else None) for e, t in zip(_E_LEVELS, onset)}}


@protocol("O08", model="days", profiles=("human",))
def o08_failing_demand_course(ctx: ProtocolContext) -> dict[str, Any]:
    """O08: the wild type at ``S_target`` 5.66 (10-year ramp): fasting insulin one year before ``dx7`` relative
    to the reference insulin, fasting glucose one year before and after ``dx7``, and the deficit of cell number
    at ``dx7`` (``100 max(0, 1 - B)``)."""
    m = model(ctx)
    panel = organism_panel(m)
    label = f"wt@{_S_FAILING:.3g}"
    t7 = panel.t_dx7(label)
    if not np.isfinite(t7):
        none = Measurement(None, "no dx7 at S_target 5.66")
        return {"insulin_fold_m1y": none, "G_fast_m1y_mM": none, "G_fast_p1y_mM": none, "number_deficit_onset_pct": none}
    return {"insulin_fold_m1y": panel.at(label, "I_fast", t7 - 1.0) / float(m.ref.I_ref[0, 0]),
            "G_fast_m1y_mM": panel.at(label, "G_fast", t7 - 1.0),
            "G_fast_p1y_mM": panel.at(label, "G_fast", t7 + 1.0),
            "number_deficit_onset_pct": Measurement(100.0 * max(0.0, 1.0 - panel.at(label, "B", t7)),
                                                    f"dx7 at {t7:.2f} y, cell number {panel.at(label, 'B', t7):.2f}")}


#: Read-outs of SPEC 4.4 that the reporting interface must provide (keys of ``organism.readouts.readouts``).
_REQUIRED_READOUTS: tuple[str, ...] = ("G_fast", "G_fed", "A1c", "I_fast", "HOMA_IR", "HOMA_B", "DI", "B", "B_k",
                                       "Id", "Id_k", "C", "C_k", "h", "h_k", "D_cum", "D_cum_k")


@protocol("O09", model="any")
def o09_reporting_interface(ctx: ProtocolContext) -> dict[str, Any]:
    """O09: one kernel step of the wild type, then ``organism.readouts.readouts``: number of the read-outs of
    SPEC 4.4 (fasting and fed glucose, HbA1c estimate, fasting insulin, HOMA-IR, HOMA-B, disposition index, per-class
    and total ``B``, ``Id``, ``C``, hazard, cumulative deaths) that are missing or not finite."""
    m = model(ctx)
    st = init_state(m.p, m.ref, m.K)
    env_now = env_at(load_scenario("REF", m.profile, 1, registry=m.registry), 0.0, m.p)
    out = step(m.p, m.ref, st, env_now, m.p.scalar("num.dt"))
    values = readouts(out.G, out.I, st, m.p, env_now.S, h=out.alg.h)
    missing = [name for name in _REQUIRED_READOUTS
               if name not in READOUT_NAMES or name not in values or not np.all(np.isfinite(values[name]))]
    return {"n_missing_readouts": Measurement(len(missing), ("missing: " + ", ".join(missing)) if missing else "")}
