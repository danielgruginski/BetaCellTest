"""Sign-concordance audit of Tier R against Tier F (SPEC 4.2, test ``AUD``; hit audit of SPEC 7.8).

Tier R (``fast/reduced.py``) is the model of record; its K(ATP) stage is deliberately not a reduction of the ODE
reference Tier F (``fast/iom17.py``). The audit asks the weakest question that still protects gene-dosage
results: **when a gene handle that exists in both tiers is moved, do the two tiers move the read-outs in the same
direction?** For each pair of the SPEC 4.2 table, the signs of ``d(PF)``, ``d(mean c)`` and ``d(mean secretion)``
with respect to ``ln(parameter)`` are compared at 7 and 11 mM (mouse profile, +-20% central difference).
Magnitudes are reported, never gated.

==============  =====================================  ==============  ==============
Tier R          Tier F                                 Tier R          Tier F
==============  =====================================  ==============  ==============
``v_GK``        ``v_GK``                               ``serca``       ``nu_SERCA``
``K_GK``        ``K_GK``                               ``leak``        ``p_leak``
``gbar_KATP``   ``gbar_KATP``                          ``exo``         ``r20`` and ``r30`` together
``f_ATP``       ``k_tt``                               ``ca_sens``     ``k_p1``
``g_Ca``        ``g_Ca``                               ``mt``          ``chi``
``g_Kv``        ``g_K``                                ``g_Kbg``       ``g_bg`` (0 -> ``fastF.g_bg_up``)
==============  =====================================  ==============  ==============

Read-outs. Tier R: ``PF``, ``c``, ``GF`` at the reference slow state (``gamma = 0``, ``m_ox = s_ER = C = 1``,
``inc = 0``). Tier F: plateau fraction, mean cytosolic Ca and mean ``ISR_F`` of the level protocol of SPEC 4.2
(60 min at 3 mM, 80 min at the level, last 30 min), averaged over whole burst periods where the window holds at
least two burst starts.

What counts as a sign (``ASSUMED``; the SPEC does not say how a zero derivative is read). A difference is
*resolved* if it exceeds ``rel_tol`` (1%) of the read-out and, in Tier F, also the window uncertainty of the two
runs (the difference between their whole-period and fixed-window averages); otherwise its sign is 0. Each
comparison is then

* ``concordant``  - equal signs (both resolved and equal, or both unresolved);
* ``opposite``    - both resolved, opposite directions;
* ``r_silent``    - Tier F moves, Tier R does not (the reduced map does not carry the effect);
* ``f_silent``    - Tier R moves, Tier F does not.

``AuditReport.n_sign_mismatches`` counts every comparison that is not ``concordant`` (signs in {-1, 0, +1} must
be equal: the strict reading of "all signs equal"); ``opposite`` and the two one-sided kinds are listed
separately so that a reader can tell a wrong direction from a missing effect.

Tier F is never run inside a screen. One level costs 1-20 s of CPU; the 48 levels of the default audit are
independent and run in parallel (:func:`tier_f_levels`), or through a caller-supplied runner (the validation
protocols pass a cached one).
"""
from __future__ import annotations

import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from ..params import ParamSet
from ..types import Reference
from .iom17 import simulate_tier_f, summarize
from .protocols import Clamp, step
from .reduced import reference_mods, tier_r

__all__ = ["OUTPUTS", "VERDICTS", "AuditPair", "AUDIT_PAIRS", "LevelSpec", "LevelRunner", "AuditEntry",
           "AuditReport", "run_level", "tier_f_levels", "tier_r_readouts", "sign_concordance"]

#: Read-outs whose signs are compared (SPEC 4.2): active fraction, mean cytosolic Ca, mean secretion.
OUTPUTS: tuple[str, ...] = ("PF", "c", "secretion")
#: Outcome of one comparison (module docstring).
VERDICTS: tuple[str, ...] = ("concordant", "opposite", "r_silent", "f_silent")


@dataclass(frozen=True)
class AuditPair:
    """One row of the SPEC 4.2 table: a Tier R gene handle and the Tier F constant(s) that stand for it.

    ``up_from`` names the registry value of the Tier F "up" case for a constant whose Tier F default is 0
    (``g_bg``: 0 -> ``fastF.g_bg_up``); the Tier F sign is then that of the one-sided difference.
    """

    handle: str
    tier_f: tuple[str, ...]
    up_from: str = ""


#: The parameter pairs of SPEC 4.2: every fast-layer gene handle that exists in both tiers.
AUDIT_PAIRS: tuple[AuditPair, ...] = (
    AuditPair("fast.v_GK", ("fastF.v_GK",)),
    AuditPair("fast.K_GK", ("fastF.K_GK",)),
    AuditPair("fast.gbar_KATP", ("fastF.gbar_KATP",)),
    AuditPair("fast.f_ATP", ("fastF.k_tt",)),
    AuditPair("fast.g_Ca", ("fastF.g_Ca",)),
    AuditPair("fast.g_Kv", ("fastF.g_K",)),
    AuditPair("fast.g_Kbg", ("fastF.g_bg",), up_from="fastF.g_bg_up"),
    AuditPair("fast.serca", ("fastF.nu_SERCA",)),
    AuditPair("fast.leak", ("fastF.p_leak",)),
    AuditPair("fast.exo", ("fastF.r20", "fastF.r30")),
    AuditPair("fast.ca_sens", ("fastF.k_p1",)),
    AuditPair("fast.mt", ("fastF.chi",)),
)


@dataclass(frozen=True)
class LevelSpec:
    """One Tier F level run of the audit: glucose (mM) and the constants changed for the whole run
    (equilibration included): ``scale`` multiplies, ``set`` replaces; both are ``((registry name, value), ...)``."""

    glucose_mM: float
    scale: tuple[tuple[str, float], ...] = ()
    set: tuple[tuple[str, float], ...] = ()


#: ``runner(pF, specs) -> [read-outs of each spec]`` with the keys of :func:`run_level`.
LevelRunner = Callable[[ParamSet, Sequence[LevelSpec]], Sequence[dict[str, float]]]


def run_level(pF: ParamSet, spec: LevelSpec) -> dict[str, float]:
    """Tier F read-outs of one level (SPEC 4.2 protocol): ``num.tierF_equil_min`` at ``num.tierF_G_basal``, then
    ``num.tierF_level_min`` at ``spec.glucose_mM``, averaged over the last ``num.tierF_window_min``.

    Returns ``PF``, ``c``, ``secretion`` (whole-period averages where the window holds at least two burst starts)
    and ``PF_fixed``, ``c_fixed``, ``secretion_fixed`` (the fixed window), ``n_bursts``, ``period_s``.
    """
    level_min = pF.scalar("num.tierF_level_min")
    protocol = step(pF.scalar("num.tierF_G_basal"), spec.glucose_mM, pF, post_min=level_min)
    for name, value in spec.set:
        protocol = protocol.with_clamp(Clamp("set_param", name, value))
    window = protocol.window(-1, pF.scalar("num.tierF_window_min"))
    res = simulate_tier_f(pF, protocol, mods=dict(spec.scale), record_from_min=window[0])
    fixed, whole = summarize(res, window), summarize(res, window, whole_periods=True)
    return {"PF": whole["PF"], "c": whole["c_mean"], "secretion": whole["ISR"],
            "PF_fixed": fixed["PF"], "c_fixed": fixed["c_mean"], "secretion_fixed": fixed["ISR"],
            "n_bursts": fixed["n_bursts"], "period_s": fixed["period_s"]}


def _run_level_job(job: tuple[ParamSet, LevelSpec]) -> dict[str, float]:
    return run_level(*job)


def tier_f_levels(pF: ParamSet, specs: Sequence[LevelSpec], workers: int | None = None) -> list[dict[str, float]]:
    """:func:`run_level` for every spec, in ``workers`` processes (default: all CPUs). Levels are independent
    and deterministic, so the result does not depend on the worker count."""
    jobs = [(pF, spec) for spec in specs]
    n_proc = min(os.cpu_count() or 1 if workers is None else int(workers), len(jobs))
    if n_proc <= 1:
        return [_run_level_job(job) for job in jobs]
    # spawn, as the screen runner does: forking a process that already runs threads can deadlock the child
    with ProcessPoolExecutor(max_workers=n_proc, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(_run_level_job, jobs))


def tier_r_readouts(p: ParamSet, ref: Reference, glucose: Sequence[float]) -> dict[str, np.ndarray]:
    """Tier R read-outs ``{"PF", "c", "secretion"}``, each ``(len(glucose),)``, at the reference slow state with
    ``inc = 0`` for a one-row parameter set."""
    G = np.asarray(glucose, dtype=np.float64).reshape(-1, 1)
    out = tier_r(G, p, reference_mods(1, 1), 0.0, ref)
    return {"PF": out.PF[:, 0], "c": out.c[:, 0], "secretion": out.GF[:, 0]}


# ---------------------------------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AuditEntry:
    """One comparison: a handle, a glucose level and a read-out.

    ``d_R`` / ``d_F`` are the derivatives with respect to ``ln(parameter)`` (for a one-sided Tier F pair,
    ``d_F`` is the difference "up" minus default); ``sign_R`` / ``sign_F`` are in {-1, 0, +1} after the
    resolution rule of the module docstring; ``verdict`` is one of :data:`VERDICTS`.
    """

    handle: str
    tier_f: tuple[str, ...]
    glucose_mM: float
    output: str
    d_R: float
    d_F: float
    sign_R: int
    sign_F: int
    verdict: str
    base_R: float
    base_F: float

    @property
    def label(self) -> str:
        """Short text of the comparison: ``"PF@7 (R +, F -)"``."""
        mark = {-1: "-", 0: "0", 1: "+"}
        return f"{self.output}@{self.glucose_mM:g} (R {mark[self.sign_R]}, F {mark[self.sign_F]})"


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`sign_concordance`: one :class:`AuditEntry` per (handle, glucose, read-out)."""

    entries: tuple[AuditEntry, ...]
    glucose_mM: tuple[float, ...]
    rel_step: float
    rel_tol: float
    profile: str

    def of(self, verdict: str) -> tuple[AuditEntry, ...]:
        """Entries with one verdict of :data:`VERDICTS`."""
        if verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}, got {verdict!r}")
        return tuple(e for e in self.entries if e.verdict == verdict)

    @property
    def n_checked(self) -> int:
        return len(self.entries)

    @property
    def opposite(self) -> tuple[AuditEntry, ...]:
        """Both tiers move the read-out, in opposite directions."""
        return self.of("opposite")

    @property
    def one_sided(self) -> tuple[AuditEntry, ...]:
        """One tier moves the read-out, the other does not (``r_silent`` and ``f_silent``)."""
        return tuple(e for e in self.entries if e.verdict in ("r_silent", "f_silent"))

    @property
    def n_sign_mismatches(self) -> int:
        """Comparisons whose signs (in {-1, 0, +1}) differ: the metric of test ``AUD`` (pass: 0)."""
        return sum(1 for e in self.entries if e.verdict != "concordant")

    def discordant_handles(self, verdicts: Sequence[str] = ("opposite", "r_silent", "f_silent")
                           ) -> dict[str, tuple[str, ...]]:
        """``{Tier R handle: labels of its comparisons with one of ``verdicts``}``, handles in table order."""
        out: dict[str, list[str]] = {}
        for entry in self.entries:
            if entry.verdict in verdicts:
                out.setdefault(entry.handle, []).append(entry.label)
        return {handle: tuple(labels) for handle, labels in out.items()}

    def to_frame(self):
        """One row per comparison (a ``pandas.DataFrame``): handle, tier_f, glucose_mM, output, base_R, base_F,
        d_R, d_F, sign_R, sign_F, verdict."""
        import pandas as pd

        return pd.DataFrame([{
            "handle": e.handle, "tier_f": "+".join(e.tier_f), "glucose_mM": e.glucose_mM, "output": e.output,
            "base_R": e.base_R, "base_F": e.base_F, "d_R": e.d_R, "d_F": e.d_F, "sign_R": e.sign_R,
            "sign_F": e.sign_F, "verdict": e.verdict} for e in self.entries])

    def to_text(self) -> str:
        """Printable summary: counts per verdict and the comparisons that are not concordant, by handle."""
        counts = {v: len(self.of(v)) for v in VERDICTS}
        levels = ", ".join(f"{g:g}" for g in self.glucose_mM)
        lines = [f"Tier R vs Tier F sign concordance ({self.profile}; glucose {levels} mM; "
                 f"+-{100 * self.rel_step:g}% central difference; resolution {100 * self.rel_tol:g}%): "
                 f"{self.n_checked} comparisons, " + ", ".join(f"{k} {v}" for k, v in counts.items())]
        for kind, text in (("opposite", "opposite direction"), ("r_silent", "Tier F moves, Tier R silent"),
                           ("f_silent", "Tier R moves, Tier F silent")):
            for handle, labels in self.discordant_handles((kind,)).items():
                lines.append(f"  {text}: {handle}: {'; '.join(labels)}")
        return "\n".join(lines)


def _sign(delta: float, scale: float, tol: float, noise: float = 0.0) -> int:
    """Sign of a difference after the resolution rule: 0 unless ``abs(delta)`` exceeds ``tol * scale`` and
    ``noise``."""
    if not math.isfinite(delta) or abs(delta) <= max(tol * scale, noise):
        return 0
    return 1 if delta > 0.0 else -1


def _verdict(sign_R: int, sign_F: int) -> str:
    if sign_R == sign_F:
        return "concordant"
    if sign_R == 0:
        return "r_silent"
    if sign_F == 0:
        return "f_silent"
    return "opposite"


def sign_concordance(p: ParamSet, ref: Reference, *, glucose: Sequence[float] = (7.0, 11.0), rel_step: float = 0.2,
                     rel_tol: float = 0.01, pairs: Sequence[AuditPair] = AUDIT_PAIRS,
                     level_runner: LevelRunner | None = None, workers: int | None = None) -> AuditReport:
    """Compare the signs of the Tier R and Tier F responses to every handle of ``pairs`` (SPEC 4.2, 8.4).

    Parameters
    ----------
    p : one-row parameter set holding both tiers' constants (the wild type of the profile; SPEC: mouse).
    ref : reference constants of ``p`` (only ``J_th`` and ``K_TJ`` are read by Tier R).
    glucose : glucose levels in mM (SPEC: 7 and 11; Tier F has no steady state above 13 mM).
    rel_step : relative step ``h`` of the central difference: the handle is multiplied by ``1 + h`` and ``1 - h``.
    rel_tol : resolution: a difference below this fraction of the read-out has sign 0 (module docstring).
    pairs : the handle pairs to audit (default: the table of SPEC 4.2).
    level_runner : ``runner(pF, specs) -> read-outs`` for the Tier F levels; default :func:`tier_f_levels` with
        ``workers`` processes. The validation protocol injects a cached runner.

    Returns
    -------
    AuditReport with ``len(pairs) * len(glucose) * 3`` entries.
    """
    if p.n != 1:
        raise ValueError("the audit compares one cell: p must have exactly one row")
    if not 0.0 < rel_step < 1.0:
        raise ValueError("rel_step must lie in (0, 1)")
    glucose = tuple(float(g) for g in glucose)
    g_max = p.scalar("num.tierF_G_steady_max")
    if not glucose or max(glucose) > g_max:
        raise ValueError(f"audit glucose levels must be given and at most {g_max:g} mM (SPEC 4.2 point 3)")
    up, down = 1.0 + rel_step, 1.0 - rel_step
    span = math.log(up) - math.log(down)

    # Tier F: baseline, and each pair up / down (or "up" only from a zero default), at each glucose level
    specs: list[LevelSpec] = [LevelSpec(g) for g in glucose]
    where: dict[tuple[str, float, str], int] = {}
    for pair in pairs:
        for g in glucose:
            if pair.up_from:
                where[(pair.handle, g, "up")] = len(specs)
                specs.append(LevelSpec(g, set=tuple((name, p.scalar(pair.up_from)) for name in pair.tier_f)))
            else:
                for label, factor in (("up", up), ("down", down)):
                    where[(pair.handle, g, label)] = len(specs)
                    specs.append(LevelSpec(g, scale=tuple((name, factor) for name in pair.tier_f)))
    levels = list(tier_f_levels(p, specs, workers) if level_runner is None else level_runner(p, specs))
    if len(levels) != len(specs):
        raise ValueError(f"the Tier F runner returned {len(levels)} results for {len(specs)} levels")
    base_F = {g: levels[i] for i, g in enumerate(glucose)}

    def noise(run: dict[str, float], output: str) -> float:
        return abs(run[output] - run[f"{output}_fixed"])

    base_R = tier_r_readouts(p, ref, glucose)
    entries: list[AuditEntry] = []
    for pair in pairs:
        r_up = tier_r_readouts(p.scale({pair.handle: up}), ref, glucose)
        r_down = tier_r_readouts(p.scale({pair.handle: down}), ref, glucose)
        for j, g in enumerate(glucose):
            f_up = levels[where[(pair.handle, g, "up")]]
            f_down = base_F[g] if pair.up_from else levels[where[(pair.handle, g, "down")]]
            for output in OUTPUTS:
                delta_R = float(r_up[output][j] - r_down[output][j])
                delta_F = float(f_up[output] - f_down[output])
                sign_R = _sign(delta_R, max(abs(r_up[output][j]), abs(r_down[output][j])), rel_tol)
                sign_F = _sign(delta_F, max(abs(f_up[output]), abs(f_down[output])), rel_tol,
                               noise(f_up, output) + noise(f_down, output))
                entries.append(AuditEntry(
                    handle=pair.handle, tier_f=pair.tier_f, glucose_mM=g, output=output, d_R=delta_R / span,
                    d_F=delta_F if pair.up_from else delta_F / span, sign_R=sign_R, sign_F=sign_F,
                    verdict=_verdict(sign_R, sign_F), base_R=float(base_R[output][j]),
                    base_F=float(base_F[g][output])))
    return AuditReport(entries=tuple(entries), glucose_mM=glucose, rel_step=float(rel_step), rel_tol=float(rel_tol),
                       profile=p.profile)
