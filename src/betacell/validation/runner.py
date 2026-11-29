"""Acceptance scoreboard and quarantine (SPEC 9, 9.6, 8.4).

``run_validation(profile)`` runs the registered protocol of every selected target row and returns a
:class:`Scoreboard` (text table, ``pandas.DataFrame``, manifest dictionary). A row without a protocol is reported
as ``not implemented`` next to the status recorded in SPEC Appendix B.3, so the scoreboard prints before any
protocol exists. ``quarantine(sb)`` returns the quarantine scopes whose hard-q tests do not pass.

Epistemic note printed with every scoreboard: pass ranges are ``ASSUMED`` tolerances around facts that are at best
``SNIPPET``; a pass says the model behaves as specified, not that it is validated against data (SPEC 0).
"""
from __future__ import annotations

import importlib
import math
import textwrap
import time
from dataclasses import dataclass
from typing import Any, Collection, Iterable, Iterator, Mapping, Sequence

import numpy as np

from ..params import PROFILES, model_version
from ..provenance import STANDING_DISCLAIMER
from . import registry as _reg
from .registry import (HoldoutAccessError, Interaction, Label, Measurement, ProtocolContext, ProtocolRegistry,
                       QuarantineScope, Target, TargetSet)

__all__ = [
    "PROTOCOL_MODULES", "STATUSES", "GATES", "Result", "QuarantineEntry", "SignAccuracy", "Scoreboard",
    "load_protocol_modules", "run_validation", "quarantine", "quarantine_report", "quarantined_alleles",
    "unvalidated_mechanisms", "active_labels", "interaction_sign_accuracy",
]

#: Modules that register the protocols of SPEC 9.2-9.5 (build unit U9); imported if they exist.
PROTOCOL_MODULES: tuple[str, ...] = (
    "betacell.validation.protocols_fast",
    "betacell.validation.protocols_slow",
    "betacell.validation.protocols_org",
    "betacell.validation.protocols_gene",
)

#: Row statuses. ``xfail`` / ``xpass``: a registered expected failure failed / passed. ``info``: value reported,
#: no pass range. ``not implemented``: no protocol. ``not run``: protocol skipped (slow). ``not measured``: the
#: protocol returned no finite value for the metric. ``error``: the protocol raised.
STATUSES: tuple[str, ...] = ("pass", "fail", "xfail", "xpass", "info", "not implemented", "not run", "not measured",
                             "error")
_MEASURED = frozenset({"pass", "fail", "xfail", "xpass", "info"})
#: Verdicts of :attr:`Scoreboard.gate`, the screen gate of SPEC 9: ``pass`` = every hard and hard-q row of the
#: profile was judged in this run and no hard row failed; ``fail`` = a hard row failed or raised (blocks screens);
#: ``unverified`` = no hard row failed, but hard or hard-q rows were not judged (no protocol, slow protocol skipped,
#: no value, or left out by the run's filters), so nothing is known about them.
GATES: tuple[str, ...] = ("pass", "fail", "unverified")
_SPLIT_SHORT = {"calibration": "cal", "holdout": "hold", "none": "-"}
_TEXT_WIDTH = 118
_EPISTEMIC_NOTE = ("Pass ranges are ASSUMED tolerances around facts that are SNIPPET at best; a pass means the model "
                   "behaves as specified, not that it is validated against data (SPEC 0, 9). 'recorded' = status at "
                   "the defaults of SPEC v1.0 (Appendix B.3, RUN-V unless tagged).")


def load_protocol_modules() -> tuple[str, ...]:
    """Import the protocol modules that exist (they register themselves in ``registry.PROTOCOLS``); return their
    names. A module that is not built yet is skipped; an import error inside an existing module propagates."""
    loaded = []
    for name in PROTOCOL_MODULES:
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as err:
            if err.name != name:
                raise
            continue
        loaded.append(name)
    return tuple(loaded)


# ---------------------------------------------------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Result:
    """Outcome of one target row in one run."""

    target: Target
    status: str
    value: float | None = None
    note: str = ""
    wall_s: float = 0.0

    @property
    def measured(self) -> bool:
        """True if a protocol produced a value for the row in this run."""
        return self.status in _MEASURED

    @property
    def effective(self) -> str:
        """``pass`` / ``fail`` from this run if the row was judged, else the status recorded in the SPEC
        (``pass`` / ``fail`` / ``n/r``). ``error`` counts as a failure; an expected failure that fails is a fail."""
        if self.status in ("pass", "xpass"):
            return "pass"
        if self.status in ("fail", "xfail", "error"):
            return "fail"
        return self.target.ref_status

    @property
    def basis(self) -> str:
        """Where :attr:`effective` comes from: ``measured`` or ``recorded``."""
        return "measured" if self.status in ("pass", "xpass", "fail", "xfail", "error") else "recorded"


@dataclass(frozen=True)
class QuarantineEntry:
    """An active quarantine: the scope, the hard-q tests that do not pass and why (one reason per failing row)."""

    scope: QuarantineScope
    tests: tuple[str, ...]
    reasons: tuple[str, ...]
    basis: str                          #: ``measured``, ``recorded`` or ``mixed``

    @property
    def reason(self) -> str:
        return "; ".join(self.reasons)


@dataclass(frozen=True)
class SignAccuracy:
    """Sign accuracy over the known interactions (SPEC 9.5 scoring): ids by outcome."""

    correct: tuple[str, ...]
    wrong: tuple[str, ...]
    unscored: tuple[str, ...]           #: mapped, not quarantined, but not measured in this run
    quarantined: tuple[str, ...]
    unmapped: tuple[str, ...]

    @property
    def n_scored(self) -> int:
        return len(self.correct) + len(self.wrong)

    @property
    def accuracy(self) -> float:
        """Fraction of scored interactions with the expected sign; NaN if none was scored."""
        return len(self.correct) / self.n_scored if self.n_scored else float("nan")


def _fmt(value: float | None, units: str = "") -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    if units == "bool":
        return "true" if value else "false"
    if units == "count" and float(value).is_integer():
        return str(int(value))
    return f"{value:.4g}"


def _recorded(t: Target) -> str:
    text = t.ref_status
    if t.ref is not None:
        text += " " + _fmt(t.ref, t.units)
    if t.ref_run and t.ref_run != "RUN-V" and t.ref_status != "n/r":
        text += f" ({t.ref_run})"
    return text


class Scoreboard:
    """Results of one validation run: one :class:`Result` per target row, in ``targets.yaml`` order.

    ``str(sb)`` / :meth:`to_text` print the table with the summary, hard failures, quarantine and labels;
    :meth:`to_frame` gives a DataFrame; :meth:`to_dict` the entry for ``manifest.json`` (SPEC 7.9).
    Scoreboards of the two profiles add: ``run_validation("human") + run_validation("mouse")``.
    """

    def __init__(self, results: Iterable[Result], *, profiles: Sequence[str], all_targets: TargetSet,
                 meta: Mapping[str, Any] | None = None, warnings: Sequence[str] = ()) -> None:
        self.results: tuple[Result, ...] = tuple(results)
        self.profiles: tuple[str, ...] = tuple(dict.fromkeys(profiles))
        self.meta: dict[str, Any] = dict(meta or {})
        self.warnings: tuple[str, ...] = tuple(dict.fromkeys(warnings))
        self._all = all_targets         # every row of the targets file: recorded statuses for the quarantine logic
        self._by_key = {r.target.key: r for r in self.results}

    # ---- access
    def __iter__(self) -> Iterator[Result]:
        return iter(self.results)

    def __len__(self) -> int:
        return len(self.results)

    def get(self, key: str) -> Result:
        """Result by target key (``"F04/mouse/R/PF_11mM"``)."""
        return self._by_key[key]

    def rows(self, test_id: str) -> tuple[Result, ...]:
        return tuple(r for r in self.results if r.target.id == test_id)

    def __add__(self, other: "Scoreboard") -> "Scoreboard":
        if not isinstance(other, Scoreboard):
            return NotImplemented
        if other._all.sha256 != self._all.sha256:
            raise ValueError("cannot add scoreboards of different targets files")
        merged: dict[str, Result] = dict(self._by_key)
        for res in other.results:               # a profile-independent row may be in both: keep the judged one
            old = merged.get(res.target.key)
            if old is None or (not old.measured and res.measured):
                merged[res.target.key] = res
        order = {t.key: i for i, t in enumerate(self._all)}
        results = sorted(merged.values(), key=lambda r: order.get(r.target.key, len(order)))
        meta = {**other.meta, **self.meta, "profile": "+".join(dict.fromkeys(self.profiles + other.profiles))}
        return Scoreboard(results, profiles=self.profiles + other.profiles, all_targets=self._all, meta=meta,
                          warnings=self.warnings + other.warnings)

    # ---- verdicts
    def counts(self) -> dict[str, int]:
        """Number of rows per status (statuses with no row are omitted)."""
        out: dict[str, int] = {}
        for status in STATUSES:
            n = sum(1 for r in self.results if r.status == status)
            if n:
                out[status] = n
        return out

    def hard_failures(self) -> tuple[Result, ...]:
        """Rows of tier ``hard`` that failed or raised: they block screens of the profile (SPEC 9). Failing
        hard-q rows are not here; they quarantine their module (:func:`quarantine`)."""
        return tuple(r for r in self.results if r.target.tier == "hard" and r.status in ("fail", "error"))

    def hard_unverified(self) -> tuple[Result, ...]:
        """Rows of tier ``hard`` or ``hard-q`` that were not judged in this run."""
        return tuple(r for r in self.results if r.target.is_hard and not r.measured and r.status != "error")

    def hard_missing(self) -> tuple[Target, ...]:
        """Rows of tier ``hard`` or ``hard-q`` of the scoreboard's profile(s) that are in the targets file but not
        in this scoreboard: the run's filters (``tiers``, ``split``, ``ids``) left them out, so they were not
        judged either."""
        return tuple(t for t in self._all
                     if t.is_hard and t.key not in self._by_key and any(t.applies(p) for p in self.profiles))

    @property
    def gate(self) -> str:
        """The screen gate of SPEC 9, one of :data:`GATES`: ``"fail"`` if a hard row failed or raised;
        ``"unverified"`` if none failed but a hard or hard-q row of the profile was not judged
        (:meth:`hard_unverified`, :meth:`hard_missing`); ``"pass"`` only if every hard and hard-q row of the profile
        was judged in this run and no hard row failed. A failing hard-q row does not block: it quarantines its
        module (:func:`quarantine`)."""
        if self.hard_failures():
            return "fail"
        return "unverified" if self.hard_unverified() or self.hard_missing() else "pass"

    @property
    def passed(self) -> bool:
        """True only for ``gate == "pass"``: all hard rows judged and passing. A scoreboard whose hard rows were
        not run has NOT passed (``gate == "unverified"``)."""
        return self.gate == "pass"

    @property
    def exit_code(self) -> int:
        """Exit code of ``betacell validate`` (SPEC 8.4): 0 = gate ``pass``; 1 = a hard failure; 2 = no hard
        failure, but hard or hard-q rows were not judged."""
        return {"pass": 0, "fail": 1, "unverified": 2}[self.gate]

    def passing_tests(self) -> frozenset[str]:
        """Ids of tests that currently pass: rows judged in this run count with their result, the others with
        the recorded status (same rule as :meth:`TargetSet.passing_tests`)."""
        out = set()
        for test_id in dict.fromkeys(r.target.id for r in self.results):
            rows = [r for r in self.rows(test_id) if r.target.has_range and not r.target.expected_fail]
            gate = [r.effective for r in rows]
            judged = any(r.basis == "measured" for r in rows)
            recorded_ok = self._all.tests[test_id].status.result == "pass"
            if "pass" in gate and "fail" not in gate and (judged or recorded_ok):
                out.add(test_id)
        return frozenset(out)

    def quarantined(self) -> set[str]:
        """Same as :func:`quarantine`."""
        return quarantine(self)

    # ---- tables
    def to_frame(self):
        """One row per target: id, metric, title, layer, profile, model, tier, split, range, lo, hi, units, value,
        status, expected_fail, quarantine, ref, ref_status, ref_run, provenance, note, wall_s."""
        import pandas as pd

        cols = ["id", "metric", "title", "layer", "profile", "model", "tier", "split", "range", "lo", "hi", "units",
                "value", "status", "expected_fail", "quarantine", "ref", "ref_status", "ref_run", "provenance",
                "note", "wall_s"]
        nan = float("nan")
        return pd.DataFrame([{
            "id": t.id, "metric": t.metric, "title": t.title, "layer": t.layer, "profile": t.profile,
            "model": t.model, "tier": t.tier, "split": t.split, "range": t.range_text,
            "lo": nan if t.lo is None else t.lo, "hi": nan if t.hi is None else t.hi, "units": t.units,
            "value": nan if r.value is None else r.value, "status": r.status, "expected_fail": t.expected_fail,
            "quarantine": ",".join(t.quarantine), "ref": nan if t.ref is None else t.ref,
            "ref_status": t.ref_status, "ref_run": t.ref_run, "provenance": str(t.provenance), "note": r.note,
            "wall_s": r.wall_s,
        } for r in self.results for t in (r.target,)], columns=cols)

    def summary(self):
        """Counts of rows by tier (index) and status (columns) as a DataFrame."""
        import pandas as pd

        statuses = list(self.counts())
        tiers = [t for t in _reg.TIERS if any(r.target.tier == t for r in self.results)]
        data = [[sum(1 for r in self.results if r.target.tier == t and r.status == s) for s in statuses] for t in tiers]
        return pd.DataFrame(data, index=pd.Index(tiers, name="tier"), columns=statuses)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready record for the run manifest (SPEC 7.9: "acceptance scoreboard")."""
        return {
            **{k: v for k, v in self.meta.items() if isinstance(v, (str, int, float, bool, list, tuple, type(None)))},
            "profiles": list(self.profiles),
            "counts": self.counts(),
            "gate": self.gate,
            "passed": self.passed,
            "hard_failures": [r.target.key for r in self.hard_failures()],
            "n_hard_unverified": len(self.hard_unverified()),
            "n_hard_missing": len(self.hard_missing()),
            "quarantine": sorted(quarantine(self)),
            "labels": [lab.id for lab in active_labels(self)],
            "warnings": list(self.warnings),
            "rows": [{"key": r.target.key, "tier": r.target.tier, "split": r.target.split, "status": r.status,
                      "value": r.value, "range": r.target.range_text, "recorded": r.target.ref_status}
                     for r in self.results],
        }

    def to_text(self, *, statuses: Collection[str] | None = None) -> str:
        """The printed scoreboard. ``statuses`` restricts the table to rows with those statuses (the summary and
        the quarantine section always cover every row)."""
        head = [f"betacell acceptance scoreboard | profile {'+'.join(self.profiles)}"
                f" | model version {self.meta.get('model_version', '?')}"
                f" | targets {str(self.meta.get('targets_sha256', '?'))[:12]}"
                f" | calibrated overlay {'on' if self.meta.get('calibrated') else 'off'}",
                *textwrap.wrap(_EPISTEMIC_NOTE, _TEXT_WIDTH), ""]
        moved = {t for t, info in self._all.tests.items() if info.was_split}
        table = [("id", "metric", "prof", "model", "tier", "split", "range", "value", "status", "recorded")]
        any_moved = False
        for r in self.results:
            if statuses is not None and r.status not in statuses:
                continue
            t = r.target
            split = _SPLIT_SHORT[t.split] + ("*" if t.id in moved else "")
            any_moved |= t.id in moved
            rng = t.range_text if t.units in ("bool", "1", "count") or not t.has_range else f"{t.range_text} {t.units}"
            status = r.status + (f" ({r.note})" if r.note and r.status in ("error", "not run") else "")
            table.append((t.id, t.metric, t.profile, t.model, t.tier + (" x" if t.expected_fail else ""), split, rng,
                          _fmt(r.value, t.units), status, _recorded(t)))
        widths = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
        lines = head
        for i, row in enumerate(table):
            lines.append("  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip())
            if i == 0:
                lines.append("  ".join("-" * w for w in widths))
        notes = []
        if any(r.target.expected_fail for r in self.results):
            notes.append("x = registered expected failure (SPEC 4.2)")
        if any_moved:
            notes.append("* = moved from hold-out to calibration (SPEC B.1 item 14): no longer independent evidence")
        lines += [""] + notes
        lines.append(f"Rows: {len(self.results)} | " + ", ".join(f"{k} {v}" for k, v in self.counts().items()))
        summary = self.summary()
        for tier in summary.index:
            cells = ", ".join(f"{s} {int(n)}" for s, n in summary.loc[tier].items() if n)
            lines.append(f"  {tier:<7}{cells}")
        failures = self.hard_failures()
        if failures:
            lines.append(f"HARD FAILURES ({len(failures)}; they block screens of this profile, SPEC 9):")
            lines += [f"  {r.target.key}: {r.status} {_fmt(r.value, r.target.units)} against {r.target.range_text}"
                      + (f" - {r.note}" if r.note else "") for r in failures]
        else:
            lines.append("Hard failures: none")
        lines.append(f"Hard and hard-q rows not judged in this run: {len(self.hard_unverified())}")
        if self.hard_missing():
            lines.append(f"Hard and hard-q rows of the profile left out by the run's filters: {len(self.hard_missing())}")
        lines.append({"pass": "Screen gate (SPEC 9): PASS - every hard and hard-q row was judged, no hard row failed",
                      "fail": "Screen gate (SPEC 9): FAIL - a hard row failed; screens of this profile are blocked",
                      "unverified": "Screen gate (SPEC 9): UNVERIFIED - no hard row failed, but not every hard row "
                                    "was judged; a screen needs the explicit override, recorded in its manifest"}
                     [self.gate])
        entries = quarantine_report(self)
        if entries:
            lines.append("Quarantine (SPEC 9.6; excluded from headline tables, shown as 'unvalidated mechanism'):")
            for e in entries:
                where = ", ".join(e.scope.profiles) or "both profiles"
                lines.append(f"  {e.scope.id} - {e.scope.label} [{where}; {e.basis}]: {e.reason}")
        else:
            lines.append("Quarantine (SPEC 9.6): none")
        labels = active_labels(self)
        if labels:
            lines.append("Labels (SPEC 9.6):")
            lines += [f"  {lab.kind.replace('_', ' ')}: {', '.join(lab.alleles)} ({lab.id}) - {lab.note}"
                      for lab in labels]
        if any(r.target.layer == "interaction" for r in self.results):
            acc = interaction_sign_accuracy(self)
            lines.append(
                f"Known interactions (SPEC 9.5): sign accuracy {len(acc.correct)}/{acc.n_scored} scored; "
                f"{len(acc.unscored)} not measured, {len(acc.quarantined)} quarantined, {len(acc.unmapped)} unmapped. "
                "Read it against the mapping-permutation baseline printed with the ranked tables (C03).")
        if self.meta.get("holdout_unlock"):
            lines.append(f"Hold-out rows read by calibration code; stated reason: {self.meta['holdout_unlock']}")
        lines += [f"Warning: {w}" for w in self.warnings]
        lines += ["", *textwrap.wrap(STANDING_DISCLAIMER, _TEXT_WIDTH)]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.to_text()

    def __repr__(self) -> str:
        counts = ", ".join(f"{k}: {v}" for k, v in self.counts().items())
        return f"<Scoreboard {'+'.join(self.profiles)}: {len(self.results)} rows ({counts})>"


# ---------------------------------------------------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------------------------------------------------
def _coerce(raw: Any) -> tuple[float | None, str]:
    """Value returned by a protocol -> (finite float or None, note). Raises ``TypeError`` for non-scalars."""
    note = ""
    if isinstance(raw, Measurement):
        raw, note = raw.value, raw.note
    if raw is None:
        return None, note
    arr = np.asarray(raw)
    if arr.size != 1 or arr.dtype.kind not in "biuf":
        raise TypeError(f"a protocol metric must be one number or bool, got {type(raw).__name__} of size {arr.size}")
    value = float(arr.reshape(()))
    return (value if math.isfinite(value) else None), note


def _judge(target: Target, value: float | None, note: str, wall_s: float) -> Result:
    if value is None:
        return Result(target, "not measured", None, note, wall_s)
    ok = target.check(value)
    if ok is None:
        return Result(target, "info", value, note, wall_s)
    if target.expected_fail:
        return Result(target, "xpass" if ok else "xfail", value, note, wall_s)
    return Result(target, "pass" if ok else "fail", value, note, wall_s)


def _run_group(rows: Sequence[Target], profile: str, protocols: ProtocolRegistry, *, include_slow: bool,
               calibrated: bool, options: Mapping[str, Any], warnings: list[str]) -> list[Result]:
    test_id, model = rows[0].id, rows[0].model
    spec = protocols.find(test_id, model, profile)
    if spec is None:
        return [Result(t, "not implemented") for t in rows]
    if spec.slow and not include_slow:
        return [Result(t, "not run", note="slow protocol; pass include_slow=True") for t in rows]
    ctx = ProtocolContext(test_id, profile, model, tuple(rows), calibrated, dict(options))
    start = time.perf_counter()
    try:
        measured = spec.fn(ctx)
        if not isinstance(measured, Mapping):
            raise TypeError(f"protocol {spec.name} must return a mapping metric -> value, "
                            f"got {type(measured).__name__}")
        values = {t.metric: _coerce(measured.get(t.metric)) for t in rows}
    except Exception as err:                    # a broken protocol must not take the scoreboard down
        wall = time.perf_counter() - start
        return [Result(t, "error", None, f"{type(err).__name__}: {err}", wall) for t in rows]
    wall = time.perf_counter() - start
    extra = sorted(set(measured) - {t.metric for t in rows})
    if extra:
        warnings.append(f"protocol {spec.name} returned metrics that are not rows of {test_id} ({profile}, {model}): "
                        f"{extra}")
    return [_judge(t, *values[t.metric], wall) for t in rows]


def _split_filter(split: Collection[str]) -> set[str]:
    wanted = {_reg._split(s, "split filter") for s in _reg._as_tuple(split)}
    if not wanted:
        raise ValueError("split must name at least one of 'calibration', 'holdout'")
    return wanted


def run_validation(profile: str = "human", *, tiers: Collection[str] = ("hard", "soft", "info"),
                   split: Collection[str] = ("calibration", "holdout"), ids: Collection[str] | None = None,
                   include_slow: bool = False, calibrated: bool = True, protocols: ProtocolRegistry | None = None,
                   targets: TargetSet | None = None, options: Mapping[str, Any] | None = None) -> Scoreboard:
    """Run the acceptance tests of ``profile`` (``"human"``, ``"mouse"`` or ``"both"``) and return the scoreboard.

    tiers : tiers to include; ``"hard"`` covers ``hard-q``.
    split : ``calibration`` and / or ``holdout``. Rows without a split (unit and control tests, registered
        expected failures, interface checks) are always included. Calibration code must pass
        ``split=("calibration",)``: asking for hold-out rows from inside ``betacell.calibration`` raises
        :class:`HoldoutAccessError` unless it happens inside ``registry.holdout_unlocked(reason)`` (the single
        hold-out run after freezing, SPEC 9.7 step 5).
    ids : restrict to these test ids.
    include_slow : also run protocols registered with ``slow=True`` (Tier F staircases; minutes of CPU).
    calibrated : apply the calibrated overlay of the profile if one exists (protocols read it from their context).
    protocols : protocol registry; default: the modules of :data:`PROTOCOL_MODULES` that exist.
    targets : target set; default ``data/validation/targets.yaml``.
    options : passed to every protocol as ``ctx.options``.
    """
    if profile == "both":
        boards = [run_validation(p, tiers=tiers, split=split, ids=ids, include_slow=include_slow,
                                 calibrated=calibrated, protocols=protocols, targets=targets, options=options)
                  for p in PROFILES]
        return boards[0] + boards[1]
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES} or 'both', got {profile!r}")
    wanted_split = _split_filter(split)
    guarded = _reg._guarded()
    if guarded is not None and wanted_split - {"calibration"}:
        raise HoldoutAccessError(
            f"{guarded} asked for a scoreboard with split {sorted(wanted_split)}: calibration reads "
            "calibration-split rows only (SPEC 9). Pass split=('calibration',), or run the single hold-out pass "
            "after freezing inside `with holdout_unlocked(reason):`.")
    full = targets if targets is not None else _reg._load_all(None)
    if full.purpose == "calibration" and wanted_split - {"calibration"}:
        raise HoldoutAccessError("a calibration view of the targets holds no hold-out rows (SPEC 9)")
    selected = [t for t in full.select(profile=profile, tiers=tiers, ids=ids)
                if t.split == "none" or t.split in wanted_split]
    loaded: tuple[str, ...] = ()
    if protocols is None:
        loaded = load_protocol_modules()
        protocols = _reg.PROTOCOLS
    warnings = [f"protocol registered for {name}, which is not a row of the targets file"
                for name in protocols.unknown(full)]
    groups: dict[tuple[str, str], list[Target]] = {}
    for t in selected:
        groups.setdefault((t.id, t.model), []).append(t)
    results: dict[str, Result] = {}
    for rows in groups.values():
        for res in _run_group(rows, profile, protocols, include_slow=include_slow, calibrated=calibrated,
                              options=options or {}, warnings=warnings):
            results[res.target.key] = res
    meta = {
        "profile": profile, "model_version": model_version(), "targets_sha256": full.sha256,
        "targets_source": full.source, "calibrated": bool(calibrated), "tiers": sorted(_reg._as_tuple(tiers)),
        "split": sorted(wanted_split), "include_slow": bool(include_slow), "protocol_modules": list(loaded),
        "n_protocols": len(protocols), "holdout_unlock": _reg.unlock_reason() or "",
    }
    return Scoreboard([results[t.key] for t in selected], profiles=(profile,), all_targets=full, meta=meta,
                      warnings=warnings)


# ---------------------------------------------------------------------------------------------------------------------
# quarantine and labels (SPEC 9.6)
# ---------------------------------------------------------------------------------------------------------------------
def _effective_row(sb: Scoreboard, row: Target) -> tuple[str, str, Result | None]:
    """(effective status, basis, result) of a target row: this run's verdict if the row was judged, else the
    recorded status (rows of the other profile or outside the run's filters are never judged)."""
    res = sb._by_key.get(row.key)
    if res is None:
        return row.ref_status, "recorded", None
    return res.effective, res.basis, res


def _why(row: Target, status: str, basis: str, res: Result | None) -> str:
    if basis == "measured" and res is not None:
        if res.status == "error":
            return f"{row.id} {row.metric}: protocol error ({res.note})"
        return f"{row.id} {row.metric}: {_fmt(res.value, row.units)} not in {row.range_text} (this run)"
    tag = row.ref_run or "recorded"
    if status == "fail":
        value = f"{_fmt(row.ref, row.units)} not in {row.range_text}" if row.ref is not None else "fails"
        return f"{row.id} {row.metric}: {value} (recorded, {tag})"
    return f"{row.id} {row.metric}: not run (a hard-q row must pass)"


def quarantine_report(sb: Scoreboard) -> tuple[QuarantineEntry, ...]:
    """Active quarantines for the profile(s) of ``sb`` with their reasons (SPEC 9.6).

    A scope is quarantined unless every hard-q row of every test that names it passes. A row judged in this run
    counts with its result; any other row (not implemented, other profile, filtered out) counts with the status
    recorded in ``targets.yaml`` - so before the protocols exist the result is the quarantine list of SPEC 9.6.
    """
    entries = []
    for scope in sb._all.scopes.values():
        if not any(scope.applies(p) for p in sb.profiles):
            continue
        tests: dict[str, None] = {}
        reasons: list[str] = []
        bases: set[str] = set()
        for row in sb._all:
            if row.tier != "hard-q" or scope.id not in row.quarantine:
                continue
            status, basis, res = _effective_row(sb, row)
            if status != "pass":
                tests[row.id] = None
                reasons.append(_why(row, status, basis, res))
                bases.add(basis)
        if tests:
            entries.append(QuarantineEntry(scope, tuple(tests), tuple(reasons),
                                           bases.pop() if len(bases) == 1 else "mixed"))
    return tuple(entries)


def quarantine(sb: Scoreboard) -> set[str]:
    """Ids of the quarantine scopes (modules or named parts of modules, ``targets.yaml: quarantine_scopes``) whose
    hard-q tests do not pass, for the profile(s) of ``sb`` (SPEC 8.4, 9.6). See :func:`quarantine_report`."""
    return {entry.scope.id for entry in quarantine_report(sb)}


def quarantined_alleles(sb: Scoreboard, catalog: Any) -> dict[str, tuple[str, ...]]:
    """Catalog alleles excluded from headline tables by each active quarantine: ``{scope id: allele ids}``.

    Whole-module scope: every allele of the module's genes. Partial scope: every allele with an effect on one of
    the scope's handles (SPEC 9.6: "every gene whose effects target the module's handles") plus the alleles of the
    scope's listed genes and its listed alleles. Combination scopes (they hold only for sets containing all their
    alleles) are not in the result; read them from :func:`quarantine_report`. ``catalog`` is a
    ``betacell.genes.catalog.Catalog`` (duck-typed: ``alleles`` mapping with ``.params``, ``gene_of``).
    """
    out: dict[str, tuple[str, ...]] = {}
    for entry in quarantine_report(sb):
        scope = entry.scope
        if scope.combination:
            continue
        hit = []
        for allele_id, allele in catalog.alleles.items():
            gene = catalog.gene_of(allele_id)
            if scope.whole_module:
                match = gene.module in scope.modules
            else:
                match = (allele_id in scope.alleles or gene.gene in scope.genes
                         or bool(set(scope.handles).intersection(allele.params)))
            if match:
                hit.append(allele_id)
        out[scope.id] = tuple(hit)
    return out


def unvalidated_mechanisms(sb: Scoreboard, catalog: Any = None):
    """The "unvalidated mechanism" table of SPEC 9.6 as a DataFrame: what is excluded from headline tables and
    why. Columns: scope, label, combination, tests, basis, reason, allele, gene, module.

    With a ``catalog`` there is one row per quarantined allele (see :func:`quarantined_alleles`); a combination
    scope gives one row per member allele with ``combination = True`` (only sets containing all of them are
    excluded). Without a catalog there is one row per scope and the allele columns are empty.
    """
    import pandas as pd

    alleles = quarantined_alleles(sb, catalog) if catalog is not None else {}
    records = []
    for entry in quarantine_report(sb):
        scope = entry.scope
        base = {"scope": scope.id, "label": scope.label, "combination": scope.combination,
                "tests": ",".join(entry.tests), "basis": entry.basis, "reason": entry.reason}
        members = scope.alleles if scope.combination else alleles.get(scope.id, ())
        if catalog is None or not members:
            records.append({**base, "allele": "", "gene": "", "module": ",".join(scope.modules)})
            continue
        for allele_id in members:
            gene = catalog.gene_of(allele_id)
            records.append({**base, "allele": allele_id, "gene": gene.gene, "module": gene.module})
    return pd.DataFrame(records, columns=["scope", "label", "combination", "tests", "basis", "reason", "allele",
                                          "gene", "module"])


def active_labels(sb: Scoreboard) -> tuple[Label, ...]:
    """Labels of SPEC 9.6 in force for the profile(s) of ``sb``: ``calibrated_severity`` always;
    ``direction_only`` until every row of its ``until_pass`` tests passes (judged in this run or recorded)."""
    out = []
    for lab in sb._all.labels:
        if not any(lab.applies(p) for p in sb.profiles):
            continue
        if lab.kind == "direction_only" and lab.until_pass:
            rows = [r for test_id in lab.until_pass for r in sb._all.rows(test_id) if r.has_range]
            if rows and all(_effective_row(sb, r)[0] == "pass" for r in rows):
                continue
        out.append(lab)
    return tuple(out)


def interaction_sign_accuracy(sb: Scoreboard, interactions: Sequence[Interaction] | None = None) -> SignAccuracy:
    """Sign accuracy over the known interactions whose loci are mapped and not quarantined (SPEC 9.5 scoring).

    An interaction is *correct* if every one of its ``score_metrics`` rows passed in this run, *wrong* if one
    failed, *unscored* otherwise. It is *quarantined* if its test names an active quarantine scope, if one of its
    alleles is listed in an active (non-combination) scope, or if it contains all alleles of an active combination
    scope. Interactions without an expected sign are not part of the score.
    """
    if interactions is None:
        interactions = _reg.load_interactions()
    active = {e.scope.id: e.scope for e in quarantine_report(sb)}
    buckets: dict[str, list[str]] = {k: [] for k in ("correct", "wrong", "unscored", "quarantined", "unmapped")}
    for inter in interactions:
        if inter.profile not in sb.profiles or inter.sign is None:
            continue
        info = sb._all.tests.get(inter.id)
        alleles = set(inter.allele_ids)
        hit = bool(info and set(info.quarantine) & set(active)) or any(
            alleles.issuperset(s.alleles) if s.combination else bool(alleles.intersection(s.alleles))
            for s in active.values() if s.alleles)
        if not inter.mapped:
            buckets["unmapped"].append(inter.id)
        elif hit:
            buckets["quarantined"].append(inter.id)
        else:
            rows = [r for r in sb.rows(inter.id) if r.target.metric in inter.score_metrics]
            if {r.target.metric for r in rows if r.status == "pass"} >= set(inter.score_metrics):
                buckets["correct"].append(inter.id)
            elif any(r.status == "fail" for r in rows):
                buckets["wrong"].append(inter.id)
            else:
                buckets["unscored"].append(inter.id)
    return SignAccuracy(**{k: tuple(v) for k, v in buckets.items()})
