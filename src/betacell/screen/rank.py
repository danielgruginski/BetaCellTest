"""Ranked tables of a screen with the quarantine filter and confidence labels (SPEC 7.9, 9.6): :func:`rank_tables`.

Five tables are made from a finished run directory:

=================  ==================================================================================
``singles``        single alleles ranked by margin loss (``M11`` against the wild type of the same member)
``synthetic``      SPEC 7.9 table 1: synthetic failures (``P_fail(single) < 0.1``, ``P_fail(set) >= 0.5``)
``synergy``        table 2: mechanistic synergies (robust ``eps_M < 0``; ``synergistic``, ``sign_harmful``)
``rescue``         table 3: rescues and suppressors (robust ``eps_M > 0``)
``failing_sets``   minimal failing sets at ``STD`` (SPEC 7.3 item 4)
=================  ==================================================================================

Every row carries ``labels`` (``quarantined``, ``direction_only``, ``calibrated_severity``), ``caveats``
(``definition_driven``, ``single_assumption``, ``developmental``, ``dose_response``, ``control``, ``clipped``,
``extrapolated``, ``surrogate_discordant``, ``censored``), the confidence fields and a ``section``:

``headline``
    SPEC 7.9: every locus has ``mapping_confidence >= medium``, none is quarantined, no ``clipped`` /
    ``extrapolated`` / ``surrogate_discordant`` flag; for tables 1-3 the call rests on the ensemble and was
    confirmed numerically (SPEC 7.8: "a hit with ``confirmed = False`` must not be reported as a hit").
``exploratory``
    everything else that is not excluded below ("exploratory appendix"); ``why`` gives the reasons.
``unconfirmed``
    a hit of tables 1-3 that the confirmation stage rejected or did not reach (beyond ``top_hits``).
``unvalidated_mechanism``
    a set with a quarantined locus or a quarantined combination (SPEC 9.6), with the quarantine ids in
    ``label_detail``.
``control``
    a set with a sham or decoy locus. Controls are not filtered out anywhere before this point; a control in a
    hit table means the screen's controls failed (tests C01, C02).

**Where the labels come from** - the union of three sources, so that a quarantined allele cannot appear
unlabelled even if one source is stale: (1) the ``labels`` / ``label_detail`` columns the run directory carries
(SPEC 7.9, 8.4.1 item 6); (2) the gene catalog of the run's profile (``Catalog.labels``,
``Catalog.quarantine_ids`` on the alleles of the set); (3) the validation quarantine: the quarantine scopes and
labels that are active in the acceptance scoreboard of the run (``manifest.scoreboard``), or, for a run without
one, the recorded status of ``targets.yaml``, resolved to alleles through the scopes' handles, genes and alleles.

Event times shown for a hit are those of its confirmation (2.5-day steps: 0.08 y); the screen's own event times
(5-day steps: 0.15 y) appear only in ``singles`` and ``failing_sets`` and are named ``t_dx11_screen``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..config import ScreenConfig, config_from_mapping
from ..params import ParamRegistry
from ..provenance import LIMITATIONS, STANDING_DISCLAIMER
from . import epistasis as _epi
from .sensitivity import annotate_summary, run_store
from .space import CONTROL_KINDS, LABEL_KINDS, NOMINAL_MEMBER
from .store import RunStore, table_path, write_table

__all__ = ["TABLE_NAMES", "HIT_TABLES", "SECTIONS", "TABLE_TITLES", "EVENT_TIME_ACCURACY_Y", "RankError",
           "scope_alleles", "validation_caveats", "set_labels", "rank_tables", "headline", "render_tables"]

TABLE_NAMES: tuple[str, ...] = ("singles", "synthetic", "synergy", "rescue", "failing_sets")
#: The three ranked tables of SPEC 7.9 (made from ``summary``; confirmed numerically, SPEC 7.8).
HIT_TABLES: tuple[str, ...] = ("synthetic", "synergy", "rescue")
SECTIONS: tuple[str, ...] = ("headline", "exploratory", "unconfirmed", "unvalidated_mechanism", "control")
TABLE_TITLES: dict[str, str] = {
    "singles": "Single alleles ranked by margin loss (M11 against the wild type of the same member)",
    "synthetic": "Table 1 - synthetic failures at STD (every single tolerated, the set fails)",
    "synergy": "Table 2 - mechanistic synergies (robust eps_M < 0: synergistic, sign_harmful)",
    "rescue": "Table 3 - rescues and suppressors (robust eps_M > 0)",
    "failing_sets": "Minimal failing sets at STD (no failing proper subset)",
}
#: Accuracy of an event time in years (SPEC 4.7): the screen run (5-day steps) and the confirmation (2.5-day).
EVENT_TIME_ACCURACY_Y: dict[str, float] = {"screen": 0.15, "confirmation": 0.08}
_HEADLINE_CONFIDENCE: tuple[str, ...] = ("high", "medium")          # SPEC 7.9: mapping_confidence >= medium
_BLOCKING_FLAGS: tuple[str, ...] = ("clipped", "extrapolated", "surrogate_discordant")
_CARRIED_FLAGS: tuple[str, ...] = ("developmental", "dose_response")
_UNSOURCED_TAGS: tuple[str, ...] = ("ASSUMED", "RECALLED")
_PSEUDO_KINDS: tuple[str, ...] = ("param", "dose")                  # parameter-map and dose-curve pseudo-loci
_QUARANTINED = LABEL_KINDS[0]
_NO_CATALOG = "no catalog"


class RankError(RuntimeError):
    """A run directory cannot be ranked (not a finished run, tables missing)."""


# ---------------------------------------------------------------------------------------------------------------------
# quarantine and labels (SPEC 9.6)
# ---------------------------------------------------------------------------------------------------------------------
def scope_alleles(scope: Any, catalog: Any) -> tuple[str, ...]:
    """Catalog alleles a quarantine scope of ``targets.yaml`` covers (SPEC 9.6), the rule of
    ``validation.runner.quarantined_alleles``: a whole-module scope takes every allele of the module's genes; a
    partial scope every allele with an effect on one of the scope's handles, plus its listed genes and alleles.
    For a combination scope the result is its allele list (the quarantine holds only for sets with all of them)."""
    if scope.combination:
        return tuple(a for a in scope.alleles if a in catalog.alleles)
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
    return tuple(hit)


def validation_caveats(profile: str, catalog: Any, *, scoreboard: Mapping[str, Any] | None = None,
                       calibrated: bool = True) -> tuple[dict[str, list[str]], list[tuple[str, frozenset[str]]], str]:
    """Labels that the validation layer puts on alleles: ``(per allele, combinations, basis)``.

    ``per allele``: ``{allele id: ["quarantined:<scope id>", "direction_only:<label id>", ...]}``;
    ``combinations``: ``[(scope id, alleles)]`` for scopes that quarantine a set only if it holds all of them.
    ``scoreboard``: the ``Scoreboard.to_dict()`` record of the run (``manifest.scoreboard``: active scope ids
    under ``quarantine``, label ids under ``labels``); None uses the recorded status of ``targets.yaml`` (a
    scoreboard in which no row was judged). ``basis`` says which: ``"run scoreboard"`` or ``"recorded status"``.
    """
    from ..validation.registry import load_targets

    targets = load_targets()
    basis = "run scoreboard"
    if scoreboard is None or "quarantine" not in scoreboard:
        from ..validation.runner import run_validation

        scoreboard = run_validation(profile, ids=(), calibrated=calibrated).to_dict()
        basis = "recorded status"
    per_allele: dict[str, list[str]] = {}
    combinations: list[tuple[str, frozenset[str]]] = []
    for scope_id in scoreboard.get("quarantine", ()):
        scope = targets.scopes.get(scope_id)
        if scope is None or not scope.applies(profile):
            continue
        alleles = scope_alleles(scope, catalog)
        if scope.combination:
            combinations.append((scope_id, frozenset(alleles)))
            continue
        for allele in alleles:
            per_allele.setdefault(allele, []).append(f"{_QUARANTINED}:{scope_id}")
    active = set(scoreboard.get("labels", ()))
    for label in targets.labels:
        if label.id in active and label.applies(profile):
            for allele in label.alleles:
                per_allele.setdefault(allele, []).append(f"{label.kind}:{label.id}")
    return per_allele, combinations, basis


def _alleles(loci: Iterable[str]) -> list[str]:
    """Allele ids of locus ids (``allele@zygosity``; pseudo-loci have no zygosity)."""
    return [str(l).split("@", 1)[0] for l in loci]


def set_labels(loci: Sequence[str], run_detail: Sequence[str] = (), *, catalog: Any = None,
               validation: tuple[dict[str, list[str]], list[tuple[str, frozenset[str]]], str] | None = None,
               ) -> tuple[str, list[str]]:
    """Labels of a set of loci from every source: ``(kinds, detail)``.

    ``kinds``: comma-separated subset of ``quarantined, direction_only, calibrated_severity`` (the ``labels``
    column); ``detail``: ``"<kind>:<locus, quarantine or label id>"``, de-duplicated, in the order run directory,
    catalog, validation. ``run_detail``: the ``label_detail`` of the set's genotype in the run directory.
    """
    detail: dict[str, None] = dict.fromkeys(str(d) for d in run_detail)
    alleles = _alleles(loci)
    if catalog is not None:
        known = [a for a in alleles if a in catalog.alleles]
        for locus, allele in zip(loci, alleles):
            if allele in catalog.alleles:
                for kind in catalog.labels(allele):
                    detail.setdefault(f"{kind}:{locus}")
        for quarantine_id in catalog.quarantine_ids(known):
            detail.setdefault(f"{_QUARANTINED}:{quarantine_id}")
    if validation is not None:
        per_allele, combinations, _ = validation
        for allele in alleles:
            for entry in per_allele.get(allele, ()):
                detail.setdefault(entry)
        members = set(alleles)
        for scope_id, needed in combinations:
            if needed and members.issuperset(needed):
                detail.setdefault(f"{_QUARANTINED}:{scope_id}")
    kinds = [k for k in LABEL_KINDS if any(d.startswith(k + ":") for d in detail)]
    return ",".join(kinds), list(detail)


# ---------------------------------------------------------------------------------------------------------------------
# run directory access
# ---------------------------------------------------------------------------------------------------------------------
class _Run:
    """The tables of a finished run directory, read once."""

    def __init__(self, run_dir: str | Path, catalog: Any, scoreboard: Mapping[str, Any] | None) -> None:
        root = Path(run_dir)
        if table_path(root / "evals") is None:
            raise RankError(f"{root}: no evals table; run_screen has not finished here")
        self.store = run_store(root)
        self.manifest = self.store.read_manifest()
        if self.manifest is None:
            raise RankError(f"{root}: no manifest.json; not a screen run directory")
        self.cfg: ScreenConfig = config_from_mapping(self.manifest["config"])
        self.profile = self.cfg.run.profile
        self.genotypes = self.store.read("genotypes").set_index("genotype_id")
        self.evals = self.store.read("evals")
        self.registry = ParamRegistry.load(self.profile, calibrated=self.cfg.run.calibrated)
        alleles = {a for loci in self.genotypes["loci"] for a in _alleles(loci)}
        self.catalog = catalog
        if self.catalog is None and self.cfg.panel != "toy":
            from ..genes.catalog import load_catalog

            self.catalog = load_catalog(registry=self.registry)
        if self.catalog is not None and not alleles.intersection(self.catalog.alleles):
            self.catalog = None                             # no catalog allele in this run (explicit-effect loci)
        self.validation = None
        if self.catalog is not None:
            record = scoreboard if scoreboard is not None else self.manifest.get("scoreboard")
            self.validation = validation_caveats(self.profile, self.catalog, scoreboard=record,
                                                 calibrated=self.cfg.run.calibrated)
        self._nominal = (self.evals[self.evals["member_id"] == NOMINAL_MEMBER]
                         .drop_duplicates("genotype_id").set_index("genotype_id"))
        self._members = self.evals[self.evals["member_id"] >= 0]
        self._wt_dediff = self._members[self._members["order"] == 0].drop_duplicates("member_id") \
            .set_index("member_id")["L_dediff_60"].to_dict()
        if "WT" in self._nominal.index:
            self._wt_dediff[NOMINAL_MEMBER] = float(self._nominal.at["WT", "L_dediff_60"])

    # ---- per set
    def loci(self, set_id: str) -> list[str]:
        return list(self.genotypes.at[set_id, "loci"])

    def labels(self, set_id: str) -> tuple[str, list[str]]:
        row = self.genotypes.loc[set_id]
        return set_labels(self.loci(set_id), row.get("label_detail", ()), catalog=self.catalog,
                          validation=self.validation)

    def flags(self, set_id: str) -> list[str]:
        text = str(self.genotypes.at[set_id, "flags"])
        return [f for f in text.split(",") if f]

    def dominant_loss(self, set_id: str) -> str:
        """Dominant term of the loss decomposition of SPEC 5.1 at the ``STD`` horizon: the nominal individual's
        if the set was evaluated there, else the most frequent one over the members; ``""`` if not evaluated."""
        if set_id in self._nominal.index:
            return _dominant(self._nominal.loc[[set_id]], self._wt_dediff)[0]
        rows = self._members[self._members["genotype_id"] == set_id]
        if rows.empty:
            return ""
        names, counts = np.unique(_dominant(rows, self._wt_dediff), return_counts=True)
        return str(names[np.lexsort((names, -counts))[0]])

    def unsourced(self, set_id: str) -> str:
        """The ``ASSUMED`` / ``RECALLED`` magnitudes behind a set (SPEC 7.9): ``"allele: param x0.7 [ASSUMED]"``
        per effect of its catalog alleles at their zygosity; ``"no catalog"`` for loci with explicit effects."""
        if self.catalog is None:
            return _NO_CATALOG
        out = []
        for locus in self.loci(set_id):
            allele_id, _, zygosity = str(locus).partition("@")
            if allele_id not in self.catalog.alleles or zygosity not in ("het", "hom"):
                continue
            for effect, magnitude in self.catalog.allele(allele_id).effects_at(zygosity):
                tag = effect.provenance.tag.value
                if tag in _UNSOURCED_TAGS:
                    symbol = {"scale": "x", "shift": "+", "set": "="}[effect.kind]
                    out.append(f"{allele_id}: {effect.param} {symbol}{magnitude.median:g} [{tag}]")
        return "; ".join(out)


def _dominant(rows: pd.DataFrame, wt_dediff: Mapping[int, float]) -> np.ndarray:
    """Dominant loss term per ``evals`` row (``organism.readouts.loss_decomposition``: the most negative of
    ``ln(B/B_wt)``, ``ln`` of the differentiated-fraction ratio, ``ln`` of the per-cell secretion ratio; "none" if
    none is negative), from the loss columns at the horizon."""
    from ..organism.readouts import LOSS_COMPONENTS

    wt = np.array([wt_dediff.get(int(m), 0.0) for m in rows["member_id"]], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.stack([np.log(1.0 - rows["L_death_60"].to_numpy(dtype=np.float64)),
                          np.log(1.0 - rows["L_dediff_60"].to_numpy(dtype=np.float64)) - np.log(1.0 - wt),
                          np.log(1.0 - rows["L_func_60"].to_numpy(dtype=np.float64))])
    terms = np.nan_to_num(terms, nan=0.0, neginf=-np.inf, posinf=np.inf)
    labels = np.array(LOSS_COMPONENTS, dtype=object)[np.argmin(terms, axis=0)]
    return np.where(terms.min(axis=0) < 0.0, labels, "none")


# ---------------------------------------------------------------------------------------------------------------------
# rows -> sections
# ---------------------------------------------------------------------------------------------------------------------
def _annotate(run: _Run, frame: pd.DataFrame, table: str) -> pd.DataFrame:
    """Add ``loci``, ``labels``, ``label_detail``, ``caveats``, ``confidence``, ``min_evidence``,
    ``dominant_loss``, ``unsourced_magnitudes``, ``profile``, ``section`` and ``why`` to the rows of a table
    (``frame`` has ``set_id``; hit tables also ``basis``, ``confirmation``, ``definition_driven``,
    ``single_assumption``)."""
    records = []
    for row in frame.to_dict(orient="records"):
        set_id = row["set_id"]
        geno = run.genotypes.loc[set_id]
        labels, detail = run.labels(set_id)
        flags = run.flags(set_id)
        kinds = set(str(geno.get("kinds", "")).split(","))
        confidence = str(geno.get("min_mapping", ""))
        caveats = [f for f in (*_BLOCKING_FLAGS, *_CARRIED_FLAGS) if f in flags]
        if "dx11_rule=renal" in flags or bool(row.get("definition_driven", False)):
            caveats.append("definition_driven")
        if bool(row.get("single_assumption", False)):
            caveats.append("single_assumption")
        if int(row.get("censored_flag", 0)) != 0:
            caveats.append("censored")
        why = []
        is_control = bool(kinds.intersection(CONTROL_KINDS)) or "control" in flags
        if is_control:
            caveats.append("control")
            why.append("control locus")
        if _QUARANTINED in labels.split(","):
            why.append("quarantined: " + ", ".join(d.split(":", 1)[1] for d in detail
                                                    if d.startswith(_QUARANTINED + ":")))
        confirmation = str(row.get("confirmation", ""))
        if table in HIT_TABLES and confirmation != "confirmed":
            why.append("not confirmed numerically" if confirmation == "not_confirmed" else
                       "confirmation not run for this hit")
        soft = []
        if confidence and confidence not in _HEADLINE_CONFIDENCE:
            soft.append(f"mapping_confidence={confidence}")
        soft.extend(f for f in _BLOCKING_FLAGS if f in flags)
        if table in HIT_TABLES and str(row.get("basis", "")) != "ensemble":
            soft.append("nominal individual only (no ensemble)")
        why.extend(soft)
        if is_control:
            section = "control"
        elif _QUARANTINED in labels.split(","):
            section = "unvalidated_mechanism"
        elif table in HIT_TABLES and confirmation != "confirmed":
            section = "unconfirmed"
        elif soft:
            section = "exploratory"
        else:
            section = "headline"
        records.append({"loci": run.loci(set_id), "labels": labels, "label_detail": detail,
                        "caveats": ",".join(dict.fromkeys(caveats)), "confidence": confidence or "ungraded",
                        "min_evidence": str(geno.get("min_evidence", "")),
                        "dominant_loss": run.dominant_loss(set_id), "unsourced_magnitudes": run.unsourced(set_id),
                        "profile": run.profile, "section": section, "why": "; ".join(why)})
    extra = pd.DataFrame(records, columns=["loci", "labels", "label_detail", "caveats", "confidence", "min_evidence",
                                           "dominant_loss", "unsourced_magnitudes", "profile", "section", "why"])
    drop = [c for c in extra.columns if c in frame.columns]
    out = pd.concat([frame.drop(columns=drop).reset_index(drop=True), extra], axis=1)
    for column in ("loci", "label_detail"):
        out[column] = pd.Series(list(out[column]), dtype=object)
    return out


def _ranked(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows in section order (stable inside a section) with ``rank`` counted inside each section."""
    order = {name: i for i, name in enumerate(SECTIONS)}
    frame = frame.assign(_s=frame["section"].map(order)).sort_values("_s", kind="stable").drop(columns="_s")
    frame = frame.reset_index(drop=True)
    frame.insert(0, "rank", frame.groupby("section", sort=False).cumcount() + 1)
    return frame


# ---------------------------------------------------------------------------------------------------------------------
# the tables
# ---------------------------------------------------------------------------------------------------------------------
_HIT_COLUMNS = ("set_id", "order", "phenotype", "median", "q05", "q95", "P_syn", "P_res", "P_fail", "P_fail_single",
                "P_synthetic", "P_sign_harmful", "class_mode", "class_freq", "n_members", "n_censored", "robust",
                "basis", "nominal_eps", "nominal_class", "top3_prcc", "single_assumption", "single_assumption_by",
                "sign_stability", "definition_driven")
_CONFIRM_COLUMNS = ("confirmed", "same_class", "M_set_confirm", "eps_M_confirm", "class_confirm", "t_dx7_confirm",
                    "t_dx11_confirm", "K_confirm", "dt_confirm")


def _hit_table(run: _Run, name: str, candidates: pd.DataFrame, confirmation: pd.DataFrame) -> pd.DataFrame:
    frame = candidates.reindex(columns=[c for c in _HIT_COLUMNS if c in candidates.columns]).copy()
    for column, default in (("single_assumption_by", ""), ("sign_stability", np.nan)):
        if column not in frame.columns:
            frame[column] = default
    conf = confirmation[confirmation["table"] == name].drop_duplicates("set_id").set_index("set_id") \
        if len(confirmation) else pd.DataFrame(columns=list(_CONFIRM_COLUMNS))
    found = frame["set_id"].isin(conf.index).to_numpy()
    for column in _CONFIRM_COLUMNS:
        values = conf[column].reindex(frame["set_id"]).to_numpy() if column in conf.columns else None
        if column in ("confirmed", "same_class"):
            frame[column] = np.where(found, np.asarray(values, dtype=object) == True, False) if values is not None \
                else False                                                   # noqa: E712 (object array compare)
        else:
            frame[column] = values if values is not None else np.nan
    frame["confirmed"] = frame["confirmed"].astype(bool)
    frame["same_class"] = frame["same_class"].astype(bool)
    frame["confirmation"] = np.where(~found, "not_run", np.where(frame["confirmed"], "confirmed", "not_confirmed"))
    return _ranked(_annotate(run, frame, name))


def _singles_table(run: _Run) -> pd.DataFrame:
    """Single alleles by margin loss. ``dM11`` etc. are differences to the wild type of the SAME member; the
    ensemble columns are quantiles over the members in which neither margin is censored."""
    geno = run.genotypes
    kinds = geno["kinds"].astype(str) if "kinds" in geno.columns else pd.Series("", index=geno.index)
    single_ids = [g for g in geno.index[geno["order"] == 1] if kinds.at[g] not in _PSEUDO_KINDS]
    columns = ["set_id", "locus", "M11", "c11", "dM11", "dM7", "dM_imm", "n_members", "n_censored", "dM11_median",
               "dM11_q05", "dM11_q95", "P_fail", "t_dx11_screen", "class", "censored_flag", "loss"]
    if not single_ids:
        return _ranked(_annotate(run, pd.DataFrame(columns=columns), "singles"))
    nominal, members = run._nominal, run._members
    wt_nominal = nominal.loc["WT"] if "WT" in nominal.index else None
    wt_members = members[members["order"] == 0].drop_duplicates("member_id").set_index("member_id")
    by_set = {g: part.drop_duplicates("member_id").set_index("member_id")
              for g, part in members[members["genotype_id"].isin(single_ids)].groupby("genotype_id", sort=False)}
    records = []
    for set_id in single_ids:
        rec: dict[str, Any] = {"set_id": set_id, "locus": geno.at[set_id, "loci"][0]}
        row = nominal.loc[set_id] if set_id in nominal.index else None
        for column in ("M11", "c11", "class"):
            rec[column] = row[column] if row is not None else ({"class": ""}.get(column, np.nan))
        rec["t_dx11_screen"] = float(row["t_dx11"]) if row is not None else np.nan
        for ph in ("M11", "M7", "M_imm"):
            rec[f"d{ph}"] = float(row[ph] - wt_nominal[ph]) if row is not None and wt_nominal is not None else np.nan
        part = by_set.get(set_id)
        rec["n_members"] = 0 if part is None else int(len(part))
        rec.update({"n_censored": 0, "dM11_median": np.nan, "dM11_q05": np.nan, "dM11_q95": np.nan, "P_fail": np.nan})
        if part is not None and len(part):
            wt = wt_members.reindex(part.index)
            exact = (part["c11"].to_numpy() == 0) & (wt["c11"].to_numpy() == 0)
            delta = (part["M11"].to_numpy(dtype=np.float64) - wt["M11"].to_numpy(dtype=np.float64))[exact]
            rec["n_censored"] = int((~exact).sum())
            if delta.size:
                rec["dM11_q05"], rec["dM11_median"], rec["dM11_q95"] = np.quantile(delta, [0.05, 0.5, 0.95])
            rec["P_fail"] = float(part["t_dx11"].notna().mean())
        elif row is not None:
            rec["P_fail"] = float(not np.isnan(row["t_dx11"]))
        rec["censored_flag"] = int(row["c11"]) if row is not None else 0
        rec["loss"] = rec["dM11_median"] if np.isfinite(rec["dM11_median"]) else rec["dM11"]
        records.append(rec)
    frame = pd.DataFrame(records, columns=columns)
    frame["censored_flag"] = frame["censored_flag"].fillna(0).astype(int)
    frame = frame.sort_values(["loss", "set_id"], kind="stable", na_position="last", ignore_index=True)
    out = _annotate(run, frame, "singles")
    return _ranked(out.drop(columns=["censored_flag", "loss"]))


def _failing_table(run: _Run, confirmation: pd.DataFrame) -> pd.DataFrame:
    """Minimal failing sets of the screen (``failing_sets``), lowest order and lowest ``M11`` first, with the
    confirmation of those that are among the confirmed hits of table 1."""
    failing = run.store.read("failing_sets") if run.store.has("failing_sets") else pd.DataFrame()
    columns = ["set_id", "order", "M11", "t_dx11_screen", "n_subsets", "n_evaluated", "complete", "confirmation",
               "t_dx11_confirm"]
    if failing.empty:
        return _ranked(_annotate(run, pd.DataFrame(columns=columns), "failing_sets"))
    frame = failing.rename(columns={"t_dx11": "t_dx11_screen"}).drop(columns=["loci", "labels"], errors="ignore")
    conf = confirmation[confirmation["table"] == "synthetic"].drop_duplicates("set_id").set_index("set_id") \
        if len(confirmation) else pd.DataFrame(columns=["confirmed", "t_dx11_confirm"])
    found = frame["set_id"].isin(conf.index).to_numpy()
    confirmed = conf["confirmed"].reindex(frame["set_id"]).to_numpy() if len(conf) else np.zeros(len(frame))
    frame["confirmation"] = np.where(~found, "not_run", np.where(np.asarray(confirmed, dtype=object) == True,
                                                                  "confirmed", "not_confirmed"))   # noqa: E712
    frame["t_dx11_confirm"] = conf["t_dx11_confirm"].reindex(frame["set_id"]).to_numpy() if len(conf) else np.nan
    frame = frame.sort_values(["order", "M11", "set_id"], kind="stable", ignore_index=True)
    return _ranked(_annotate(run, frame[columns], "failing_sets"))


def rank_tables(run_dir: str | Path, *, catalog: Any = None, scoreboard: Any = None, annotate: bool = True,
                write: bool = True) -> dict[str, pd.DataFrame]:
    """The ranked tables of a finished run with quarantine filter and confidence labels (SPEC 7.9, 8.4).

    Returns ``{"singles", "synthetic", "synergy", "rescue", "failing_sets"}`` (module docstring). Every table
    has ``rank`` (inside its section), ``set_id``, ``loci``, ``labels``, ``label_detail``, ``caveats``,
    ``confidence``, ``min_evidence``, ``dominant_loss``, ``unsourced_magnitudes``, ``profile``, ``section`` and
    ``why``; rows are ordered by section (:data:`SECTIONS`), then by the table's ranking. :func:`headline`
    selects the headline rows; :func:`render_tables` prints all of it with the scoreboard and the disclaimer.

    ``catalog``: the gene catalog of the run's profile (default: the packaged one, for runs on a catalog panel).
    ``scoreboard``: a ``validation.runner.Scoreboard`` (or its ``to_dict()``) to take the active quarantines
    from; default the one recorded in the run manifest, else the recorded status of ``targets.yaml``.
    ``annotate``: fill ``summary.top3_prcc`` / ``single_assumption`` first if the run has an ensemble
    (``screen.sensitivity.annotate_summary``; the annotated summary is written back with ``write``).
    ``write``: store the tables as ``tables/<name>.csv`` in the run directory (SPEC 7.9).
    """
    record = scoreboard.to_dict() if hasattr(scoreboard, "to_dict") else scoreboard
    run = _Run(run_dir, catalog, record)
    store = run.store
    for name in ("summary", "genotypes"):
        if not store.has(name):
            raise RankError(f"{store.root}: table {name} is missing; run_screen has not finished here")
    summary = store.read("summary")
    if annotate and len(summary) and (summary["basis"] == "ensemble").any():
        summary = annotate_summary(store.root, write=write)
    confirmation = store.read("confirmation") if store.has("confirmation") else pd.DataFrame()
    cfg = run.cfg
    candidates = _epi.candidate_tables(summary, relevance=cfg.relevance, p_robust=cfg.p_robust,
                                       p_fail_single_max=cfg.p_fail_single_max, p_fail_set_min=cfg.p_fail_set_min)
    tables = {"singles": _singles_table(run)}
    for name in HIT_TABLES:
        tables[name] = _hit_table(run, name, candidates[name], confirmation)
    tables["failing_sets"] = _failing_table(run, confirmation)
    if write:
        for name, frame in tables.items():
            write_table(frame, store.root / "tables" / name, fmt="csv")
    return tables


def headline(table: pd.DataFrame) -> pd.DataFrame:
    """The headline rows of a ranked table (SPEC 7.9): no quarantined, low-confidence, clipped, extrapolated,
    unconfirmed or control row."""
    return table[table["section"] == "headline"].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------------
# text rendering
# ---------------------------------------------------------------------------------------------------------------------
_SHOWN: dict[str, tuple[str, ...]] = {
    "singles": ("rank", "locus", "dM11", "dM11_median", "dM11_q05", "dM11_q95", "dM7", "P_fail", "class",
                "dominant_loss", "confidence", "labels", "caveats"),
    "synthetic": ("rank", "set_id", "P_fail", "P_fail_single", "median", "confirmation", "t_dx11_confirm",
                  "dominant_loss", "confidence", "labels", "caveats"),
    "synergy": ("rank", "set_id", "median", "q05", "q95", "P_syn", "class_mode", "confirmation", "t_dx11_confirm",
                "top3_prcc", "dominant_loss", "confidence", "labels", "caveats"),
    "rescue": ("rank", "set_id", "median", "q05", "q95", "P_res", "class_mode", "confirmation", "top3_prcc",
               "confidence", "labels", "caveats"),
    "failing_sets": ("rank", "set_id", "order", "M11", "t_dx11_screen", "confirmation", "t_dx11_confirm",
                     "dominant_loss", "confidence", "labels", "caveats"),
}
_SECTION_TITLES = {
    "headline": "headline",
    "exploratory": "exploratory appendix (low mapping confidence, clipped / extrapolated, or nominal only)",
    "unconfirmed": "not confirmed numerically - NOT to be reported as hits (SPEC 7.8)",
    "unvalidated_mechanism": "unvalidated mechanism - quarantined (SPEC 9.6)",
    "control": "CONTROL LOCI - must show no effect; a control among hits means the controls failed",
}


def _scoreboard_lines(manifest: Mapping[str, Any]) -> list[str]:
    acceptance = manifest.get("acceptance") or {}
    record = manifest.get("scoreboard") or {}
    lines = [f"Model version {manifest.get('model_version', '?')} ({manifest.get('equations_version', '?')}), "
             f"profile {manifest.get('profile', '?')}, run {manifest.get('run_id', '?')}"]
    if not acceptance.get("applied", False):
        lines.append("Acceptance scoreboard: not applied - " + str(acceptance.get("note", "no model behind the run")))
        return lines
    gate = str(acceptance.get("gate", "?")).upper()
    override = f"; run under the override require_acceptance = {acceptance.get('required')!r}" \
        if acceptance.get("override") else ""
    lines.append(f"Acceptance scoreboard: gate {gate}{override}; hard failures: "
                 f"{', '.join(acceptance.get('hard_failures', [])) or 'none'}; hard rows not judged: "
                 f"{acceptance.get('n_hard_unverified', 0) + acceptance.get('n_hard_missing', 0)}")
    if record.get("counts"):
        lines.append("  rows by status: " + ", ".join(f"{k} {v}" for k, v in record["counts"].items()))
    if record.get("quarantine"):
        lines.append("  active quarantines: " + ", ".join(record["quarantine"]))
    return lines


def _format(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    shown = frame[[c for c in columns if c in frame.columns]].copy()
    for column in shown.columns:
        if pd.api.types.is_float_dtype(shown[column]):
            shown[column] = shown[column].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    return shown.to_string(index=False)


def render_tables(run_dir: str | Path, tables: Mapping[str, pd.DataFrame] | None = None, *, top: int = 50,
                  **kwargs: Any) -> str:
    """The ranked tables of a run as text (SPEC 7.9): the standing disclaimer, the acceptance scoreboard of the
    model version, then every table with its sections - headline first, then the exploratory appendix, the
    unconfirmed hits, the unvalidated-mechanism table and the controls. The ``labels`` and ``caveats`` columns
    are printed with every row. ``tables``: the result of :func:`rank_tables` (computed with ``kwargs`` if not
    given); ``top``: rows shown per section."""
    tables = rank_tables(run_dir, **kwargs) if tables is None else tables
    manifest = RunStore(run_dir).read_manifest() or {}
    out = [STANDING_DISCLAIMER, "", *_scoreboard_lines(manifest), ""]
    out.append("Limitations: " + " ".join(LIMITATIONS))
    out.append(f"Event times: confirmation runs +-{EVENT_TIME_ACCURACY_Y['confirmation']:g} y; columns named "
               f"*_screen +-{EVENT_TIME_ACCURACY_Y['screen']:g} y (SPEC 4.7).")
    for name in TABLE_NAMES:
        table = tables[name]
        out += ["", "=" * 100, f"{TABLE_TITLES[name]} - profile {manifest.get('profile', '?')}", "=" * 100]
        if table.empty:
            out.append("(no rows)")
            continue
        for section in SECTIONS:
            part = table[table["section"] == section]
            if part.empty:
                if section == "headline":
                    out += ["", "-- headline: no row --"]
                continue
            out += ["", f"-- {_SECTION_TITLES[section]}: {len(part)} row(s) --", _format(part.head(top), _SHOWN[name])]
            if len(part) > top:
                out.append(f"... {len(part) - top} more")
            if section not in ("headline", "control"):
                reasons = part["why"].head(top)
                out += [f"   {rank:>3}: {why}" for rank, why in zip(part["rank"].head(top), reasons) if why]
            unsourced = [f"   {rank:>3}: {text}" for rank, text in zip(part["rank"].head(top),
                                                                       part["unsourced_magnitudes"].head(top))
                         if text and text != _NO_CATALOG]
            if unsourced:
                out += ["   ASSUMED / RECALLED magnitudes involved:", *unsourced]
    return "\n".join(out) + "\n"
