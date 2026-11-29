"""Screen runner (SPEC 7.2-7.5, 8.4, 8.5): stage plans, chunked parallel evaluation, deduplication, resume.

The runner knows neither genes nor equations. Everything model-specific is behind a :class:`ScreenBackend` that is
injected (SPEC 10, U6): which loci the panel has, how a set of loci in an ensemble member becomes a parameter row,
and how parameter rows are evaluated. :class:`EffectBackend` serves loci with explicit effects and any
:class:`~betacell.types.Evaluator`; :class:`ToyBackend` is that with the toy kernel and a panel made from the
registry's gene handles; :class:`CatalogBackend` serves the panels of the gene catalog, composed by
``genes.compose``. The gene layer and the engine are imported lazily, inside the methods that need them, and only
through their SPEC 8.4 signatures.

Stages (SPEC 7.3; internal ids in brackets):

* ``N``  nominal individual: wild type, singles, all sets up to ``max_order``, dose-response curve points;
  ``[P]`` the parameter-space map of SPEC 7.4 when ``parameter_map`` is on;
* ``E``  every ensemble member: wild type, singles, and the pairs selected from stage N (7.3 item 2);
* ``T``  nominal triples selected by 7.3 item 3; ``[TE]`` flagged triples (with the pairs they need) in every
  member, when stage E is part of the run;
* ``B``  ``[B4] .. [B<beam_max_order>]`` beam expansion to minimal failing sets (7.3 item 4);
* ``[C]`` numerical confirmation of the reported hits (SPEC 7.7, 7.8): after the tables are written, the
  ``top_hits`` first sets of each candidate table are evaluated again in the nominal individual, with all their
  subsets, at the confirmation numerics (step ``confirm_dt_factor`` x the run's step: 2.5 days; ``K_confirm``
  classes; ``confirm_extra_rounds`` more bisection rounds). The ``confirmation`` table holds both sets of numbers.

How a stage runs. Its *plan* (one row per genotype x member, written to ``plan/<stage>``) is a deterministic
function of the config, the backend and the results of earlier stages. Every plan row is composed once to get its
parameter-row key ``sha256(row key of the composed row, row key of the member's wild-type row)``; rows with equal
keys are simulated once (SPEC 7.5: two alleles that compose to the same vector). The distinct rows are cut into
chunks of ``chunk_rows``; chunk ``i`` of a stage is a pure function of (config, stage, ``i``) and writes one part
file atomically. Resume skips existing parts. Results do not depend on worker count, chunk size or chunk order
(test N08): the evaluator is batch independent and all randomness comes from named streams of the run seed.
"""
from __future__ import annotations

import abc
import hashlib
import itertools
import math
import multiprocessing
import os
import shutil
import time
from concurrent.futures import Executor, ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from .. import rng as _rng
from ..cache import cache_key
from ..config import ScreenConfig, config_hash, run_dir
from ..params import ParamRegistry, ParamSet, model_version
from ..types import EvalResult, Evaluator
from . import controls as _controls
from . import epistasis as _epi
from .space import (IMMUNE_MODULES, LABEL_KINDS, NOMINAL_MEMBER, Composed, LocusDraws, ParamEffect, ScreenLocus,
                    beam_children, beam_select, canonical_set, compose_effects, dose_response_loci, enumerate_sets,
                    genotype_id,
                    minimal_failing_sets, parameter_loci, sample_locus_draws, select_pairs, select_triples,
                    shared_params)
from .store import TABLES, RunStore, build_manifest, frame_hash

__all__ = ["ScreenError", "ScreenBackend", "EffectBackend", "ToyBackend", "CatalogBackend", "toy_panel",
           "resolve_backend",
           "stage_ids", "run_screen", "run_chunk", "screen_status", "PLAN_COLUMNS", "CONFIRMATION_COLUMNS"]

_THREAD_VARS: tuple[str, ...] = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_STAGE_MAP, _STAGE_TRIPLE_ENSEMBLE, _STAGE_CONFIRM = "P", "TE", "C"
#: A locus that changes the start value of cell number is a developmental defect taken as an input, not a simulated
#: mechanism (SPEC 5.1, 6.6): its genotypes carry the flag ``developmental`` in the ``genotypes`` table.
_START_VALUE = "init.B0"
_ENSEMBLE_STAGES: tuple[str, ...] = ("E", _STAGE_TRIPLE_ENSEMBLE)
_EVIDENCE_ORDER: tuple[str, ...] = ("A", "B", "C", "D")                         # best -> worst
_MAPPING_ORDER: tuple[str, ...] = ("high", "medium", "low", "unknown")          # best -> worst
_TOY_HET, _TOY_HOM, _TOY_GSD = 0.7, 0.4, 1.3            # toy panel: multipliers of a scalable handle
_TOY_SHIFT_HET, _TOY_SHIFT_HOM = 0.1, 0.2               # ... increments of a handle whose default is 0
#: Columns of a stage plan.
PLAN_COLUMNS: tuple[str, ...] = ("row", "stage", "genotype_id", "member_id", "order", "loci", "modules", "tag",
                                 "immune", "param_key", "rep", "chunk", "K", "dt", "compose_clipped",
                                 "compose_extrapolated", "dx11_rule")


#: Columns of the ``confirmation`` table (SPEC 7.8, 7.9): one row per (candidate table, hit). ``*_confirm`` are the
#: values at the confirmation numerics ``dt_confirm`` / ``K_confirm`` / ``rounds_confirm``; event times are those at
#: ``STD`` in the nominal individual (NaN = no event). ``confirmed``: the hit stays in its table at those numerics.
CONFIRMATION_COLUMNS: tuple[str, ...] = (
    "table", "rank", "set_id", "order", "phenotype", "labels", "dt", "K", "dt_confirm", "K_confirm", "rounds_confirm",
    "M_set", "M_set_confirm", "eps_M", "eps_M_confirm", "class", "class_confirm", "synthetic", "synthetic_confirm",
    "t_dx7", "t_dx7_confirm", "t_dx11", "t_dx11_confirm", "same_class", "confirmed")


class ScreenError(RuntimeError):
    """A screen cannot be planned, run or resumed as asked."""


# ---------------------------------------------------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------------------------------------------------
class ScreenBackend(abc.ABC):
    """What the runner needs from the gene layer and the kernel. Must be picklable (worker processes) and
    deterministic: the same call gives bitwise the same rows in the parent and in every worker."""

    @abc.abstractmethod
    def registry(self, cfg: ScreenConfig) -> ParamRegistry:
        """Registry of the run's profile."""

    @abc.abstractmethod
    def loci(self, cfg: ScreenConfig) -> Sequence[ScreenLocus]:
        """Loci of ``cfg.panel`` at their screen zygosity, restricted to ``cfg.loci`` if that is not empty."""

    @abc.abstractmethod
    def n_members(self, cfg: ScreenConfig) -> int:
        """Number of accepted ensemble members (ids ``0 .. n - 1``)."""

    @abc.abstractmethod
    def base(self, cfg: ScreenConfig, member_ids: np.ndarray) -> ParamSet:
        """Wild-type parameter rows of the given members (:data:`NOMINAL_MEMBER` = the nominal individual)."""

    @abc.abstractmethod
    def compose(self, cfg: ScreenConfig, sets: Sequence[tuple[ScreenLocus, ...]],
                member_ids: np.ndarray) -> Composed:
        """Parameter rows of ``sets[i]`` in member ``member_ids[i]`` with the flags of SPEC 6.4."""

    @abc.abstractmethod
    def evaluate(self, cfg: ScreenConfig, p: ParamSet, *, member_ids: np.ndarray, K: int,
                 immune: np.ndarray) -> EvalResult:
        """One :class:`EvalResult` row per parameter row (SPEC 7.2); batch independent."""

    @abc.abstractmethod
    def fingerprint(self, cfg: ScreenConfig) -> str:
        """Hash of everything that defines the results besides the config; a resume refuses a different one."""

    def control_loci(self, cfg: ScreenConfig) -> Sequence[ScreenLocus]:
        """Sham and decoy alleles added to every screen (SPEC 7.7)."""
        return _controls.control_loci(self.registry(cfg))

    def map_loci(self, cfg: ScreenConfig) -> Sequence[ScreenLocus]:
        """Pseudo-loci of the parameter-space map (SPEC 7.4)."""
        return parameter_loci(self.registry(cfg), cfg.map_levels)

    def known_pairs(self, cfg: ScreenConfig) -> frozenset[frozenset[str]]:
        """Listed interactions (``interactions.yaml``) as pairs of locus ids; they always enter stage E."""
        return frozenset()

    def gated(self, cfg: ScreenConfig) -> bool:
        """True if the backend simulates the model, so that the acceptance gate of SPEC 9 applies to the run
        (the default). A backend without a model behind it (the toy kernel) returns False."""
        return True

    def set_labels(self, cfg: ScreenConfig, loci: Sequence[ScreenLocus]) -> tuple[str, ...]:
        """Quarantine and caveat labels of SPEC 9.6 that a set of loci carries, as ``"<kind>:<locus id>"`` with
        the kinds of :data:`~betacell.screen.space.LABEL_KINDS`. Default: the labels of the loci. A backend adds
        what holds for the combination only (``"quarantined:<quarantine id>"``)."""
        return tuple(f"{kind}:{locus.id}" for locus in loci for kind in locus.labels)

    def members_frame(self, cfg: ScreenConfig) -> pd.DataFrame:
        """``members`` table without the wild-type margins: ``member_id, accepted, {param: value...}``."""
        n = self.n_members(cfg)
        return pd.DataFrame({"member_id": np.arange(n, dtype=np.int64), "accepted": np.ones(n, dtype=bool)})

    def draws_frame(self, cfg: ScreenConfig) -> pd.DataFrame:
        """``draws`` table: ``member_id, allele_id, z, flipped`` (empty if effects are not sampled)."""
        return LocusDraws({}, {}, self.n_members(cfg)).frame()


def _evaluator_token(evaluator: Any) -> str:
    explicit = getattr(evaluator, "fingerprint", None)
    if explicit is not None:
        return str(explicit() if callable(explicit) else explicit)
    parts: list[Any] = [type(evaluator).__module__, type(evaluator).__qualname__]
    names, model = getattr(evaluator, "names", None), getattr(evaluator, "model", None)
    if names is not None:
        parts.append([str(n) for n in names])
    if model is not None:
        parts.append({k: np.asarray(v) for k, v in getattr(model, "linear", {}).items()})
        parts.extend([[list(t) for t in getattr(model, "pairs", ())], [list(t) for t in getattr(model, "triples", ())],
                      float(getattr(model, "M0", 0.0)), float(getattr(model, "M0_imm", 0.0))])
    return cache_key(*parts)


class EffectBackend(ScreenBackend):
    """Backend for loci that carry explicit effects, composed with :func:`~betacell.screen.space.compose_effects`.

    Parameters
    ----------
    loci : the panel (any order; ``cfg.loci`` may restrict it by locus id, allele id or gene).
    evaluator : an :class:`~betacell.types.Evaluator` (``evaluator(p, immune=...)``), picklable and batch
        independent. An attribute ``fingerprint`` (string or callable), if present, identifies it for resume.
        None = the real kernel: ``engine.evaluate.evaluate(p, ref, K=K, immune=immune)`` with ``ref`` from
        ``engine.reference.calibrate_reference`` on the wild-type rows of the members in the batch.
    base : one wild-type row, the nominal individual (default: the registry defaults of ``cfg.run.profile``).
    members : wild-type rows of the ensemble members (row ``i`` = member ``i``); default: every member has the
        nominal background and ``cfg.ensemble.n_members`` members exist.
    sample : draw effect sizes per (allele, member) (SPEC 6.5) when ``cfg.ensemble.sample_effects`` is on.
    controls : add the sham and decoy alleles (SPEC 7.7).
    known : listed interactions as pairs of locus ids.
    """

    def __init__(self, loci: Sequence[ScreenLocus], evaluator: Evaluator | None, *, base: ParamSet | None = None,
                 members: ParamSet | None = None, sample: bool = True, controls: bool = True,
                 known: Iterable[Iterable[str]] = ()) -> None:
        self._loci = tuple(loci)
        ids = [l.id for l in self._loci]
        if len(set(ids)) != len(ids):
            raise ValueError("locus ids must be unique")
        if base is not None and base.n != 1:
            raise ValueError("base must have exactly one row (the nominal individual)")
        self.evaluator = evaluator
        self._base = base
        self._members = members
        self.sample = bool(sample)
        self.controls = bool(controls)
        self._known = frozenset(frozenset(pair) for pair in known)

    # ---- model
    def registry(self, cfg: ScreenConfig) -> ParamRegistry:
        if self._base is not None:
            return self._base.registry
        return ParamRegistry.load(cfg.run.profile, calibrated=cfg.run.calibrated)

    def _nominal(self, cfg: ScreenConfig) -> ParamSet:
        return self._base if self._base is not None else self.registry(cfg).defaults()

    def loci(self, cfg: ScreenConfig) -> tuple[ScreenLocus, ...]:
        if not cfg.loci:
            return self._loci
        wanted = set(cfg.loci)
        chosen = tuple(l for l in self._loci if wanted & {l.id, l.allele, l.gene})
        missing = wanted - {name for l in chosen for name in (l.id, l.allele, l.gene)}
        if missing:
            raise ScreenError(f"[screen] loci not in the panel: {sorted(missing)}")
        return chosen

    def control_loci(self, cfg: ScreenConfig) -> Sequence[ScreenLocus]:
        return super().control_loci(cfg) if self.controls else ()

    def gated(self, cfg: ScreenConfig) -> bool:
        return not getattr(self.evaluator, "is_toy", False)

    def n_members(self, cfg: ScreenConfig) -> int:
        return self._members.n if self._members is not None else cfg.ensemble.n_members

    def known_pairs(self, cfg: ScreenConfig) -> frozenset[frozenset[str]]:
        return self._known

    def base(self, cfg: ScreenConfig, member_ids: np.ndarray) -> ParamSet:
        ids = np.asarray(member_ids, dtype=np.int64)
        nominal = self._nominal(cfg)
        if ids.size and (ids.min() < NOMINAL_MEMBER or ids.max() >= self.n_members(cfg)):
            raise ScreenError(f"member ids outside -1 .. {self.n_members(cfg) - 1}")
        if self._members is None:
            return nominal.tile(max(ids.size, 1))
        return ParamSet.concat([nominal, self._members]).take(ids + 1)

    def _draws(self, cfg: ScreenConfig) -> LocusDraws | None:
        if not (self.sample and cfg.ensemble.sample_effects):
            return None
        loci = (*self._loci, *self.control_loci(cfg))
        return sample_locus_draws(loci, self.n_members(cfg), cfg.run.seed)

    def compose(self, cfg: ScreenConfig, sets: Sequence[tuple[ScreenLocus, ...]],
                member_ids: np.ndarray) -> Composed:
        ids = np.asarray(member_ids, dtype=np.int64)
        draws = self._draws(cfg) if (ids >= 0).any() else None
        return compose_effects(self.base(cfg, ids), sets, draws=draws, member_ids=ids)

    def evaluate(self, cfg: ScreenConfig, p: ParamSet, *, member_ids: np.ndarray, K: int,
                 immune: np.ndarray) -> EvalResult:
        immune = np.asarray(immune, dtype=bool)
        if self.evaluator is not None:
            return self.evaluator(p, immune=immune)
        from ..engine.evaluate import evaluate
        from ..engine.reference import calibrate_reference

        uniq, inverse = np.unique(np.asarray(member_ids, dtype=np.int64), return_inverse=True)
        ref = calibrate_reference(_run_params(cfg, self.base(cfg, uniq), K), K).take(inverse)
        return evaluate(p, ref, K=K, immune=immune)

    # ---- provenance
    def fingerprint(self, cfg: ScreenConfig) -> str:
        loci = [repr(l) for l in (*self._loci, *self.control_loci(cfg))]
        members = [] if self._members is None else self._members.row_keys().tolist()
        kernel = "engine" if self.evaluator is None else _evaluator_token(self.evaluator)
        return cache_key(type(self).__name__, loci, self._nominal(cfg).row_keys().tolist(), members, kernel,
                         self.sample, sorted(sorted(p) for p in self._known), self._extra_fingerprint())

    def _extra_fingerprint(self) -> Any:
        return None

    def members_frame(self, cfg: ScreenConfig) -> pd.DataFrame:
        frame = super().members_frame(cfg)
        if self._members is not None:
            frame = pd.concat([frame, self._members.to_frame()], axis=1)
        return frame

    def draws_frame(self, cfg: ScreenConfig) -> pd.DataFrame:
        draws = self._draws(cfg)
        return super().draws_frame(cfg) if draws is None else draws.frame()


def toy_panel(registry: ParamRegistry) -> list[ScreenLocus]:
    """A panel for the toy kernel: one loss-like allele per gene handle (decoys excluded).

    A handle with a positive default is scaled (het x0.7, hom x0.4, GSD 1.3); a handle whose default is 0 is
    shifted (+0.1 / +0.2). ``gene`` is the handle name, the allele ``<handle>_lo``, the module the handle's
    namespace. It carries no biology: it exists so that the screen machinery, the report and the smoke tests run
    without the catalog and the engine.
    """
    out = []
    for name in registry.gene_handles():
        if name.startswith(_controls.DECOY_PREFIX):
            continue
        spec = registry[name]
        if spec.default > 0.0:
            het = (ParamEffect(name, "scale", _TOY_HET, gsd=_TOY_GSD),)
            hom = (ParamEffect(name, "scale", _TOY_HOM, gsd=_TOY_GSD),)
        else:
            het = (ParamEffect(name, "shift", _TOY_SHIFT_HET, gsd=_TOY_GSD),)
            hom = (ParamEffect(name, "shift", _TOY_SHIFT_HOM, gsd=_TOY_GSD),)
        out.append(ScreenLocus(gene=name, allele=f"{name}_lo", zygosity="het", effects=het, alt_effects=hom,
                               module=spec.namespace, kind="gene"))
    return out


class ToyBackend(EffectBackend):
    """The toy kernel (``engine/toy.py``) behind the runner: closed-form margins with planted epistasis.

    ``loci`` defaults to :func:`toy_panel`; ``model`` to the toy kernel's default planted model over all gene
    handles (``ToyModel.default``).
    """

    def __init__(self, loci: Sequence[ScreenLocus] | None = None, *, profile: str = "human",
                 calibrated: bool = True, model: Any = None, base: ParamSet | None = None,
                 members: ParamSet | None = None, sample: bool = True, controls: bool = True,
                 known: Iterable[Iterable[str]] = ()) -> None:
        from ..engine.toy import ToyEvaluator

        if base is None:
            base = ParamRegistry.load(profile, calibrated=calibrated).defaults()
        panel = toy_panel(base.registry) if loci is None else loci
        super().__init__(panel, ToyEvaluator(model=model), base=base, members=members, sample=sample,
                         controls=controls, known=known)

    @classmethod
    def from_config(cls, cfg: ScreenConfig) -> "ToyBackend":
        """The toy kernel on the toy panel of the run's profile."""
        return cls(profile=cfg.run.profile, calibrated=cfg.run.calibrated)


class CatalogBackend(EffectBackend):
    """The gene catalog behind the runner: loci of a catalog panel, composed by ``genes.compose.compose`` (complex
    minimum, clipping and domain flags, SPEC 6.4) with the catalog's effect-size draws (SPEC 6.5).

    Build it with :meth:`from_config`. Control loci are the catalog's ``controls`` panel. Dose-response curve
    points and the parameter-space map are pseudo-loci with explicit effects and are composed here.

    Environment pseudo-loci of the catalog (SPEC 6.7, 7.1; panel ``environment``) are served as explicit-effect
    loci on environment parameters, which ``engine.evaluate`` honours row by row: ``OB`` sets the lipid mode
    ``env.ffa_mode`` to ``"obesity"`` (the demand ladder then is scenario ``OB``: ``M11_ob``) and an ``IMM`` level
    sets the autoimmune pressure ``env.E = 2^log2_E`` under the demand ladder. They may share a set with catalog
    loci (G x E). A pseudo-locus that is an event (``PX50``: cell removal) is not a parameter row; it is listed
    in :attr:`skipped_environment` and not served.
    """

    def __init__(self, catalog: Any, panel: str, evaluator: Evaluator | None, *, base: ParamSet | None = None,
                 members: ParamSet | None = None, sample: bool = True, controls: bool = True,
                 known: Iterable[Iterable[str]] = ()) -> None:
        self.catalog = catalog
        self.panel = panel
        self.skipped_environment: tuple[str, ...] = ()
        loci = []
        for locus in catalog.panel(panel):
            if getattr(locus, "kind", "gene") == "environment":
                adapted = self._adapt_environment(locus)
                if adapted is None:
                    self.skipped_environment += (str(locus.id),)
                    continue
                loci.append(adapted)
            elif getattr(locus, "gene", None) is not None:
                loci.append(self._adapt(locus))
        super().__init__(loci, evaluator, base=catalog.registry.defaults() if base is None else base,
                         members=members, sample=sample, controls=controls, known=known)

    @classmethod
    def from_config(cls, cfg: ScreenConfig, evaluator: Evaluator | None = None, *,
                    members: ParamSet | None = None,
                    known: Iterable[Iterable[str]] | None = None) -> "CatalogBackend":
        """Load the packaged catalog for the run's profile and serve ``cfg.panel``.

        ``known``: listed interactions as pairs of allele or locus ids; default: the allele x allele pairs of
        ``data/validation/interactions.yaml`` for the profile (SPEC 7.3: they always enter stage E).
        """
        from ..genes.catalog import load_catalog

        if known is None:
            from ..validation.registry import known_allele_pairs

            known = known_allele_pairs(cfg.run.profile)
        registry = ParamRegistry.load(cfg.run.profile, calibrated=cfg.run.calibrated)
        return cls(load_catalog(registry=registry), cfg.panel, evaluator, members=members, known=known)

    def known_pairs(self, cfg: ScreenConfig) -> frozenset[frozenset[str]]:
        """Listed interactions as pairs of locus ids; a pair given by allele ids is matched to the panel's loci
        (``allele@zygosity``), pairs with an allele outside the panel are dropped."""
        locus_id = {l.id: l.id for l in self._loci}
        locus_id.update({l.allele: l.id for l in self._loci})
        pairs = (frozenset(locus_id.get(name) for name in pair) for pair in self._known)
        return frozenset(pair for pair in pairs if None not in pair and len(pair) == 2)

    def _adapt(self, locus: Any) -> ScreenLocus:
        """A catalog locus as a :class:`ScreenLocus` carrying its median effects (for the same-parameter rule
        and the dose-response curves) and the catalog locus itself in ``source``."""
        allele = self.catalog.allele(locus.allele)

        def effects(zygosity: str) -> tuple[ParamEffect, ...]:
            return tuple(ParamEffect(e.param, e.kind, float(m.median), float(m.gsd))
                         for e, m in allele.effects_at(zygosity))

        other = "hom" if locus.zygosity == "het" else "het"
        kind = locus.kind if locus.kind in ("gene", "sham", "decoy") else "gene"
        return ScreenLocus(gene=locus.gene, allele=locus.allele, zygosity=locus.zygosity,
                           effects=effects(locus.zygosity), alt_effects=effects(other), module=locus.module,
                           kind=kind, allele_class=allele.cls, evidence=locus.evidence_grade or "",
                           mapping_confidence=locus.mapping_confidence or "",
                           flip_prob=float(allele.max_flip_prob), labels=tuple(locus.labels), source=locus)

    def set_labels(self, cfg: ScreenConfig, loci: Sequence[ScreenLocus]) -> tuple[str, ...]:
        """Labels of the loci (the catalog's caveats for the run's profile) plus the combination-level
        quarantines of the catalog that the set contains completely (SPEC 9.6, ``panels.yaml:
        quarantined_sets``)."""
        labels = list(super().set_labels(cfg, loci))
        alleles = {l.allele for l in loci if l.source is not None}
        for qset in self.catalog.quarantined_sets:
            if (not qset.profiles or self.catalog.profile in qset.profiles) and alleles.issuperset(qset.alleles):
                labels.append(f"quarantined:{qset.id}")
        return tuple(labels)

    @staticmethod
    def _adapt_environment(locus: Any) -> ScreenLocus | None:
        """An environment pseudo-locus of the catalog as a locus with explicit effects on environment
        parameters; None if it cannot be written as a parameter row (an event)."""
        from ..types import FFA_MODES, load_environments

        settings = dict(locus.environment or {})
        table = load_environments()["scenario"].get(settings.get("scenario"), {})
        effects: list[ParamEffect] = []
        if table.get("events"):
            return None
        if "log2_E" in settings:
            effects.append(ParamEffect("env.E", "set", float(2.0 ** float(settings["log2_E"]))))
        elif table.get("ffa_mode", FFA_MODES[0]) != FFA_MODES[0]:
            effects.append(ParamEffect("env.ffa_mode", "set", float(FFA_MODES.index(table["ffa_mode"]))))
            if "FFA" in table:
                effects.append(ParamEffect("env.FFA", "set", float(table["FFA"])))
        if not effects:
            return None
        return ScreenLocus(gene=str(locus.gene), allele=str(locus.id), effects=tuple(effects), module=locus.module,
                           kind="environment")

    def control_loci(self, cfg: ScreenConfig) -> Sequence[ScreenLocus]:
        return tuple(self._adapt(l) for l in self.catalog.panel("controls")) if self.controls else ()

    def map_loci(self, cfg: ScreenConfig) -> Sequence[ScreenLocus]:
        """Parameter-space map (SPEC 7.4): scalable handles at ``cfg.map_levels``; handles whose default is 0
        (they cannot be scaled) at the values the catalog gives them through ``set`` or ``shift`` effects."""
        registry = self.registry(cfg)
        values: dict[str, set[float]] = {}
        for allele in self.catalog.alleles.values():
            for zygosity in ("het", "hom"):
                for effect, magnitude in allele.effects_at(zygosity):
                    spec = registry[effect.param]
                    if spec.default == 0.0 and effect.kind in ("set", "shift") and magnitude.median != 0.0:
                        values.setdefault(effect.param, set()).add(float(magnitude.median))
        return parameter_loci(registry, cfg.map_levels, set_values={k: sorted(v) for k, v in values.items()})

    def _catalog_draws(self, cfg: ScreenConfig) -> Any:
        from ..genes.sampling import sample_effect_draws

        return sample_effect_draws(self.catalog, self.n_members(cfg), cfg.run.seed, cfg.run.profile)

    def compose(self, cfg: ScreenConfig, sets: Sequence[tuple[ScreenLocus, ...]],
                member_ids: np.ndarray) -> Composed:
        from ..genes.compose import compose
        from ..genes.genotype import Genotype

        ids = np.asarray(member_ids, dtype=np.int64)
        explicit = np.array([bool(s) and all(l.source is None for l in s) for s in sets], dtype=bool)
        mixed = [i for i, (s, e) in enumerate(zip(sets, explicit)) if not e and any(l.source is None for l in s)]
        if any(l.kind != "environment" for i in mixed for l in sets[i] if l.source is None):
            raise ScreenError("a set mixes catalog loci with explicit-effect pseudo-loci other than environments")
        sampled = self.sample and cfg.ensemble.sample_effects
        groups = [np.flatnonzero(explicit), np.flatnonzero(~explicit & ((ids < 0) | (not sampled))),
                  np.flatnonzero(~explicit & (ids >= 0) & sampled)]
        parts: list[ParamSet] = []
        clipped = np.zeros(len(sets), dtype=bool)
        extrapolated = np.zeros(len(sets), dtype=bool)
        for which, rows in enumerate(groups):
            if not rows.size:
                continue
            base = self.base(cfg, ids[rows])
            if which == 0:
                out = compose_effects(base, [sets[i] for i in rows])
                p, flags = out.params, (out.clipped, out.extrapolated)
            else:
                genotypes = [Genotype().combine(*(l.source.genotype for l in sets[i] if l.source is not None))
                             for i in rows]
                draws = self._catalog_draws(cfg) if which == 2 else None
                p, report = compose(base, genotypes, self.catalog, draws=draws,
                                    member_index=ids[rows] if which == 2 else None)
                flags = (report.clipped, report.extrapolated)
                environments = [tuple(l for l in sets[i] if l.source is None) for i in rows]
                if any(environments):                   # G x E: the environment acts on the composed genotype
                    out = compose_effects(p if p.n == rows.size else p.tile(rows.size), environments)
                    p, flags = out.params, (flags[0] | out.clipped, flags[1] | out.extrapolated)
            parts.append(p if p.n == rows.size else p.tile(rows.size))
            clipped[rows], extrapolated[rows] = flags
        order = np.concatenate([rows for rows in groups if rows.size])
        back = np.empty(len(sets), dtype=np.int64)
        back[order] = np.arange(len(sets))
        return Composed(params=ParamSet.concat(parts).take(back), clipped=clipped, extrapolated=extrapolated)

    def _extra_fingerprint(self) -> Any:
        return [self.panel, getattr(self.catalog, "profile", ""), dict(getattr(self.catalog, "sources", {}) or {})]

    def draws_frame(self, cfg: ScreenConfig) -> pd.DataFrame:
        if not (self.sample and cfg.ensemble.sample_effects):
            return LocusDraws({}, {}, self.n_members(cfg)).frame()
        draws = self._catalog_draws(cfg)
        ids = list(draws.allele_ids)
        n = self.n_members(cfg)
        return pd.DataFrame({"member_id": np.repeat(np.arange(n, dtype=np.int64), len(ids)),
                             "allele_id": np.tile(np.array(ids, dtype=object), n),
                             "z": np.asarray(draws.z, dtype=np.float64).ravel(),
                             "flipped": np.asarray(draws.flipped, dtype=bool).ravel()})


def resolve_backend(cfg: ScreenConfig) -> ScreenBackend:
    """Backend of a config when none is injected.

    ``kernel = "toy"``: the toy kernel; ``kernel = "engine"``: the real kernel (``engine.evaluate``).
    ``panel = "toy"``: the handle panel of :func:`toy_panel`; any other panel is read from the gene catalog.
    With the engine kernel, stage E takes its member backgrounds from ``screen.ensemble.ensemble_for_config``
    (``build_ensemble`` with the settings of ``cfg.ensemble`` and ``cfg.run``); with the toy kernel every member
    has the nominal background and only the effect sizes are drawn.
    """
    from ..engine.toy import ToyEvaluator

    evaluator = ToyEvaluator() if cfg.kernel == "toy" else None
    members = None
    if evaluator is None and "E" in cfg.stages:
        from .ensemble import ensemble_for_config

        # accepted backgrounds of SPEC 7.7: cfg.ensemble decides size, class count and filter; the run-level
        # overrides and the calibrated flag of cfg.run apply to the candidates (cached per config)
        members = ensemble_for_config(cfg).params
    if cfg.panel == "toy":
        base = ParamRegistry.load(cfg.run.profile, calibrated=cfg.run.calibrated).defaults()
        return EffectBackend(toy_panel(base.registry), evaluator, base=base, members=members)
    return CatalogBackend.from_config(cfg, evaluator, members=members)


# ---------------------------------------------------------------------------------------------------------------------
# stage bookkeeping
# ---------------------------------------------------------------------------------------------------------------------
def _beam_start(cfg: ScreenConfig) -> int:
    """Order of the sets the beam starts from: the highest order evaluated nominally (3 when stage T runs)."""
    return max(2, cfg.max_order, 3 if "T" in cfg.stages else 0)


def stage_ids(cfg: ScreenConfig) -> list[str]:
    """Internal stage ids of a config in execution order (module docstring)."""
    out: list[str] = []
    for stage in ("N", "E", "T", "B"):
        if stage not in cfg.stages:
            continue
        if stage == "N":
            out.append("N")
            if cfg.parameter_map:
                out.append(_STAGE_MAP)
        elif stage == "E":
            out.append("E")
        elif stage == "T":
            out.append("T")
            if "E" in cfg.stages:
                out.append(_STAGE_TRIPLE_ENSEMBLE)
        else:
            out.extend(f"B{k}" for k in range(_beam_start(cfg) + 1, cfg.beam_max_order + 1))
    return out


def _nominal_stages(cfg: ScreenConfig, upto: str | None = None) -> list[str]:
    """Stages of the nominal individual on the panel loci (not the parameter map), optionally before ``upto``."""
    ids = stage_ids(cfg)
    if upto is not None:
        ids = ids[:ids.index(upto)]
    return [s for s in ids if s not in _ENSEMBLE_STAGES and s != _STAGE_MAP]


def _stage_K(cfg: ScreenConfig, stage: str) -> int:
    if stage == _STAGE_CONFIRM:
        return cfg.K_confirm
    if cfg.run.K is not None:
        return cfg.run.K
    return cfg.K_ensemble if stage in _ENSEMBLE_STAGES else cfg.K_nominal


def _run_params(cfg: ScreenConfig, p: ParamSet, K: int, stage: str | None = None) -> ParamSet:
    """Apply the run-level overrides of the config (registry overrides, numerics) to parameter rows. For the
    confirmation stage the step is ``confirm_dt_factor`` times the run's step and the margin search takes
    ``confirm_extra_rounds`` more bisection rounds (SPEC 7.7 "numerical confirmation", 7.8)."""
    over: dict[str, float] = dict(cfg.run.params)
    over["num.K"] = float(K)
    if cfg.run.dt is not None:
        over["num.dt"] = cfg.run.dt
    if cfg.run.horizon_y is not None:
        over["num.horizon_y"] = cfg.run.horizon_y
    if cfg.run.bisect_rounds is not None:
        over["num.bisect_rounds"] = float(cfg.run.bisect_rounds)
    p = p.replace(over)
    if stage == _STAGE_CONFIRM:
        p = p.replace({"num.dt": p.scalar("num.dt") * cfg.confirm_dt_factor,
                       "num.bisect_rounds": p.scalar("num.bisect_rounds") + float(cfg.confirm_extra_rounds)})
    return p


@dataclass(frozen=True)
class _Entry:
    """One plan row before composition."""

    loci: tuple[ScreenLocus, ...]
    member: int = NOMINAL_MEMBER
    tag: str = ""


class _Space:
    """Loci of a run: the panel, the controls, and every pseudo-locus a plan may name, by id."""

    def __init__(self, cfg: ScreenConfig, backend: ScreenBackend) -> None:
        self.panel = tuple(backend.loci(cfg))
        self.controls = tuple(backend.control_loci(cfg))
        self.loci = self.panel + self.controls
        self.map = tuple(backend.map_loci(cfg)) if cfg.parameter_map else ()
        self.dose = tuple(_dose_loci(cfg, self.panel))
        self.by_id: dict[str, ScreenLocus] = {}
        for locus in (*self.loci, *self.map, *self.dose):
            if self.by_id.setdefault(locus.id, locus) != locus:
                raise ScreenError(f"two different loci share the id {locus.id!r}")
        self._labels = lambda loci: backend.set_labels(cfg, loci)

    def sets(self, loci_lists: Iterable[Sequence[str]]) -> list[tuple[ScreenLocus, ...]]:
        return [tuple(self.by_id[l] for l in loci) for loci in loci_lists]

    def labels(self, loci: Sequence[ScreenLocus]) -> tuple[list[str], list[str]]:
        """Labels of SPEC 9.6 of a set: the kinds present (in the order of ``LABEL_KINDS``) and the detail
        ``"<kind>:<locus or quarantine id>"`` (``ScreenBackend.set_labels``)."""
        detail = list(self._labels(loci))
        unknown = {d.split(":", 1)[0] for d in detail} - set(LABEL_KINDS)
        if unknown:
            raise ScreenError(f"backend returned labels {sorted(unknown)} that are not among {LABEL_KINDS}")
        return [k for k in LABEL_KINDS if any(d.startswith(k + ":") for d in detail)], detail


def _pure_scale(locus: ScreenLocus) -> ParamEffect | None:
    """The single scale effect of a locus that does nothing else (it then sits on a one-parameter curve)."""
    if len(locus.effects) == 1 and locus.effects[0].kind == "scale" and not locus.is_control:
        return locus.effects[0]
    return None


def _dose_loci(cfg: ScreenConfig, panel: Sequence[ScreenLocus]) -> list[ScreenLocus]:
    """Curve points ``M(theta_p)`` for every parameter on which two pure single-parameter loci of different
    genes meet (SPEC 6.4): ``dose_response_points`` multipliers spanning 1, the singles and their products."""
    by_param: dict[str, dict[str, float]] = {}
    for locus in panel:
        effect = _pure_scale(locus)
        if effect is not None:
            by_param.setdefault(effect.param, {})[locus.gene] = effect.value
    out: list[ScreenLocus] = []
    for param in sorted(by_param):
        values = sorted(by_param[param].values())
        if len(values) < 2:
            continue
        candidates = [1.0, *values, values[0] * values[1], values[-1] * values[-2]]
        lo, hi = min(candidates), max(candidates)
        if hi > lo:
            out.extend(dose_response_loci(param, lo, hi, cfg.dose_response_points))
    return out


def _immune_rows(cfg: ScreenConfig, sets: Sequence[tuple[ScreenLocus, ...]]) -> np.ndarray:
    """Rows that run the ``IMM`` ladder (SPEC 7.2 step 3): singles (and the wild type) and genotypes with an
    immune-interface or apoptosis locus, unless the config says ``all`` or ``none``."""
    if cfg.immune == "all":
        return np.ones(len(sets), dtype=bool)
    if cfg.immune == "none":
        return np.zeros(len(sets), dtype=bool)
    return np.array([len(s) <= 1 or any(l.module in IMMUNE_MODULES for l in s) for s in sets], dtype=bool)


def _param_keys(cfg: ScreenConfig, backend: ScreenBackend, p: ParamSet, members: np.ndarray,
                K: int) -> tuple[np.ndarray, ParamSet, np.ndarray]:
    """Deduplication keys of composed rows, the wild-type rows of the distinct members and each row's index
    into them. The key covers the composed row (all parameters, numerics and environment included) and the
    member's wild-type row (which fixes the reference normalisation), hence not the member id itself."""
    uniq, inverse = np.unique(members, return_inverse=True)
    base = _run_params(cfg, backend.base(cfg, uniq), K)
    base_keys = base.row_keys()[inverse]
    row_keys = p.row_keys(extra=f"K={K}")
    keys = np.array([hashlib.sha256(f"{a}|{b}".encode()).hexdigest() for a, b in zip(row_keys, base_keys)],
                    dtype=object)
    return keys, base, inverse


def _plan_frame(cfg: ScreenConfig, stage: str, entries: Sequence[_Entry], backend: ScreenBackend) -> pd.DataFrame:
    """Compose the entries of a stage and lay out its chunks."""
    n = len(entries)
    K = _stage_K(cfg, stage)
    sets = [e.loci for e in entries]
    members = np.array([e.member for e in entries], dtype=np.int64)
    if n:
        composed = backend.compose(cfg, sets, members)
        if composed.params.n != n:
            raise ScreenError(f"backend composed {composed.params.n} rows for {n} sets")
        p = _run_params(cfg, composed.params, K, stage)
        keys, base, inverse = _param_keys(cfg, backend, p, members, K)
        ratio = p["org.G_ren"][:, 0] / base["org.G_ren"][inverse, 0]
        renal = np.abs(ratio - 1.0) > p["org.ren_change_frac"][:, 0]
        dt = p.scalar("num.dt")
        chunk_rows = cfg.chunk_rows if cfg.chunk_rows is not None else int(p.scalar("num.chunk_rows"))
        _, first, inv = np.unique(keys, return_index=True, return_inverse=True)
        rank = np.empty(first.size, dtype=np.int64)
        rank[np.argsort(first, kind="stable")] = np.arange(first.size)
        chunk = (rank // chunk_rows)[inv]
        rep = np.arange(n) == first[inv]
        clipped, extrapolated = np.asarray(composed.clipped, bool), np.asarray(composed.extrapolated, bool)
    else:
        keys = np.zeros(0, dtype=object)
        renal = clipped = extrapolated = rep = np.zeros(0, dtype=bool)
        chunk = np.zeros(0, dtype=np.int64)
        dt = float("nan")
    return pd.DataFrame({
        "row": np.arange(n, dtype=np.int64), "stage": np.full(n, stage, dtype=object),
        "genotype_id": np.array([genotype_id(s) for s in sets], dtype=object), "member_id": members,
        "order": np.array([len(s) for s in sets], dtype=np.int64),
        "loci": pd.Series([[l.id for l in s] for s in sets], dtype=object),
        "modules": pd.Series([[l.module for l in s] for s in sets], dtype=object),
        "tag": np.array([e.tag for e in entries], dtype=object),
        # the candidate tables are read from the demand margins: the confirmation does not rerun the IMM ladder
        "immune": np.zeros(n, dtype=bool) if stage == _STAGE_CONFIRM else _immune_rows(cfg, sets),
        "param_key": keys, "rep": rep, "chunk": chunk, "K": np.full(n, K, dtype=np.int64),
        "dt": np.full(n, dt), "compose_clipped": clipped, "compose_extrapolated": extrapolated,
        "dx11_rule": np.where(renal, "renal", "standard").astype(object),
    }, columns=list(PLAN_COLUMNS))


def _n_chunks(plan: pd.DataFrame) -> int:
    return int(plan["chunk"].max()) + 1 if len(plan) else 0


# ---------------------------------------------------------------------------------------------------------------------
# results of finished stages
# ---------------------------------------------------------------------------------------------------------------------
def _stage_evals(store: RunStore, stage: str, profile: str) -> pd.DataFrame:
    """``evals`` rows of one finished stage: its plan joined with its parts on the parameter-row key."""
    if not store.has_plan(stage):
        raise ScreenError(f"stage {stage} has not been planned yet")
    plan = store.read_plan(stage)
    missing = store.missing_parts(stage, _n_chunks(plan))
    if missing:
        raise ScreenError(f"stage {stage} is incomplete: {len(missing)} of {_n_chunks(plan)} chunks missing")
    if plan.empty:
        return pd.DataFrame()
    parts = pd.concat([store.read_part(stage, i) for i in range(_n_chunks(plan))], ignore_index=True)
    merged = plan.merge(parts, on="param_key", how="left", validate="many_to_one", indicator="_found")
    if (merged["_found"] != "both").any():
        raise ScreenError(f"stage {stage}: part files do not cover the plan (stale parts of another run?)")
    off = ~merged["immune"].to_numpy()
    merged.loc[off, "M_imm"] = np.nan
    merged.loc[off, "c_imm"] = 0
    merged["clipped"] = merged["clipped"] | merged["compose_clipped"]
    merged["extrapolated"] = merged["extrapolated"] | merged["compose_extrapolated"]
    merged["profile"] = profile
    result = [c for c in parts.columns if c not in ("param_key", "wall_ms")]
    head = ["genotype_id", "member_id", "stage", "profile", "K", "dt"]
    return merged[head + result + ["wall_ms", "order", "tag", "param_key", "dx11_rule"]]


def _evals_of(store: RunStore, cfg: ScreenConfig, stages: Sequence[str]) -> pd.DataFrame:
    frames = [f for f in (_stage_evals(store, s, cfg.run.profile) for s in stages) if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _worst(values: Iterable[str], order: Sequence[str]) -> str:
    """The worst of the given grades (unknown labels count as worst); '' if none is given."""
    seen = [v for v in values if v]
    if not seen:
        return ""
    return max(seen, key=lambda v: order.index(v) if v in order else len(order))


def _genotypes_of(store: RunStore, stages: Sequence[str], space: _Space) -> pd.DataFrame:
    """``genotypes`` table (SPEC 7.9) of the given stages: one row per distinct genotype.

    ``flags`` joins ``clipped``, ``extrapolated``, ``dx11_rule=renal``, ``dose_response``, ``developmental``,
    ``control`` and the quarantine / caveat labels of SPEC 9.6 (``quarantined``, ``direction_only``,
    ``calibrated_severity``) that any locus of the set, or the set as a combination, carries. The labels are
    repeated in ``labels`` (the kinds, comma-separated) and ``label_detail`` (``"<kind>:<locus or quarantine
    id>"``), so that every table derived from this one can show them (``summary``, ``failing_sets``).
    """
    plans = [store.read_plan(s) for s in stages if store.has_plan(s)]
    plans = [p for p in plans if len(p)]
    columns = ["genotype_id", "order", "loci", "modules", "param_key", "min_evidence", "min_mapping", "flags",
               "labels", "label_detail", "kinds", "shared_params", "dx11_rule", "tag"]
    if not plans:
        return pd.DataFrame(columns=columns)
    plan = pd.concat(plans, ignore_index=True)
    plan = plan.sort_values("member_id", kind="stable")             # the nominal row first where there is one
    any_flag = plan.groupby("genotype_id", sort=False)[["compose_clipped", "compose_extrapolated"]].any()
    renal = (plan["dx11_rule"] == "renal").groupby(plan["genotype_id"], sort=False).any()
    first = plan.drop_duplicates("genotype_id").sort_values(["order", "genotype_id"], kind="stable")
    records = []
    for gid, order, loci_ids, modules, key, tag in zip(first["genotype_id"], first["order"], first["loci"],
                                                       first["modules"], first["param_key"], first["tag"]):
        loci = [space.by_id[l] for l in loci_ids]
        shared = list(shared_params(loci))
        label_kinds, label_detail = space.labels(loci)
        flags = [name for name, on in (
            ("clipped", bool(any_flag.at[gid, "compose_clipped"])),
            ("extrapolated", bool(any_flag.at[gid, "compose_extrapolated"])),
            ("dx11_rule=renal", bool(renal.at[gid])), ("dose_response", bool(shared)),
            ("developmental", any(_START_VALUE in l.active_params for l in loci)),
            ("control", any(l.is_control for l in loci))) if on] + label_kinds
        records.append((gid, int(order), list(loci_ids), list(modules), key,
                        _worst((l.evidence for l in loci), _EVIDENCE_ORDER),
                        _worst((l.mapping_confidence for l in loci), _MAPPING_ORDER), ",".join(flags),
                        ",".join(label_kinds), label_detail,
                        ",".join(sorted({l.kind for l in loci})), shared,
                        "renal" if renal.at[gid] else "standard", tag))
    out = pd.DataFrame(records, columns=columns)
    for column in ("loci", "modules", "shared_params", "label_detail"):
        out[column] = pd.Series(list(out[column]), dtype=object)
    return out


def _lower(cfg: ScreenConfig, backend: ScreenBackend) -> dict[str, float]:
    p = backend.base(cfg, np.array([NOMINAL_MEMBER]))
    return {"M11": p.scalar("num.ladder_lo"), "M7": p.scalar("num.ladder_lo"), "M_imm": p.scalar("num.imm_lo")}


def _scores(store: RunStore, cfg: ScreenConfig, backend: ScreenBackend, space: _Space,
            stages: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """evals, genotypes and epistasis of finished stages."""
    evals = _evals_of(store, cfg, stages)
    genotypes = _genotypes_of(store, stages, space)
    eps = _epi.epistasis_table(evals, genotypes, tau=cfg.tau, f_floor=cfg.f_floor, lower=_lower(cfg, backend))
    return evals, genotypes, eps


# ---------------------------------------------------------------------------------------------------------------------
# stage plans (SPEC 7.3)
# ---------------------------------------------------------------------------------------------------------------------
def _entries_nominal(cfg: ScreenConfig, space: _Space) -> list[_Entry]:
    entries = [_Entry(())]
    for order in range(1, cfg.max_order + 1):
        entries.extend(_Entry(canonical_set(s)) for s in enumerate_sets(space.loci, order))
    entries.extend(_Entry((d,), tag="dose") for d in space.dose)
    return entries


def _entries_map(cfg: ScreenConfig, space: _Space) -> list[_Entry]:
    entries = [_Entry((), tag="map")]
    for order in (1, 2):
        entries.extend(_Entry(canonical_set(s), tag="map") for s in enumerate_sets(space.map, order))
    return entries


def _pair_table(eps: pd.DataFrame, order: int = 2) -> pd.DataFrame:
    """Per nominal set of ``order``: largest ``|eps_M|`` over the demand margins, any censoring, any synthetic
    failure, whether every margin class is additive."""
    nominal = eps[(eps["order"] == order) & (eps["member_id"] == NOMINAL_MEMBER)
                  & eps["phenotype"].isin(("M11", "M7"))]
    frame = pd.DataFrame({
        "set_id": nominal["set_id"].to_numpy(dtype=object),
        "eps_abs": np.nan_to_num(np.abs(nominal["eps_M"].to_numpy(dtype=np.float64)), nan=0.0),
        "over_tau": np.nan_to_num(np.abs(nominal["eps_M"].to_numpy(dtype=np.float64)), nan=0.0)
        > nominal["tau"].to_numpy(dtype=np.float64),
        "censored": (nominal["censored"].to_numpy() != 0) | (nominal["class"].to_numpy(dtype=object) == "invalid"),
        "synthetic": nominal["synthetic"].to_numpy(dtype=bool),
        "plain": nominal["class"].isin(("additive", "dose_response", "incomplete", "invalid")).to_numpy(),
    })
    return frame.groupby("set_id", sort=True).agg(eps_abs=("eps_abs", "max"), over_tau=("over_tau", "any"),
                                                  censored=("censored", "any"), synthetic=("synthetic", "any"),
                                                  plain=("plain", "all")).reset_index()


def _entries_ensemble(cfg: ScreenConfig, backend: ScreenBackend, space: _Space, store: RunStore) -> list[_Entry]:
    """Stage E (SPEC 7.3 item 2): per member the wild type, all singles and the selected pairs."""
    _, genotypes, eps = _scores(store, cfg, backend, space, ["N"])
    pairs = _pair_table(eps)
    loci_of = genotypes.set_index("genotype_id")["loci"].to_dict()
    known = backend.known_pairs(cfg)
    listed = np.array([frozenset(loci_of[s]) in known for s in pairs["set_id"]], dtype=bool)
    reason = select_pairs(pairs["eps_abs"].to_numpy(), threshold=cfg.stage_e_eps,
                          synthetic=pairs["synthetic"].to_numpy(), censored=pairs["censored"].to_numpy(),
                          listed=listed, random_frac=cfg.stage_e_random_frac,
                          generator=_rng.generator(cfg.run.seed, "sample", 0))
    chosen = [(space.sets([loci_of[s]])[0], r) for s, r in zip(pairs["set_id"], reason) if r]
    singles = [canonical_set(s) for s in enumerate_sets(space.loci, 1)]
    entries: list[_Entry] = []
    for member in range(backend.n_members(cfg)):
        entries.append(_Entry((), member))
        entries.extend(_Entry(s, member) for s in singles)
        entries.extend(_Entry(s, member, tag=r) for s, r in chosen)
    return entries


def _entries_triples(cfg: ScreenConfig, backend: ScreenBackend, space: _Space, store: RunStore) -> list[_Entry]:
    """Stage T (SPEC 7.3 item 3): nominal triples flagged by a hit pair, by their modules, or sampled."""
    _, genotypes, eps = _scores(store, cfg, backend, space, ["N"])
    loci_of = genotypes.set_index("genotype_id")["loci"].to_dict()
    if "E" in cfg.stages:
        evals_e, genotypes_e, eps_e = _scores(store, cfg, backend, space, ["E"])
        summary = _epi.summarize(eps_e, evals_e, genotypes_e, relevance=cfg.relevance, p_robust=cfg.p_robust,
                                 class_agreement=cfg.class_agreement, max_censored_frac=cfg.max_censored_frac)
        hit_ids = set(summary.loc[summary["robust"] & (summary["order"] == 2), "set_id"])
    else:       # no ensemble in this run: the nominal call beyond the relevance floor stands in for "robust"
        pairs = _pair_table(eps)
        hit_ids = set(pairs.loc[(pairs["eps_abs"] > cfg.relevance) & ~pairs["plain"], "set_id"])
    locus_module = {l.id: l.module for l in space.loci}
    modules = _epi.modules_table(eps, genotypes, locus_module, tau=cfg.tau)
    module_mean = {frozenset((a, b)): abs(v) for a, b, v in zip(modules["module_a"], modules["module_b"],
                                                               modules["mean_eps_M"])}
    chosen = select_triples(space.loci, hit_pairs=[frozenset(loci_of[s]) for s in sorted(hit_ids)],
                            module_mean_abs=module_mean, tau=cfg.tau, random_frac=cfg.triple_random_frac,
                            generator=_rng.generator(cfg.run.seed, "sample", 1))
    done = set(genotypes["genotype_id"])
    entries = [_Entry(canonical_set(t), tag=reason) for t, reason in chosen]
    return [e for e in entries if genotype_id(e.loci) not in done]


def _entries_triple_ensemble(cfg: ScreenConfig, backend: ScreenBackend, space: _Space,
                             store: RunStore) -> list[_Entry]:
    """Flagged triples go to the ensemble (SPEC 7.3 item 3) with the pairs stage E did not evaluate."""
    nominal = _nominal_stages(cfg, upto=_STAGE_TRIPLE_ENSEMBLE)
    _, genotypes, eps = _scores(store, cfg, backend, space, nominal)
    triples = _pair_table(eps, order=3)
    flagged = triples.loc[triples["over_tau"] | triples["censored"] | triples["synthetic"], "set_id"]
    loci_of = genotypes.set_index("genotype_id")["loci"].to_dict()
    have = set(store.read_plan("E")["genotype_id"])
    sets: dict[str, tuple[tuple[ScreenLocus, ...], str]] = {}
    for set_id in flagged:
        triple = space.sets([loci_of[set_id]])[0]
        sets[set_id] = (triple, "triple")
        for pair in enumerate_sets(triple, 2):
            pair_id = genotype_id(pair)
            if pair_id not in have:
                sets.setdefault(pair_id, (canonical_set(pair), "triple_pair"))
    return [_Entry(loci, member, tag) for member in range(backend.n_members(cfg))
            for _, (loci, tag) in sorted(sets.items())]


def _panel_evals(store: RunStore, cfg: ScreenConfig, stages: Sequence[str]) -> pd.DataFrame:
    """Nominal evaluations of panel genotypes (dose-curve points excluded)."""
    evals = _evals_of(store, cfg, stages)
    return evals[(evals["member_id"] == NOMINAL_MEMBER) & (evals["tag"] != "dose")] if len(evals) else evals


def _entries_beam(cfg: ScreenConfig, space: _Space, store: RunStore, stage: str) -> list[_Entry]:
    """Beam expansion (SPEC 7.3 item 4): one more tolerated locus on each of the ``beam_width`` non-failing sets
    of the previous order with the lowest ``M11``."""
    order = int(stage[1:])
    stages = _nominal_stages(cfg, upto=stage)
    evals = _panel_evals(store, cfg, stages)
    genotypes = _genotypes_of(store, stages, space).set_index("genotype_id")
    failing = (~np.isnan(evals["t_dx11"].to_numpy(dtype=np.float64))) | evals["invalid"].to_numpy(dtype=bool)
    orders = evals["order"].to_numpy()
    ids = evals["genotype_id"].to_numpy(dtype=object)
    bad_single = {genotypes.at[g, "loci"][0] for g in ids[(orders == 1) & failing]}
    tolerated = [l for l in space.panel if l.id not in bad_single]             # SPEC 7.1 "tolerated"
    control_ids = {l.id for l in space.controls}
    has_control = np.array([bool(control_ids.intersection(genotypes.at[g, "loci"])) for g in ids], dtype=bool)
    prev = (orders == order - 1) & ~has_control                     # controls are checked, not searched
    keep = beam_select(list(ids[prev]), evals["M11"].to_numpy(dtype=np.float64)[prev], failing[prev],
                       cfg.beam_width)
    parents = space.sets(genotypes.at[g, "loci"] for g in ids[prev][keep])
    done = [frozenset(genotypes.at[g, "loci"]) for g in ids[orders == order]]
    return [_Entry(child, tag="beam") for child in beam_children(parents, tolerated, exclude=done)]


def _hits(cfg: ScreenConfig, store: RunStore) -> pd.DataFrame:
    """The reported hits: the ``top_hits`` first rows of each candidate table of SPEC 7.9, read from the
    ``summary`` table of the run (columns ``table``, ``rank`` and those of ``summary``)."""
    tables = _epi.candidate_tables(store.read("summary"), relevance=cfg.relevance, p_robust=cfg.p_robust,
                                   p_fail_single_max=cfg.p_fail_single_max, p_fail_set_min=cfg.p_fail_set_min)
    frames = [t.head(cfg.top_hits).assign(table=name, rank=np.arange(1, min(len(t), cfg.top_hits) + 1))
              for name, t in tables.items()]
    return pd.concat(frames, ignore_index=True)


def _entries_confirm(cfg: ScreenConfig, space: _Space, store: RunStore) -> list[_Entry]:
    """Confirmation stage (SPEC 7.7, 7.8): every reported hit with all its subsets, in the nominal individual."""
    loci_of = store.read("genotypes").set_index("genotype_id")["loci"].to_dict()
    sets: dict[str, tuple[ScreenLocus, ...]] = {}
    for set_id in _hits(cfg, store)["set_id"].drop_duplicates():
        hit = space.sets([loci_of[set_id]])[0]
        for order in range(len(hit) + 1):
            for subset in itertools.combinations(hit, order):
                sets.setdefault(genotype_id(subset), canonical_set(subset))
    return [_Entry(loci, tag="confirm") for _, loci in sorted(sets.items())]


def _build_plan(cfg: ScreenConfig, stage: str, backend: ScreenBackend, space: _Space,
                store: RunStore) -> pd.DataFrame:
    if stage == _STAGE_CONFIRM:
        return _plan_frame(cfg, stage, _entries_confirm(cfg, space, store), backend)
    if stage == "N":
        entries = _entries_nominal(cfg, space)
    elif stage == _STAGE_MAP:
        entries = _entries_map(cfg, space)
    elif stage == "E":
        entries = _entries_ensemble(cfg, backend, space, store)
    elif stage == "T":
        entries = _entries_triples(cfg, backend, space, store)
    elif stage == _STAGE_TRIPLE_ENSEMBLE:
        entries = _entries_triple_ensemble(cfg, backend, space, store)
    else:
        entries = _entries_beam(cfg, space, store, stage)
    return _plan_frame(cfg, stage, entries, backend)


def _ensure_plan(cfg: ScreenConfig, stage: str, backend: ScreenBackend, space: _Space,
                 store: RunStore) -> pd.DataFrame:
    if store.has_plan(stage):
        return store.read_plan(stage)
    plan = _build_plan(cfg, stage, backend, space, store)
    store.write_plan(stage, plan)
    return plan


# ---------------------------------------------------------------------------------------------------------------------
# chunks
# ---------------------------------------------------------------------------------------------------------------------
def _evaluate_chunk(cfg: ScreenConfig, stage: str, index: int, backend: ScreenBackend, space: _Space,
                    store: RunStore, plan: pd.DataFrame) -> Path:
    """Evaluate the distinct parameter rows of one chunk and write its part file atomically."""
    in_chunk = plan[plan["chunk"] == index]
    rows = in_chunk[in_chunk["rep"]]
    if rows.empty:
        raise ScreenError(f"stage {stage} has no chunk {index} (it has {_n_chunks(plan)})")
    K = _stage_K(cfg, stage)
    members = rows["member_id"].to_numpy(dtype=np.int64)
    keys = rows["param_key"].to_numpy(dtype=object)
    immune = in_chunk.groupby("param_key", sort=False)["immune"].any().reindex(keys).to_numpy(dtype=bool)
    start = time.perf_counter()
    composed = backend.compose(cfg, space.sets(rows["loci"]), members)
    p = _run_params(cfg, composed.params, K, stage)
    recomputed, _, _ = _param_keys(cfg, backend, p, members, K)
    if not np.array_equal(recomputed, keys):
        raise ScreenError(f"stage {stage} chunk {index}: composed rows differ from the plan; the backend is not "
                          "deterministic or the run directory belongs to another model")
    result = backend.evaluate(cfg, p, member_ids=members, K=K, immune=immune)
    if result.n != len(rows):
        raise ScreenError(f"backend returned {result.n} results for {len(rows)} rows")
    wall_ms = 1000.0 * (time.perf_counter() - start) / len(rows)
    frame = result.to_frame(keys).rename(columns={"genotype_id": "param_key"})
    frame["wall_ms"] = wall_ms
    return store.write_part(stage, index, frame)


def _chunk_task(cfg: ScreenConfig, stage: str, index: int, backend: ScreenBackend, root: str, fmt: str) -> str:
    """Worker entry point: one chunk, from the plan on disk."""
    store = RunStore(root, fmt)
    return str(_evaluate_chunk(cfg, stage, index, backend, _Space(cfg, backend), store, store.read_plan(stage)))


def _run_stage(cfg: ScreenConfig, stage: str, backend: ScreenBackend, space: _Space, store: RunStore,
               pool: Executor | None) -> dict[str, Any]:
    start = time.perf_counter()
    plan = _ensure_plan(cfg, stage, backend, space, store)
    n_chunks = _n_chunks(plan)
    todo = store.missing_parts(stage, n_chunks)
    if pool is None or len(todo) <= 1:
        for index in todo:
            _evaluate_chunk(cfg, stage, index, backend, space, store, plan)
    else:
        futures = [pool.submit(_chunk_task, cfg, stage, index, backend, str(store.root), store.fmt)
                   for index in todo]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return {"stage": stage, "rows": int(len(plan)), "distinct_rows": int(plan["rep"].sum()) if len(plan) else 0,
            "chunks": n_chunks, "chunks_run": len(todo), "wall_s": time.perf_counter() - start}


# ---------------------------------------------------------------------------------------------------------------------
# run directory
# ---------------------------------------------------------------------------------------------------------------------
def _acceptance(cfg: ScreenConfig, backend: ScreenBackend, scoreboard: Any) -> tuple[dict[str, Any], Any]:
    """The screen gate of SPEC 9: (gate record, scoreboard record) for the manifest, or :class:`ScreenError`.

    A screen of the model runs only if the acceptance scoreboard of its profile says ``gate == "pass"`` (every hard
    and hard-q row judged, no hard row failed), unless the config carries the explicit override
    ``require_acceptance = "unverified"`` (hard rows that were not judged are accepted; a hard failure still
    blocks) or ``"any"``. ``scoreboard`` is a ``validation.runner.Scoreboard`` of the run's profile, model version
    and calibration setting; None runs ``run_validation(profile, tiers=("hard",), include_slow=True)``.
    """
    if not backend.gated(cfg):
        return {"applied": False, "gate": None, "required": cfg.require_acceptance, "override": False,
                "note": "no model behind the kernel (toy): the acceptance gate does not apply"}, None
    if scoreboard is None:
        from ..validation.runner import run_validation

        scoreboard = run_validation(cfg.run.profile, tiers=("hard",), include_slow=True, calibrated=cfg.run.calibrated)
    record = scoreboard.to_dict()
    expected = {"model_version": model_version(), "calibrated": bool(cfg.run.calibrated)}
    stale = {k: (record.get(k), v) for k, v in expected.items() if record.get(k) != v}
    if cfg.run.profile not in record["profiles"] or stale:
        raise ScreenError(f"the acceptance scoreboard does not belong to this run (profiles {record['profiles']}, "
                          f"differing (scoreboard, run): {stale})")
    gate = record["gate"]
    allowed = {"pass": ("pass",), "unverified": ("pass", "unverified"), "any": ("pass", "unverified", "fail")}
    if gate not in allowed[cfg.require_acceptance]:
        detail = (f"hard failures: {record['hard_failures']}" if gate == "fail" else
                  f"{record['n_hard_unverified'] + record['n_hard_missing']} hard or hard-q rows were not judged")
        override = "unverified" if gate == "unverified" else "any"
        raise ScreenError(
            f"acceptance gate of profile {cfg.run.profile!r} is {gate.upper()} ({detail}); a screen needs gate PASS "
            f"(SPEC 9). Explicit override, recorded in the run manifest: [screen] require_acceptance = {override!r}")
    return {"applied": True, "gate": gate, "required": cfg.require_acceptance, "override": gate != "pass",
            "hard_failures": list(record["hard_failures"]), "n_hard_unverified": record["n_hard_unverified"],
            "n_hard_missing": record["n_hard_missing"]}, record


def _open_run(cfg: ScreenConfig, backend: ScreenBackend, *, resume: bool, fmt: str | None = None,
              scoreboard: Any = None) -> RunStore:
    """Create or reopen ``runs/<run_id>``; a resume refuses a directory made by another model or backend. A new
    run directory is created only after the acceptance gate (:func:`_acceptance`), whose verdict and override go
    into the manifest (``acceptance``, ``scoreboard``)."""
    store = RunStore(run_dir(cfg), fmt)
    identity = {"config_hash": config_hash(cfg), "model_version": model_version(),
                "backend": backend.fingerprint(cfg)}
    if not resume and store.root.is_dir():
        for name in ("plan", "parts"):
            shutil.rmtree(store.root / name, ignore_errors=True)
        for path in store.root.iterdir():
            if path.is_file() and path.name.split(".")[0] in (*TABLES, "manifest"):
                path.unlink()
    manifest = store.read_manifest()
    if manifest is None:
        acceptance, record = _acceptance(cfg, backend, scoreboard)
        store.root.mkdir(parents=True, exist_ok=True)
        store.write_manifest(build_manifest(cfg, backend.registry(cfg), status="running", acceptance=acceptance,
                                            scoreboard=record, **identity))
    else:
        for key, value in identity.items():
            if manifest.get(key) != value:
                raise ScreenError(f"{store.root}: {key} differs from the run that wrote this directory; "
                                  "rerun with resume=False to start over")
    store.clean_tmp()
    return store


def _guard_common_variants(cfg: ScreenConfig, space: _Space, store: RunStore) -> None:
    """Common-variant scale guard (SPEC 7.7, test G31): refuse to go on with a common allele that fails alone."""
    common = {genotype_id((l,)): l.id for l in space.panel if l.allele_class == "risk_common"}
    if not common:
        return
    evals = _panel_evals(store, cfg, ["N"])
    single = evals[evals["genotype_id"].isin(common.keys())]
    fails = ~np.isnan(single["t_dx7"].to_numpy(dtype=np.float64)) | ~np.isnan(single["t_dx11"].to_numpy(np.float64))
    if fails.any():
        names = sorted(common[g] for g in single["genotype_id"].to_numpy(dtype=object)[fails])
        raise ScreenError(f"common-variant scale guard: {names} fail alone at STD; the screen refuses to run "
                          "(SPEC 7.7, G31)")


def _failing_sets(evals: pd.DataFrame, genotypes: pd.DataFrame) -> pd.DataFrame:
    """Minimal failing sets at ``STD`` among the nominal evaluations (SPEC 7.3 item 4), each with the quarantine
    and caveat labels of its genotype (SPEC 9.6)."""
    columns = ["set_id", "order", "loci", "M11", "t_dx11", "n_subsets", "n_evaluated", "complete", "labels"]
    if evals.empty:
        return pd.DataFrame(columns=columns)
    loci_of = genotypes.set_index("genotype_id")["loci"].to_dict()
    labels_of = genotypes.set_index("genotype_id")["labels"].to_dict()
    ev = evals.drop_duplicates("genotype_id").set_index("genotype_id")
    failing = {frozenset(loci_of[g]): bool(not math.isnan(t)) for g, t in ev["t_dx11"].items()}
    id_of = {frozenset(loci_of[g]): g for g in ev.index}
    records = []
    for rec in minimal_failing_sets(failing):
        gid = id_of[frozenset(rec["loci"])]
        records.append((gid, rec["order"], list(loci_of[gid]), float(ev.at[gid, "M11"]),
                        float(ev.at[gid, "t_dx11"]), rec["n_subsets"], rec["n_evaluated"], rec["complete"],
                        labels_of[gid]))
    out = pd.DataFrame(records, columns=columns)
    out["loci"] = pd.Series(list(out["loci"]), dtype=object)
    return out


def _dose_check(cfg: ScreenConfig, backend: ScreenBackend, space: _Space, evals: pd.DataFrame) -> pd.DataFrame:
    """Same-parameter pairs against the parameter's own curve (SPEC 6.4, 7.6): the nominal ``M11`` of every
    pair of pure single-parameter loci is compared with the curve ``M(theta_p)`` interpolated in ``ln`` of the
    pair's composed multiplier (which is not the product of the two medians inside an obligate complex); a
    deviation beyond ``tau`` is reported as a violation."""
    nominal = evals[evals["member_id"] == NOMINAL_MEMBER].drop_duplicates("genotype_id").set_index("genotype_id")
    curves: dict[str, tuple[list[float], list[float]]] = {}
    for locus in space.dose:
        effect = locus.effects[0]
        gid = genotype_id((locus,))
        if gid in nominal.index:
            x, m = curves.setdefault(effect.param, ([], []))
            x.append(math.log(effect.value))
            m.append(float(nominal.at[gid, "M11"]))
    pairs = [(canonical_set(s), _pure_scale(s[0]).param) for s in enumerate_sets(space.panel, 2)
             if _pure_scale(s[0]) is not None and _pure_scale(s[1]) is not None
             and _pure_scale(s[0]).param == _pure_scale(s[1]).param and _pure_scale(s[0]).param in curves
             and genotype_id(s) in nominal.index]
    deviations = np.zeros(len(pairs))
    if pairs:
        composed = backend.compose(cfg, [s for s, _ in pairs], np.full(len(pairs), NOMINAL_MEMBER)).params
        wild = backend.base(cfg, np.array([NOMINAL_MEMBER]))
        for i, (loci, param) in enumerate(pairs):
            x, m = curves[param]
            at = math.log(float(composed[param][i, 0]) / float(wild[param][0, 0]))
            deviations[i] = float(nominal.at[genotype_id(loci), "M11"]) - float(np.interp(at, x, m))
    dev = np.abs(deviations)
    return pd.DataFrame([{
        "control": "dose_response", "check": "pair_on_parameter_curve", "n": int(dev.size),
        "n_violations": int((dev > cfg.tau).sum()), "value": float(dev.max()) if dev.size else 0.0,
        "passed": bool(not (dev > cfg.tau).any()),
        "detail": f"{len(curves)} curves of {cfg.dose_response_points} points; largest |M11 - curve|"}],
        columns=list(_controls.CONTROL_COLUMNS))


def _confirmation_table(cfg: ScreenConfig, backend: ScreenBackend, space: _Space, store: RunStore) -> pd.DataFrame:
    """The ``confirmation`` table (:data:`CONFIRMATION_COLUMNS`): every reported hit scored again from the
    evaluations of the confirmation stage, next to its nominal numbers from the screen.

    ``confirmed``: at the confirmation numerics the hit is still what its table says - a synthetic failure (table
    ``synthetic``), a class of ``HARMFUL_CLASSES`` (``synergy``) or of ``PROTECTIVE_CLASSES`` (``rescue``). A hit
    whose nominal individual was not part of the screen's own call (ensemble-only evidence) is judged on the
    confirmation run alone.
    """
    hits = _hits(cfg, store)
    if hits.empty:
        return pd.DataFrame(columns=list(CONFIRMATION_COLUMNS))
    key = ["set_id", "phenotype"]
    screen_eps = store.read("epistasis")
    screen_eps = screen_eps[screen_eps["member_id"] == NOMINAL_MEMBER].drop_duplicates(key).set_index(key)
    screen_ev = store.read("evals")
    screen_ev = screen_ev[screen_ev["member_id"] == NOMINAL_MEMBER].drop_duplicates("genotype_id").set_index("genotype_id")
    evals = _stage_evals(store, _STAGE_CONFIRM, cfg.run.profile)
    genotypes = _genotypes_of(store, [_STAGE_CONFIRM], space)
    eps = _epi.epistasis_table(evals, genotypes, tau=cfg.tau, f_floor=cfg.f_floor, lower=_lower(cfg, backend))
    eps = eps.drop_duplicates(key).set_index(key)
    ev = evals.drop_duplicates("genotype_id").set_index("genotype_id")
    family = {"synergy": _epi.HARMFUL_CLASSES, "rescue": _epi.PROTECTIVE_CLASSES}
    rounds = int(_run_params(cfg, backend.base(cfg, np.array([NOMINAL_MEMBER])), cfg.K_confirm,
                             _STAGE_CONFIRM).scalar("num.bisect_rounds"))
    records = []
    for table, rank, set_id, phenotype, order, labels in zip(hits["table"], hits["rank"], hits["set_id"],
                                                               hits["phenotype"], hits["order"], hits["labels"]):
        new = eps.loc[(set_id, phenotype)]
        old = screen_eps.loc[(set_id, phenotype)] if (set_id, phenotype) in screen_eps.index else None
        old_ev = screen_ev.loc[set_id] if set_id in screen_ev.index else None
        get = lambda row, column, default: default if row is None else row[column]
        confirmed = bool(new["synthetic"]) if table == "synthetic" else new["class"] in family[table]
        records.append((
            table, int(rank), set_id, int(order), phenotype, labels,
            float(get(old_ev, "dt", np.nan)), int(get(old_ev, "K", 0)), float(ev.at[set_id, "dt"]),
            int(ev.at[set_id, "K"]), rounds,
            float(get(old, "M_set", np.nan)), float(new["M_set"]), float(get(old, "eps_M", np.nan)),
            float(new["eps_M"]), str(get(old, "class", "")), str(new["class"]), bool(get(old, "synthetic", False)),
            bool(new["synthetic"]), float(get(old_ev, "t_dx7", np.nan)), float(ev.at[set_id, "t_dx7"]),
            float(get(old_ev, "t_dx11", np.nan)), float(ev.at[set_id, "t_dx11"]),
            old is not None and new["class"] == old["class"], confirmed))
    return pd.DataFrame(records, columns=list(CONFIRMATION_COLUMNS))


def _confirm(cfg: ScreenConfig, backend: ScreenBackend, space: _Space, store: RunStore,
             pool: Executor | None) -> dict[str, Any]:
    """Run the confirmation stage on the reported hits, write ``confirmation`` and return its stage record."""
    record = _run_stage(cfg, _STAGE_CONFIRM, backend, space, store, pool)
    table = _confirmation_table(cfg, backend, space, store)
    store.write("confirmation", table)
    store.update_manifest(confirmation={
        "hits": int(len(table)), "confirmed": int(table["confirmed"].sum()) if len(table) else 0,
        "dt_factor": cfg.confirm_dt_factor, "K": cfg.K_confirm, "extra_rounds": cfg.confirm_extra_rounds,
        "top_hits": cfg.top_hits, "hash": frame_hash(table)})
    return record


def _finalize(cfg: ScreenConfig, backend: ScreenBackend, space: _Space, store: RunStore,
              records: Sequence[dict[str, Any]], wall_s: float) -> None:
    """Write the run-level tables of SPEC 7.9 and complete the manifest."""
    stages = stage_ids(cfg)
    evals = _evals_of(store, cfg, stages)
    genotypes = _genotypes_of(store, stages, space)
    store.write("evals", evals)
    store.write("genotypes", genotypes)
    members = backend.members_frame(cfg)
    wt = evals[(evals["order"] == 0) & (evals["member_id"] >= 0)].drop_duplicates("member_id")
    wt = wt.set_index("member_id")
    for column in ("M7", "M11"):
        members[f"{column}_wt"] = wt[column].reindex(members["member_id"]).to_numpy(dtype=np.float64)
    store.write("members", members)
    store.write("draws", backend.draws_frame(cfg))
    eps = _epi.compute_epistasis(store.root)
    summary = store.read("summary")
    nominal = _panel_evals(store, cfg, _nominal_stages(cfg))
    store.write("failing_sets", _failing_sets(nominal, genotypes))

    tables = _epi.candidate_tables(summary, relevance=cfg.relevance, p_robust=cfg.p_robust,
                                   p_fail_single_max=cfg.p_fail_single_max, p_fail_set_min=cfg.p_fail_set_min)
    kinds = {l.id: l.kind for l in space.by_id.values()}
    checks = [_controls.check_controls(evals, eps, genotypes, kinds, tables), _dose_check(cfg, backend, space, evals),
              _controls.overcoupling(summary, genotypes, {l.id: l.allele_class for l in space.loci},
                                     max_frac=cfg.overcoupling_frac)]
    pairs = summary[(summary["order"] == 2) & (summary["phenotype"] == "M11")] if len(summary) else summary
    panel_ids = {l.id for l in space.panel}
    loci_of = genotypes.set_index("genotype_id")["loci"].to_dict()
    pair_loci = [loci_of[s] for s in pairs["set_id"]] if len(pairs) else []
    on_panel = np.array([set(l) <= panel_ids for l in pair_loci], dtype=bool)
    if on_panel.any():
        hits = set(tables["synergy"]["set_id"])
        frame = pd.DataFrame({"locus_a": [l[0] for l in pair_loci], "locus_b": [l[1] for l in pair_loci],
                              "hit": [s in hits for s in pairs["set_id"]]})[on_panel]
        perm = _controls.mapping_permutation(frame, {l.id: l.module for l in space.panel},
                                             n_permutations=cfg.n_permutations, seed=cfg.run.seed)
        checks.append(_controls.permutation_baseline(perm, n_pairs=len(frame), n_observed=int(frame["hit"].sum())))
    store.write("controls", pd.concat(checks, ignore_index=True))
    store.update_manifest(
        status="complete" if cfg.top_hits <= 0 else "confirming", result_hash=frame_hash(evals, exclude=("wall_ms",)),
        stages=list(records),
        timings={"wall_s": wall_s, "worker_ms": float(evals["wall_ms"].sum()) if len(evals) else 0.0,
                 "evaluations": int(len(evals))})


# ---------------------------------------------------------------------------------------------------------------------
# public API (SPEC 8.4)
# ---------------------------------------------------------------------------------------------------------------------
def run_screen(cfg: ScreenConfig, *, resume: bool = True, workers: int | None = None,
               backend: ScreenBackend | None = None, scoreboard: Any = None) -> Path:
    """Run every stage of ``cfg`` and write the run directory of SPEC 7.9; returns ``runs/<run_id>``.

    Acceptance gate (SPEC 9): a screen of the model starts only if the acceptance scoreboard of the profile has
    ``gate == "pass"``, or with the explicit override ``[screen] require_acceptance`` (:func:`_acceptance`);
    otherwise :class:`ScreenError`, before anything is written. ``scoreboard``: a ``Scoreboard`` already computed
    for this profile and model version (default: the hard rows are run here, slow protocols included). The
    verdict, the override and the scoreboard are in ``manifest.json``. Toy-kernel runs are not gated.

    ``resume``: keep the plans and part files already in the run directory and evaluate only what is missing
    (False: start over). ``workers``: processes (default ``cfg.workers``, else ``os.cpu_count()``); 1 runs in
    this process. ``backend``: the injected gene layer and kernel (default :func:`resolve_backend`). The result
    tables and ``manifest["result_hash"]`` do not depend on ``workers`` or on whether the run was interrupted
    and resumed; the evaluations do not depend on ``chunk_rows`` either.

    Confirmation (SPEC 7.7, 7.8): after the tables are written the ``top_hits`` first sets of each candidate
    table are evaluated again at the confirmation numerics (half step, ``K_confirm`` classes, two more bisection
    rounds) and reported in the ``confirmation`` table, whose event times and margins are the ones to quote for a
    hit (``top_hits = 0`` switches it off).

    Worker processes are started with the ``spawn`` method, so that the single-thread BLAS settings are in
    place before numpy is imported there (SPEC 7.5): a script that calls this with ``workers > 1`` needs the
    usual ``if __name__ == "__main__":`` guard, and the backend must be picklable and importable.
    """
    backend = resolve_backend(cfg) if backend is None else backend
    n_workers = workers if workers is not None else (cfg.workers if cfg.workers is not None else os.cpu_count())
    if not n_workers or n_workers < 1:
        raise ScreenError("workers must be >= 1")
    start = time.perf_counter()
    store = _open_run(cfg, backend, resume=resume, scoreboard=scoreboard)
    space = _Space(cfg, backend)
    for var in _THREAD_VARS:                    # before numpy is imported in the (spawned) workers (SPEC 7.5)
        os.environ.setdefault(var, "1")
    pool = (ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context("spawn"))
            if n_workers > 1 else None)
    records = []
    try:
        for stage in stage_ids(cfg):
            records.append(_run_stage(cfg, stage, backend, space, store, pool))
            if stage == "N":
                _guard_common_variants(cfg, space, store)
        _finalize(cfg, backend, space, store, records, time.perf_counter() - start)
        if cfg.top_hits > 0:
            records.append(_confirm(cfg, backend, space, store, pool))
            store.update_manifest(stages=list(records), status="complete")
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    return store.root


def run_chunk(cfg: ScreenConfig, stage: str, index: int, *, backend: ScreenBackend | None = None,
              scoreboard: Any = None) -> Path:
    """Evaluate chunk ``index`` of ``stage`` and write its part file (SPEC 7.5, 8.4); returns the file.

    A pure function of (config, stage, index): the entry point of ``betacell screen run-chunk`` for cluster
    arrays. ``stage`` is an internal stage id (:func:`stage_ids`). The stage's plan is read from the run
    directory, or built and written there if this is the first chunk to run; that needs the earlier stages to
    be complete. ``run_screen(cfg)`` afterwards finds every part in place and only writes the tables. The
    acceptance gate of :func:`run_screen` applies when this call creates the run directory.
    """
    backend = resolve_backend(cfg) if backend is None else backend
    if stage not in stage_ids(cfg):
        raise ScreenError(f"stage {stage!r} is not one of {stage_ids(cfg)} for this config")
    store = _open_run(cfg, backend, resume=True, scoreboard=scoreboard)
    space = _Space(cfg, backend)
    plan = _ensure_plan(cfg, stage, backend, space, store)
    return _evaluate_chunk(cfg, stage, int(index), backend, space, store, plan)


def screen_status(cfg: ScreenConfig) -> pd.DataFrame:
    """Progress of a run directory per stage: ``stage, planned, rows, distinct_rows, chunks, chunks_done``
    (zeros for a stage that has no plan yet). Reads files only."""
    store = RunStore(run_dir(cfg))
    records = []
    for stage in stage_ids(cfg):
        if store.has_plan(stage):
            plan = store.read_plan(stage)
            n = _n_chunks(plan)
            records.append((stage, True, len(plan), int(plan["rep"].sum()) if len(plan) else 0, n,
                            n - len(store.missing_parts(stage, n))))
        else:
            records.append((stage, False, 0, 0, 0, 0))
    return pd.DataFrame(records, columns=["stage", "planned", "rows", "distinct_rows", "chunks", "chunks_done"])
