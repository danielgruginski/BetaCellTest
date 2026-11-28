"""betacell - mechanistic multi-scale simulation of the pancreatic beta cell (SPEC v1.0).

Theoretical, hypothesis-generating research software: it maps candidate genes onto model parameters and screens
which genetic combinations could theoretically cause beta-cell loss and diabetes. It is not a clinical predictor,
not a diagnostic and not validated against patient data (SPEC 0, 1.3).

Public names are re-exported here. The contracts (``params``, ``types``, ``provenance``, ``units``) are imported
eagerly; the functions of the public API (SPEC 8.4) are resolved lazily from their modules on first access, so
importing ``betacell`` stays cheap and does not require every layer.
"""
from __future__ import annotations

import importlib
from typing import Any

from . import units
from .params import PROFILES, ParamRegistry, ParamSet, ParamSpec, RegistryError, model_version
from .provenance import EQUATIONS_VERSION, LIMITATIONS, STANDING_DISCLAIMER, Provenance, ProvenanceError, Tag
from .types import (CellAlg, EnvNow, Environment, EvalResult, Evaluator, Event, FastMods, FastOut, Margin, Reference,
                    SlowState, StepOut, Trajectory)

__version__ = "0.1.0"

#: Hash of the registry files and of ``EQUATIONS_VERSION`` (SPEC 8.1); part of every row key and run manifest.
MODEL_VERSION: str = model_version()

#: Public API of SPEC 8.4 that lives in modules built after the contracts: name -> module.
_LAZY: dict[str, str] = {
    # fast
    "tier_r": "betacell.fast.reduced",
    "kfus": "betacell.fast.exocytosis",
    "release_fraction": "betacell.fast.exocytosis",
    "simulate_tier_f": "betacell.fast.iom17",
    "summarize": "betacell.fast.iom17",
    "sign_concordance": "betacell.fast.audit",
    # slow
    "cell_algebra": "betacell.slow.cell",
    "simulate_hours": "betacell.slow.hours",
    # organism
    "solve_glucose": "betacell.organism.glucose",
    "load_scenario": "betacell.organism.environment",
    "env_at": "betacell.organism.environment",
    # engine
    "calibrate_reference": "betacell.engine.reference",
    "init_state": "betacell.engine.kernel",
    "step": "betacell.engine.kernel",
    "simulate": "betacell.engine.simulate",
    "critical_margins": "betacell.engine.margins",
    "evaluate": "betacell.engine.evaluate",
    "toy_evaluate": "betacell.engine.toy",
    # genes
    "load_catalog": "betacell.genes.catalog",
    "parse_genotype": "betacell.genes.genotype",
    "sample_effect_draws": "betacell.genes.sampling",
    "compose": "betacell.genes.compose",
    # screen
    "build_ensemble": "betacell.screen.ensemble",
    "enumerate_sets": "betacell.screen.space",
    "run_screen": "betacell.screen.runner",
    "run_chunk": "betacell.screen.runner",
    "compute_epistasis": "betacell.screen.epistasis",
    "rank_tables": "betacell.screen.rank",
    # validation, calibration, report
    "run_validation": "betacell.validation.runner",
    "quarantine": "betacell.validation.runner",
    "calibrate": "betacell.calibration.fit",
    "make_report": "betacell.report.html",
}

__all__ = [
    "__version__", "MODEL_VERSION", "EQUATIONS_VERSION", "STANDING_DISCLAIMER", "LIMITATIONS", "PROFILES", "units",
    "ParamRegistry", "ParamSet", "ParamSpec", "RegistryError", "Provenance", "ProvenanceError", "Tag",
    "FastMods", "FastOut", "SlowState", "Reference", "Event", "Environment", "EnvNow", "CellAlg", "StepOut",
    "Trajectory", "Margin", "EvalResult", "Evaluator",
    *sorted(_LAZY),
]


def __getattr__(name: str) -> Any:
    """Resolve a public API function from its module on first use (PEP 562)."""
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'betacell' has no attribute {name!r}")
    try:
        value = getattr(importlib.import_module(module), name)
    except ModuleNotFoundError as err:
        if err.name == module:
            raise AttributeError(f"betacell.{name} is not available: module {module} is not built yet") from None
        raise
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
