"""Unit constants and conversions (SPEC 3.1). Conversions live only here.

Layer units: Tier F time in ms; Tier R algebraic (glucose mM, Ca uM, secretion granules/min/cell); slow and
organism layers in days (hours-mode constants carry the suffix ``_h`` and are in hours); glucose mM; insulin
uU/ml; cell number as fraction of the reference adult number; age in years; margins in log2 of insulin-resistance
fold.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "MGDL_PER_MM", "MS_PER_MIN", "MS_PER_S", "S_PER_MIN", "MIN_PER_H", "H_PER_DAY", "D_PER_Y", "D_PER_WEEK",
    "ALLOWED_UNITS",
    "mm_to_mgdl", "mgdl_to_mm", "years_to_days", "days_to_years", "hours_to_days", "days_to_hours",
    "weeks_to_days", "min_to_ms", "ms_to_min", "per_s_to_per_ms",
]

MGDL_PER_MM: float = 18.016     #: mg/dl of glucose per mM (SPEC 3.1)
MS_PER_MIN: float = 60000.0     #: Tier F time unit is ms
MS_PER_S: float = 1000.0        #: granule-pool rate constants are given per second (SPEC 4.2: ``ts = 0.001``)
S_PER_MIN: float = 60.0         #: the factor 60 of (R10) and of ``ISR_F``
MIN_PER_H: float = 60.0
H_PER_DAY: float = 24.0         #: hours-mode <-> days-mode
D_PER_Y: float = 365.0          #: slow / organism time unit is the day; ages are in years
D_PER_WEEK: float = 7.0         #: mouse results are quoted in weeks

#: Unit strings accepted by the parameter registry (SPEC 8.2: "a unit string that is not in the allowed list").
#: ``"1"`` = dimensionless, ``"rel"`` = relative to the reference value, ``"fold"`` = multiplicative fold,
#: ``"code"`` = integer-coded switch, ``"count"`` = integer count, ``"file"`` = unit of the author model file
#: (Tier F constants whose unit SPEC 4.2 does not spell out).
ALLOWED_UNITS: frozenset[str] = frozenset({
    "1", "rel", "fold", "code", "count", "%", "log2", "file",
    # concentrations
    "mM", "uM", "uU/ml",
    # time and rates
    "ms", "s", "min", "hour", "day", "year", "1/ms", "1/s", "1/day", "1/(uM s)",
    # organism fluxes
    "mM/day", "ml/(uU day)",
    # secretion
    "granules/min",
    # electrophysiology (Tier F)
    "mV", "pS", "nS", "fF", "uM/ms", "uM/(fA ms)",
})


def mm_to_mgdl(glucose_mM):
    """Glucose mM -> mg/dl."""
    return np.asarray(glucose_mM, dtype=np.float64) * MGDL_PER_MM


def mgdl_to_mm(glucose_mgdl):
    """Glucose mg/dl -> mM."""
    return np.asarray(glucose_mgdl, dtype=np.float64) / MGDL_PER_MM


def years_to_days(t_years):
    """Years -> days (365-day year, SPEC 3.1)."""
    return np.asarray(t_years, dtype=np.float64) * D_PER_Y


def days_to_years(t_days):
    """Days -> years."""
    return np.asarray(t_days, dtype=np.float64) / D_PER_Y


def hours_to_days(t_hours):
    """Hours -> days."""
    return np.asarray(t_hours, dtype=np.float64) / H_PER_DAY


def days_to_hours(t_days):
    """Days -> hours."""
    return np.asarray(t_days, dtype=np.float64) * H_PER_DAY


def weeks_to_days(t_weeks):
    """Weeks -> days."""
    return np.asarray(t_weeks, dtype=np.float64) * D_PER_WEEK


def min_to_ms(t_min):
    """Minutes -> ms (Tier F protocols)."""
    return np.asarray(t_min, dtype=np.float64) * MS_PER_MIN


def ms_to_min(t_ms):
    """ms -> minutes."""
    return np.asarray(t_ms, dtype=np.float64) / MS_PER_MIN


def per_s_to_per_ms(rate_per_s):
    """Rate constant 1/s -> 1/ms (the ``ts = 0.001`` of SPEC 4.2)."""
    return np.asarray(rate_per_s, dtype=np.float64) / MS_PER_S
