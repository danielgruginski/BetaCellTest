"""Shared pytest fixtures for betacell.

Regression values of SPEC Appendix B were produced at the registry defaults WITHOUT a calibrated overlay, so the
registry fixtures here load with ``calibrated=False``; a later ``calibrated_<profile>.yaml`` does not move them.
"""
from __future__ import annotations

import os

# single-threaded BLAS before numpy is imported (SPEC 7.5): results must not depend on thread count
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pytest

from betacell.params import PROFILES, ParamRegistry, ParamSet

#: Reference constants of SPEC 4.6 at the defaults (RUN-V): name -> (human, mouse, unit of the last printed digit).
#: The implementation must agree "to the printed digits, last digit +-1". ``kappa_I`` is the value of the validation
#: prototype with the transporter balance (R1) solved to convergence (SPEC 8.4.1; 83706 / 65217 with two passes).
RUNV_REFERENCE: dict[str, tuple[float, float, float]] = {
    "kappa_I": (83716.0, 65235.0, 1.0),
    "J_th": (0.216, 0.380, 1e-3),
    "K_TJ": (0.346, 0.346, 1e-3),
    "J_set": (0.312, 0.380, 1e-3),
    "T_ref": (0.446, 0.586, 1e-3),
    "c_ref": (0.1082, 0.0690, 1e-4),
    "phiCa_ref": (0.657, 0.488, 1e-3),
    "kap": (0.499, 0.500, 1e-3),
    "att_ref": (0.500, 0.500, 1e-3),
    "CHOP_ref": (0.0154, 0.0154, 1e-4),
    "R_ref": (0.0016, 0.0016, 1e-4),
    "Jsyn_ref": (0.499, 0.499, 1e-3),
    "TX_ref": (0.269, 0.269, 1e-3),
    "Prime_ref": (0.102, 0.102, 1e-3),
    "I_ref": (6.79, 5.46, 1e-2),
    "G_fed_ref": (5.38, 6.60, 1e-2),
    "GF_ref": (0.085, 0.087, 1e-3),
}


def _printed_close(value: float, printed: float, last_digit: float) -> bool:
    """True if ``value`` agrees with a printed number to its last digit +-1 (plus half a digit of rounding)."""
    return abs(float(value) - printed) <= 1.5 * last_digit


@pytest.fixture(scope="session")
def reg_human() -> ParamRegistry:
    """Human registry at the SPEC defaults (no calibrated overlay)."""
    return ParamRegistry.load("human", calibrated=False)


@pytest.fixture(scope="session")
def reg_mouse() -> ParamRegistry:
    """Mouse registry at the SPEC defaults (no calibrated overlay)."""
    return ParamRegistry.load("mouse", calibrated=False)


@pytest.fixture(params=PROFILES)
def profile(request) -> str:
    """Parametrised over both species profiles."""
    return request.param


@pytest.fixture
def reg(profile, reg_human, reg_mouse) -> ParamRegistry:
    """Registry of the parametrised ``profile`` (SPEC defaults)."""
    return reg_human if profile == "human" else reg_mouse


@pytest.fixture
def p_human(reg_human) -> ParamSet:
    """One-row human ParamSet (wild type, reference individual)."""
    return reg_human.defaults()


@pytest.fixture
def p_mouse(reg_mouse) -> ParamSet:
    """One-row mouse ParamSet (wild type, reference individual)."""
    return reg_mouse.defaults()


@pytest.fixture
def p(reg) -> ParamSet:
    """One-row ParamSet of the parametrised ``profile``."""
    return reg.defaults()


@pytest.fixture
def rng() -> np.random.Generator:
    """Seeded generator for tests that need random inputs."""
    return np.random.default_rng(20261128)


@pytest.fixture(scope="session")
def runv_reference() -> dict[str, dict[str, tuple[float, float]]]:
    """SPEC 4.6 reference constants per profile: ``runv_reference["human"]["kappa_I"] == (printed, last_digit)``."""
    return {
        "human": {k: (v[0], v[2]) for k, v in RUNV_REFERENCE.items()},
        "mouse": {k: (v[1], v[2]) for k, v in RUNV_REFERENCE.items()},
    }


@pytest.fixture(scope="session")
def printed_close():
    """Function ``(value, printed, last_digit) -> bool`` for "to the printed digits, last digit +-1" comparisons."""
    return _printed_close
