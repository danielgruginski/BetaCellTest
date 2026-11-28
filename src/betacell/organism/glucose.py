"""Quasi-steady glucose-insulin loop of the organism layer (SPEC 4.4 (O1)-(O2); solver of SPEC 4.7 step 1).

For each daily operating point j (0 = fasting: ``R = R0``, ``inc = 0``; 1 = fed: ``R = meal R0``, ``inc = 1``)::

    (O1)  R_j = ( E_G0 + (S_I/S) I_j ) G_j + k_ren sp(G_j - G_ren, s_ren)
    (O2)  I_j = kappa_I SUM_k B_k Id_k ISR_k(G_j, inc_j) / k_I

This is the Topp / Ha-Satin-Sherman loop at quasi-steady state plus renal loss. :func:`solve_glucose` finds the
root ``G_j`` of the residual ``(O1 right side) - R_j``, which is increasing in ``G_j`` as long as plasma insulin
does not fall with glucose. The cell model enters only through the injected ``insulin_fn`` (the engine passes a
closure over Tier R; see :func:`make_insulin_fn`): this module never imports the fast or slow layers.

Solver (SPEC 4.7 step 1, Appendix B.2): Newton with a finite-difference slope, a FIXED number of iterations for
every row, warm-started from the previous step's glucose (first step: :func:`initial_glucose`). Rows whose
residual is not below ``num.newton_tol R_j`` take the result of a bisection on ``[num.G_lo, num.G_hi]`` instead.
That choice is made PER ROW on the row's own residual, and no step depends on how many rows converged, so a
row's result is bitwise independent of the other rows of its batch (test N07). Without insulin the renal term caps
glucose at :func:`renal_cap` (14.51 mM fasting, 22.2 mM fed at the defaults).

Units: glucose mM; insulin uU/ml; rates per day. Shapes: operating-point axis first, trajectory axis second:
``G``, ``I``, ``R`` are ``(2, N)``; parameters ``(N, 1)`` are read as rows ``(N,)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from ..params import ParamSet
from ..types import INC

__all__ = [
    "InsulinFn", "RestrictFn", "GlucoseSolution",
    "glucose_supply", "initial_glucose", "renal_loss", "renal_cap", "glucose_residual", "required_insulin",
    "plasma_insulin", "make_insulin_fn", "solve_glucose",
]

#: ``insulin_fn(G, inc) -> (I, aux)``. ``G``: glucose ``(2, N)`` mM; ``inc``: incretin state ``(2, 1)`` (0 fasting,
#: 1 fed); ``I``: plasma insulin ``(2, N)`` uU/ml (a trailing class axis of size 1 is accepted); ``aux``: anything
#: the caller wants back at the solution (the engine returns the Tier R ``FastOut``). Must be elementwise in the
#: trajectory axis.
InsulinFn = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, Any]]

#: ``restrict(rows) -> insulin_fn`` for the trajectories ``rows`` (integer indices, ascending) only.
RestrictFn = Callable[[np.ndarray], InsulinFn]

_METHODS = ("newton", "bisect")


def _softplus(x: np.ndarray, s: ArrayLike) -> np.ndarray:
    """``sp(x, s) = s ln(1 + exp(x/s))`` (SPEC 4, helper functions), written overflow-safe as
    ``s [max(z, 0) + ln(1 + exp(-|z|))]`` with ``z = x/s``."""
    z = x / s
    return s * (np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z))))


def _row(p: ParamSet, name: str) -> np.ndarray:
    """Parameter as a row vector that broadcasts against ``(2, N)``: ``(N,)``, or ``(1,)`` if shared by all rows."""
    col = p[name]
    return col[:1, 0] if col.strides[0] == 0 else col[:, 0]


def _flat(x: ArrayLike) -> np.ndarray:
    """Per-trajectory quantity given as scalar, ``(N,)`` or ``(N, 1)`` -> row vector ``(N,)`` or ``(1,)``."""
    return np.asarray(x, dtype=np.float64).reshape(-1)


def _op_rows(x: ArrayLike, label: str) -> np.ndarray:
    """Operating-point array ``(J, N)``, ``(J, N, 1)`` or ``(J,)`` -> ``(J, N)`` / ``(J, 1)``."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0:
        raise ValueError(f"{label} needs the operating-point axis first, got a scalar")
    return arr.reshape(arr.shape[0], -1)


class _Loop(NamedTuple):
    """Coefficients of (O1) as row vectors, each ``(N,)`` or ``(1,)``."""

    E_G0: np.ndarray        #: insulin-independent glucose disposal, 1/day
    SI_S: np.ndarray        #: effective insulin sensitivity ``S_I / S``, ml/uU/day
    k_ren: np.ndarray       #: renal clearance above threshold, 1/day
    G_ren: np.ndarray       #: renal threshold, mM
    s_ren: np.ndarray       #: softness of the renal threshold, mM

    def residual(self, G: np.ndarray, I: np.ndarray, R: np.ndarray) -> np.ndarray:
        """``(O1 right side) - R`` in mM/day."""
        return (self.E_G0 + self.SI_S * I) * G + self.k_ren * _softplus(G - self.G_ren, self.s_ren) - R

    def take(self, rows: np.ndarray) -> "_Loop":
        return _Loop(*(c if c.shape[0] == 1 else c[rows] for c in self))


def _loop(p: ParamSet, S: ArrayLike) -> _Loop:
    return _Loop(E_G0=_row(p, "org.E_G0"), SI_S=_row(p, "org.S_I") / _flat(S), k_ren=_row(p, "org.k_ren"),
                 G_ren=_row(p, "org.G_ren"), s_ren=_row(p, "org.s_ren"))


# ---------------------------------------------------------------------------------------------------------------------
# pieces of (O1)-(O2)
# ---------------------------------------------------------------------------------------------------------------------
def glucose_supply(p: ParamSet) -> np.ndarray:
    """Glucose input ``R_j`` at the two operating points, ``(2, N)`` mM/day: ``R0`` fasting, ``meal R0`` fed
    (SPEC 4.4)."""
    R0 = p["org.R0"][:, 0]
    return np.stack([R0, p["org.meal"][:, 0] * R0])


def initial_glucose(p: ParamSet, G_fed_ref: ArrayLike | None = None) -> np.ndarray:
    """Start value of the first solve of a trajectory, ``(2, N)`` mM: ``(G_fast_ref, G_fed_ref)``
    (SPEC 4.7 step 1, Appendix B.2).

    ``G_fed_ref`` is a reference constant (``Reference.G_fed_ref``, ``(N, 1)``); without it both points start at
    ``org.G_fast_ref``.
    """
    fasting = np.array(p["org.G_fast_ref"][:, 0])
    fed = fasting if G_fed_ref is None else np.broadcast_to(_flat(G_fed_ref), fasting.shape)
    return np.stack([fasting, fed])


def renal_loss(G: ArrayLike, p: ParamSet) -> np.ndarray:
    """Renal glucose loss ``k_ren sp(G - G_ren, s_ren)`` of (O1), mM/day. ``G`` is ``(..., N)``."""
    return _row(p, "org.k_ren") * _softplus(np.asarray(G, dtype=np.float64) - _row(p, "org.G_ren"),
                                            _row(p, "org.s_ren"))


def renal_cap(p: ParamSet, R: ArrayLike | None = None) -> np.ndarray:
    """Glucose without any insulin, ``(R + k_ren G_ren)/(E_G0 + k_ren)``, ``(2, N)`` mM (SPEC 4.4 note).

    The limit of (O1) for ``I = 0`` well above the renal threshold (``sp`` linear): 14.51 mM fasting and 22.2 mM
    fed at the defaults of both profiles. ``R`` defaults to :func:`glucose_supply`.
    """
    R = glucose_supply(p) if R is None else _op_rows(R, "R")
    k_ren = _row(p, "org.k_ren")
    return (R + k_ren * _row(p, "org.G_ren")) / (_row(p, "org.E_G0") + k_ren)


def glucose_residual(G: ArrayLike, I: ArrayLike, p: ParamSet, S: ArrayLike, R: ArrayLike | None = None) -> np.ndarray:
    """Residual of (O1), ``(E_G0 + (S_I/S) I) G + k_ren sp(G - G_ren, s_ren) - R``, mM/day.

    ``G``, ``I``: ``(2, N)``; ``S``: insulin-resistance fold, scalar, ``(N,)`` or ``(N, 1)``; ``R``: ``(2, N)``,
    default :func:`glucose_supply`. Zero at the quasi-steady state; increasing in ``G`` at fixed ``I``.
    """
    R = glucose_supply(p) if R is None else _op_rows(R, "R")
    return _loop(p, S).residual(np.asarray(G, dtype=np.float64), np.asarray(I, dtype=np.float64), R)


def required_insulin(G: ArrayLike, p: ParamSet, S: ArrayLike = 1.0, R: ArrayLike | None = None) -> np.ndarray:
    """Plasma insulin that holds glucose at ``G``: (O1) solved for ``I``, uU/ml.

    ``I = ((R - k_ren sp(G - G_ren, s_ren))/G - E_G0) S/S_I``. With ``G = org.G_fast_ref`` at the fasting point
    this is ``I_ref`` of SPEC 4.6 step 2, renal term included (human 6.79, mouse 5.46 uU/ml). ``G`` is ``(2, N)``
    with ``R`` defaulting to :func:`glucose_supply`; pass ``R`` explicitly for other shapes.
    """
    G = np.asarray(G, dtype=np.float64)
    R = glucose_supply(p) if R is None else np.asarray(R, dtype=np.float64)
    return ((R - renal_loss(G, p)) / G - _row(p, "org.E_G0")) * _flat(S) / _row(p, "org.S_I")


def _class_sum(weight: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``SUM_k weight_k x_k`` over the class axis (last), accumulated class by class.

    The order of the additions is fixed by ``K`` alone, so the sum is bitwise independent of the batch (N07).
    """
    total = weight[..., 0] * x[..., 0]
    for k in range(1, weight.shape[-1]):
        total = total + weight[..., k] * x[..., k]
    return total


def plasma_insulin(ISR: ArrayLike, B: ArrayLike, Id: ArrayLike, kappa_I: ArrayLike, p: ParamSet) -> np.ndarray:
    """Plasma insulin (O2): ``I = kappa_I SUM_k B_k Id_k ISR_k / k_I``, uU/ml.

    ``ISR``: per-cell bioactive secretion ``(..., N, K)`` (``FastOut.ISR``); ``B``, ``Id``: class numbers and
    differentiated fractions ``(N, K)``; ``kappa_I``: ``Reference.kappa_I`` ``(N, 1)``. Returns ``(..., N)``.
    Dedifferentiated cells do not secrete (SPEC 4.3.3).
    """
    secreting = np.asarray(B, dtype=np.float64) * np.asarray(Id, dtype=np.float64)
    return _flat(kappa_I) / _row(p, "org.k_I") * _class_sum(secreting, np.asarray(ISR, dtype=np.float64))


def make_insulin_fn(isr_fn: Callable[[np.ndarray, np.ndarray], Any], B: ArrayLike, Id: ArrayLike,
                    kappa_I: ArrayLike, p: ParamSet) -> InsulinFn:
    """Wrap a per-cell secretion map into the ``insulin_fn`` of :func:`solve_glucose` (O2).

    ``isr_fn(G, inc)`` receives glucose ``(2, N, 1)`` and the incretin state ``(2, 1, 1)`` (they broadcast
    against class arrays ``(N, K)``) and returns a record with a field ``ISR`` of shape ``(2, N, K)``. The engine
    passes ``lambda G, inc: tier_r(G, p, mods, inc, ref)``; the record comes back as ``GlucoseSolution.aux``.

    The secreting number ``B Id`` is taken when the function is made (one solve = one slow state): make a new
    one after the state changes. Insulin equals :func:`plasma_insulin` bitwise.
    """
    secreting = np.asarray(B, dtype=np.float64) * np.asarray(Id, dtype=np.float64)
    scale = _flat(kappa_I) / _row(p, "org.k_I")

    def insulin_fn(G: np.ndarray, inc: np.ndarray) -> tuple[np.ndarray, Any]:
        out = isr_fn(G[..., None], inc[..., None])
        return scale * _class_sum(secreting, np.asarray(out.ISR, dtype=np.float64)), out

    return insulin_fn


# ---------------------------------------------------------------------------------------------------------------------
# solver
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GlucoseSolution:
    """Result of :func:`solve_glucose` (SPEC 8.4)."""

    G: np.ndarray           #: glucose at the operating points, mM  (2, N)
    I: np.ndarray           #: plasma insulin at ``G``, uU/ml  (2, N)
    aux: Any                #: second return value of ``insulin_fn`` evaluated at ``G``
    n_fallback: np.ndarray  #: operating points of the row that took the bisection result, int64 in {0, 1, 2}  (N,)
    residual: np.ndarray    #: residual of (O1) at ``G``, mM/day  (2, N)


def _evaluate(insulin_fn: InsulinFn, G: np.ndarray, inc: np.ndarray) -> tuple[np.ndarray, Any]:
    """Call ``insulin_fn`` and bring its insulin to the shape of ``G``."""
    I, aux = insulin_fn(G, inc)
    I = np.asarray(I, dtype=np.float64)
    if I.ndim == G.ndim + 1 and I.shape[-1] == 1:
        I = I[..., 0]
    if I.shape != G.shape:
        I = np.broadcast_to(I, G.shape)
    return I, aux


def _bisect(insulin_fn: InsulinFn, inc: np.ndarray, loop: _Loop, R: np.ndarray, shape: tuple[int, ...],
            G_lo: float, G_hi: float, n_iter: int) -> np.ndarray:
    """``n_iter`` bisection steps on ``[G_lo, G_hi]`` for every row; the bracket midpoint ``shape``.

    A residual that is positive at ``G_lo`` or negative at ``G_hi`` ends at that limit.
    """
    lo = np.full(shape, G_lo)
    hi = np.full(shape, G_hi)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        above = loop.residual(mid, _evaluate(insulin_fn, mid, inc)[0], R) > 0.0
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    return 0.5 * (lo + hi)


def solve_glucose(insulin_fn: InsulinFn, p: ParamSet, S: ArrayLike, R: ArrayLike, G_init: ArrayLike | None = None,
                  *, inc: ArrayLike | None = None, method: str = "newton",
                  restrict: RestrictFn | None = None, stack_fd: bool = False) -> GlucoseSolution:
    """Quasi-steady glucose at the daily operating points: the root of (O1)-(O2) (SPEC 4.4, 4.7 step 1).

    Parameters
    ----------
    insulin_fn : ``insulin_fn(G, inc) -> (I, aux)``, see :data:`InsulinFn` (build it with :func:`make_insulin_fn`).
    p : parameters; read: ``org.E_G0, S_I, k_ren, G_ren, s_ren, G_fast_ref`` and the solver settings
        ``num.newton_iter, newton_fd, newton_dn, newton_up, newton_tol, newton_slope_min, bisect_iter, G_lo,
        G_hi``.
    S : insulin-resistance fold ``S(t)``, scalar, ``(N,)`` or ``(N, 1)`` (``EnvNow.S``).
    R : glucose input at the operating points, ``(2, N)`` or ``(2, 1)`` mM/day (:func:`glucose_supply`).
    G_init : start value ``(2, N)``: the previous step's solution (warm start). Default: :func:`initial_glucose`
        without the fed reference; on the first step of a trajectory pass
        ``initial_glucose(p, ref.G_fed_ref)``.
    inc : incretin state per operating point; default ``(0, 1)``.
    method : ``"newton"`` (the kernel's solver) or ``"bisect"`` (bisection for every row; the reference of N06).
    restrict : optional ``restrict(rows) -> insulin_fn`` for a subset of trajectories. If given, the bisection
        fall-back evaluates only the rows that need it instead of the whole batch; results are identical.
    stack_fd : evaluate the two points of each finite-difference slope in ONE call of ``insulin_fn``, with
        glucose ``(2 J, N)`` (the points ``G`` then ``G + h``) and ``inc`` ``(2 J, 1)``. For an elementwise
        ``insulin_fn`` (:func:`make_insulin_fn`) the result is identical; it halves the number of calls, which is
        what a small batch pays for. Leave it off for an ``insulin_fn`` that assumes two operating points.

    Newton: ``num.newton_iter`` iterations for every row with slope from a relative step ``num.newton_fd``,
    updates clipped to ``[-newton_dn G, +newton_up G]`` and ``G`` kept in ``[G_lo, G_hi]``. Rows with
    ``|residual| > newton_tol R_j`` (or a non-finite residual) take the bisection result; the choice is per row and
    operating point, counted in ``n_fallback``. Insulin and ``aux`` are those of a final call at the returned ``G``.
    ``G`` is always finite and inside ``[G_lo, G_hi]``; a row whose insulin is non-finite ends at ``G_hi`` with a
    non-finite ``residual`` and ``n_fallback = 2``.
    """
    if method not in _METHODS:
        raise ValueError(f"unknown method {method!r}; known: {_METHODS}")
    loop = _loop(p, S)
    R = _op_rows(R, "R")
    n_op = R.shape[0]
    if inc is None:
        if n_op != INC.shape[0]:
            raise ValueError(f"R has {n_op} operating points; pass inc explicitly")
        inc = INC[:, :, 0]
    else:
        inc = np.asarray(inc, dtype=np.float64).reshape(n_op, 1)
    G0 = initial_glucose(p) if G_init is None else _op_rows(G_init, "G_init")
    shape = np.broadcast_shapes(R.shape, G0.shape, (n_op, p.n), (n_op, loop.SI_S.shape[0]))

    G_lo, G_hi = p.scalar("num.G_lo"), p.scalar("num.G_hi")
    n_bisect = int(p.scalar("num.bisect_iter"))
    if method == "bisect":
        G = _bisect(insulin_fn, inc, loop, R, shape, G_lo, G_hi, n_bisect)
        bad = np.zeros(shape, dtype=bool)
    else:
        fd, slope_min = p.scalar("num.newton_fd"), p.scalar("num.newton_slope_min")
        down, up = p.scalar("num.newton_dn"), p.scalar("num.newton_up")
        G = np.clip(np.broadcast_to(G0, shape), G_lo, G_hi)
        inc_both = np.concatenate([inc, inc])
        for _ in range(int(p.scalar("num.newton_iter"))):
            h = fd * G
            if stack_fd:
                I_both = _evaluate(insulin_fn, np.concatenate([G, G + h]), inc_both)[0]
                f = loop.residual(G, I_both[:n_op], R)
                f_h = loop.residual(G + h, I_both[n_op:], R)
            else:
                f = loop.residual(G, _evaluate(insulin_fn, G, inc)[0], R)
                f_h = loop.residual(G + h, _evaluate(insulin_fn, G + h, inc)[0], R)
            dG = -f * h / np.maximum(f_h - f, slope_min)
            G_new = np.clip(G + np.clip(dG, -down * G, up * G), G_lo, G_hi)
            G = np.where(np.isfinite(G_new), G_new, G)      # a non-finite insulin never makes glucose non-finite

    I, aux = _evaluate(insulin_fn, G, inc)
    res = loop.residual(G, I, R)
    if method == "newton":
        bad = ~(np.abs(res) <= p.scalar("num.newton_tol") * R)
        if bad.any():
            if restrict is None:
                G = np.where(bad, _bisect(insulin_fn, inc, loop, R, shape, G_lo, G_hi, n_bisect), G)
            else:
                rows = np.flatnonzero(bad.any(axis=0))
                R_rows = R if R.shape[1] == 1 else R[:, rows]
                G_rows = _bisect(restrict(rows), inc, loop.take(rows), R_rows, (n_op, rows.shape[0]), G_lo, G_hi,
                                 n_bisect)
                G = G.copy()
                G[:, rows] = np.where(bad[:, rows], G_rows, G[:, rows])
            I, aux = _evaluate(insulin_fn, G, inc)
            res = loop.residual(G, I, R)
    return GlucoseSolution(G=G, I=np.array(I), aux=aux, n_fallback=bad.sum(axis=0), residual=res)
