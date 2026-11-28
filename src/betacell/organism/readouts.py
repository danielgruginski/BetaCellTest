"""Read-outs and outcome definitions of the organism layer (SPEC 4.4 read-outs and (O3); SPEC 5).

* Clinical-style indices from the quasi-steady loop: HbA1c estimate (O3), HOMA-IR, HOMA-B, disposition index
  (:func:`a1c_inf`, :func:`a1c_step`, :func:`homa`, :func:`disposition_index`), and the complete reporting
  record of test O09 (:func:`readouts`).
* Class aggregates: cell number, functional mass ``F = SUM_k B_k Id_k``, secretory capacity ``Sec11``, and
  number-weighted class means (:func:`cell_number`, :func:`functional_mass`, :func:`secretory_capacity`,
  :func:`class_mean`).
* Event definitions of SPEC 5.2: the per-step conditions of ``dx7`` and ``dx11`` with the renal rule, the
  sustained-run counter, and the flags ``ifg`` and ``hypo`` (:func:`dx7_condition`, :func:`dx11_condition`,
  :func:`advance_sustained`, :func:`ifg_flag`, :func:`hypo_flag`).
* The three kinds of loss of SPEC 5.1, never merged, with the exact log decomposition of ``Sec11``
  (:func:`loss_decomposition`), and the outcome class of SPEC 5.4 (:func:`outcome_class`).

Units: glucose mM; insulin uU/ml; HbA1c %; cell number as fraction of the reference adult number; times in days
unless a name says years. Shapes: per-trajectory quantities ``(N,)``; class arrays ``(N, K)``; glucose and
insulin at the two operating points ``(2, N)`` (0 = fasting, 1 = fed). Everything is elementwise in the
trajectory axis. Nothing here reads the fast or slow layers.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from ..params import ParamSet
from ..types import OP_FASTING, OP_FED, OUTCOME_CLASSES, SlowState
from ..units import D_PER_Y

__all__ = [
    "READOUT_NAMES", "LOSS_COMPONENTS", "Homa", "LossDecomposition",
    "mean_glucose", "a1c_inf", "a1c_step", "homa", "disposition_index",
    "cell_number", "functional_mass", "class_mean", "secretory_capacity", "readouts",
    "dx11_glucose_threshold", "dx7_condition", "dx11_condition", "advance_sustained", "ifg_flag", "hypo_flag",
    "loss_decomposition", "outcome_class",
]

#: Keys of :func:`readouts` (the read-outs of SPEC 4.4; test O09). ``_k`` = per class ``(N, K)``, else ``(N,)``.
READOUT_NAMES: tuple[str, ...] = (
    "G_fast", "G_fed", "A1c", "I_fast", "I_fed", "HOMA_IR", "HOMA_B", "DI",
    "B", "F", "Id", "C", "h", "D_cum",
    "B_k", "Id_k", "C_k", "h_k", "D_cum_k",
)

#: Labels of the dominant term of the loss decomposition (SPEC 5.1), in the order number, identity, function.
LOSS_COMPONENTS: tuple[str, ...] = ("death", "dedifferentiation", "secretory_failure")


def _row(p: ParamSet, name: str) -> np.ndarray:
    """Parameter as a row vector ``(N,)``, or ``(1,)`` if shared by all rows."""
    col = p[name]
    return col[:1, 0] if col.strides[0] == 0 else col[:, 0]


def _f64(x: ArrayLike) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


# ---------------------------------------------------------------------------------------------------------------------
# glucose, HbA1c, HOMA
# ---------------------------------------------------------------------------------------------------------------------
def mean_glucose(G: ArrayLike, p: ParamSet) -> np.ndarray:
    """Daily mean glucose ``Gbar = (1 - w_fed) G_fasting + w_fed G_fed`` ``(N,)`` from ``G`` ``(2, N)`` (SPEC 4)."""
    G = _f64(G)
    w_fed = _row(p, "org.w_fed")
    return (1.0 - w_fed) * G[OP_FASTING] + w_fed * G[OP_FED]


def a1c_inf(Gbar: ArrayLike, p: ParamSet) -> np.ndarray:
    """Steady HbA1c estimate of (O3), %: ``A1c_inf = (Gbar + a1c_a)/a1c_b`` with ``Gbar`` in mM.

    The eAG regression (``2.5944 = 46.7/18``, ``1.5944 = 28.7/18``); reference human 4.86%.
    """
    return (_f64(Gbar) + _row(p, "org.a1c_a")) / _row(p, "org.a1c_b")


def a1c_step(A1c: ArrayLike, G: ArrayLike, p: ParamSet, dt: float) -> np.ndarray:
    """One step of (O3), ``dA1c/dt = (A1c_inf - A1c)/tau_A1c``, as exact relaxation over ``dt`` days (SPEC 4.7
    step 4).

    ``A1c`` ``(N,)`` is the current estimate (NaN = not initialised: the result is ``A1c_inf``); ``G`` ``(2, N)``
    the glucose of the step. Returns the new estimate ``(N,)``.
    """
    A1c = _f64(A1c)
    target = a1c_inf(mean_glucose(G, p), p)
    relaxed = target + (A1c - target) * np.exp(-dt / _row(p, "org.tau_A1c"))
    return np.where(np.isnan(A1c), target, relaxed)


class Homa(NamedTuple):
    """Homeostasis-model indices from fasting glucose and insulin."""

    ir: np.ndarray      #: HOMA-IR ``= G I / 22.5``
    b: np.ndarray       #: HOMA-B ``= 20 I / (G - 3.5)``, %; NaN where ``G <= 3.5`` mM (undefined)


def homa(G_fast: ArrayLike, I_fast: ArrayLike, p: ParamSet) -> Homa:
    """HOMA-IR and HOMA-B (SPEC 4.4 read-outs) from fasting glucose (mM) and insulin (uU/ml).

    Reference human: 1.51 and 91%.
    """
    G, I = _f64(G_fast), _f64(I_fast)
    excess = G - _row(p, "org.homa_b_G0")
    defined = excess > 0.0
    b = np.where(defined, _row(p, "org.homa_b_mult") * I / np.where(defined, excess, 1.0), np.nan)
    return Homa(ir=G * I / _row(p, "org.homa_ir_div"), b=b)


def disposition_index(I_fast: ArrayLike, S: ArrayLike, p: ParamSet) -> np.ndarray:
    """Disposition index ``I_fasting S_I/S`` (SPEC 4.4 read-outs): fasting insulin times the effective insulin
    sensitivity. ``S`` is the insulin-resistance fold, scalar, ``(N,)`` or ``(N, 1)``."""
    return _f64(I_fast) * _row(p, "org.S_I") / _f64(S).reshape(-1)


# ---------------------------------------------------------------------------------------------------------------------
# class aggregates
# ---------------------------------------------------------------------------------------------------------------------
def cell_number(B: ArrayLike, p: ParamSet | None = None) -> np.ndarray:
    """Total cell number ``SUM_k B_k`` ``(N,)``.

    With ``p``, classes below ``num.B_extinct`` count as extinct (0): for reporting only (Appendix B.6).
    """
    B = _f64(B)
    if p is not None:
        B = np.where(B < p["num.B_extinct"], 0.0, B)
    return B.sum(axis=-1)


def functional_mass(B: ArrayLike, Id: ArrayLike) -> np.ndarray:
    """Functional mass ``F = SUM_k B_k Id_k`` ``(N,)`` (SPEC 5.1): the number of differentiated, secreting cells."""
    return (_f64(B) * _f64(Id)).sum(axis=-1)


def class_mean(x: ArrayLike, B: ArrayLike) -> np.ndarray:
    """Cell-number-weighted mean of a per-class quantity over classes, ``SUM_k B_k x_k / SUM_k B_k`` ``(N,)``.

    Rows whose total number is exactly 0 get the unweighted mean over classes.
    """
    x, B = _f64(x), _f64(B)
    total = B.sum(axis=-1, keepdims=True)
    alive = total > 0.0
    weight = np.where(alive, B / np.where(alive, total, 1.0), 1.0 / B.shape[-1])
    return (weight * x).sum(axis=-1)


def secretory_capacity(B: ArrayLike, Id: ArrayLike, ISR11: ArrayLike, Sec11_ref: ArrayLike) -> np.ndarray:
    """Secretory capacity at the standard challenge ``(N,)`` (SPEC 5.1, 4.7 step 5):
    ``Sec11 = SUM_k B_k Id_k ISR_k(11 mM, inc = 0) / Sec11_ref``.

    ``ISR11`` ``(N, K)`` is the per-cell secretion at ``org.G_sec11`` with the current slow state (one Tier R call
    by the engine); ``Sec11_ref`` is ``Reference.Sec11_ref`` ``(N, 1)``. 1 at the reference individual.
    """
    return (_f64(B) * _f64(Id) * _f64(ISR11)).sum(axis=-1) / _f64(Sec11_ref).reshape(-1)


def readouts(G: ArrayLike, I: ArrayLike, st: SlowState, p: ParamSet, S: ArrayLike,
             h: ArrayLike | None = None) -> dict[str, np.ndarray]:
    """All read-outs of SPEC 4.4 at one time (the reporting interface of test O09), keys :data:`READOUT_NAMES`.

    ``G``, ``I``: glucose and insulin ``(2, N)`` of the step; ``st``: slow state; ``S``: insulin-resistance fold;
    ``h``: class hazard ``(N, K)`` (``CellAlg.h``; NaN if not given). Per-trajectory values ``(N,)``: fasting and
    fed glucose, HbA1c estimate (the state ``st.A1c``; its steady value where not yet initialised), fasting and
    fed insulin, HOMA-IR, HOMA-B, disposition index, total ``B`` and ``D_cum``, functional mass ``F``, and the
    number-weighted class means of ``Id``, ``C`` and the hazard. Keys ending in ``_k`` are the class arrays.
    """
    G, I = _f64(G), _f64(I)
    h_k = np.full(st.B.shape, np.nan) if h is None else _f64(h)
    index = homa(G[OP_FASTING], I[OP_FASTING], p)
    A1c = np.where(np.isnan(st.A1c), a1c_inf(mean_glucose(G, p), p), st.A1c)
    return {
        "G_fast": G[OP_FASTING], "G_fed": G[OP_FED], "A1c": A1c, "I_fast": I[OP_FASTING], "I_fed": I[OP_FED],
        "HOMA_IR": index.ir, "HOMA_B": index.b, "DI": disposition_index(I[OP_FASTING], S, p),
        "B": cell_number(st.B), "F": functional_mass(st.B, st.Id), "Id": class_mean(st.Id, st.B),
        "C": class_mean(st.C, st.B), "h": class_mean(h_k, st.B), "D_cum": st.D_cum.sum(axis=-1),
        "B_k": st.B, "Id_k": st.Id, "C_k": st.C, "h_k": h_k, "D_cum_k": st.D_cum,
    }


# ---------------------------------------------------------------------------------------------------------------------
# events and flags (SPEC 5.2)
# ---------------------------------------------------------------------------------------------------------------------
def dx11_glucose_threshold(p: ParamSet, G_ren_ref: ArrayLike | None = None) -> np.ndarray:
    """Glucose criterion of ``dx11`` per row, mM: ``org.G_dx11``, or ``org.G_dx7`` for a genotype that changes the
    renal threshold ``org.G_ren`` by more than ``org.ren_change_frac`` (5%) (SPEC 5.2).

    The change is measured against ``G_ren_ref`` (default: the registry default of ``org.G_ren``). Rows under the
    renal rule should carry the flag ``dx11_rule = renal`` in ranked tables (Appendix B.5).
    """
    ref = p.registry["org.G_ren"].default if G_ren_ref is None else _f64(G_ren_ref).reshape(-1)
    G_ren = p["org.G_ren"][:, 0]
    changed = np.abs(G_ren / ref - 1.0) > _row(p, "org.ren_change_frac")
    return np.where(changed, _row(p, "org.G_dx7"), _row(p, "org.G_dx11"))


def dx7_condition(G_fast: ArrayLike, A1c: ArrayLike, p: ParamSet) -> np.ndarray:
    """Per-step condition of ``dx7`` (diagnostic hyperglycaemia), bool ``(N,)``: fasting glucose ``>= org.G_dx7``
    OR HbA1c estimate ``>= org.A1c_dx`` (SPEC 5.2). The mouse profile switches the HbA1c part off."""
    return (_f64(G_fast) >= _row(p, "org.G_dx7")) | (_f64(A1c) >= _row(p, "org.A1c_dx"))


def dx11_condition(G_fast: ArrayLike, Sec11: ArrayLike, p: ParamSet,
                   G_ren_ref: ArrayLike | None = None) -> np.ndarray:
    """Per-step condition of ``dx11`` (loss of the compensated state), bool ``(N,)``: fasting glucose
    ``>=`` :func:`dx11_glucose_threshold` AND ``Sec11 < org.cap_frac`` (SPEC 5.2)."""
    return (_f64(G_fast) >= dx11_glucose_threshold(p, G_ren_ref)) & (_f64(Sec11) < _row(p, "org.cap_frac"))


def advance_sustained(run_d: ArrayLike, t_event: ArrayLike, cond: ArrayLike, t_end_days: float, dt: float,
                      p: ParamSet) -> tuple[np.ndarray, np.ndarray]:
    """Advance the sustained-run counter of an event by one step (SPEC 5.2).

    An event occurs when its condition holds on every step for ``org.sustain_d`` consecutive days; its time is the
    START of that run. ``run_d`` ``(N,)``: days of the current run before this step; ``t_event`` ``(N,)``: event
    time in years since t = 0 (NaN = not yet); ``cond`` bool ``(N,)``: the condition on this step; ``t_end_days``:
    time at the END of this step; ``dt``: step in days. Returns the new ``(run_d, t_event)``; a recorded event
    time is never overwritten.
    """
    t_event = _f64(t_event)
    run = np.where(np.asarray(cond, dtype=bool), _f64(run_d) + dt, 0.0)
    hit = (run >= _row(p, "org.sustain_d")) & np.isnan(t_event)
    return run, np.where(hit, (t_end_days - run) / D_PER_Y, t_event)


def ifg_flag(G_fast: ArrayLike, p: ParamSet) -> np.ndarray:
    """Flag ``ifg`` (impaired fasting glucose), bool: fasting glucose in ``[org.G_ifg, org.G_dx7)``, read at the
    horizon (SPEC 5.2; human 5.6-6.9 mM)."""
    G = _f64(G_fast)
    return (G >= _row(p, "org.G_ifg")) & (G < _row(p, "org.G_dx7"))


def hypo_flag(G_fast: ArrayLike, p: ParamSet) -> np.ndarray:
    """Flag ``hypo``, bool: fasting glucose ``< org.G_hypo`` (human 3.5 mM), read at ``org.t_hypo_y`` (1 year).
    Never counted as protection (SPEC 5.2)."""
    return _f64(G_fast) < _row(p, "org.G_hypo")


# ---------------------------------------------------------------------------------------------------------------------
# loss decomposition (SPEC 5.1)
# ---------------------------------------------------------------------------------------------------------------------
class LossDecomposition(NamedTuple):
    """The three kinds of loss against the wild type of the same member, age and environment (SPEC 5.1)."""

    L_death: np.ndarray         #: ``1 - B/B_wt`` (total cell number); irreversible
    L_dediff: np.ndarray        #: ``SUM_k B_k (1 - Id_k) / SUM_k B_k = 1 - F/B``; reversible
    L_func: np.ndarray          #: ``1 -`` per-cell ISR(11 mM) of differentiated cells relative to wild type
    ln_number: np.ndarray       #: ``ln(B/B_wt)``
    ln_identity: np.ndarray     #: ``ln`` of the ratio of differentiated fractions ``(F/B)/(F_wt/B_wt)``
    ln_function: np.ndarray     #: ``ln`` of the ratio of per-cell secretion ``(Sec11/F)/(Sec11_wt/F_wt)``
    ln_Sec11: np.ndarray        #: ``ln(Sec11/Sec11_wt)`` = the sum of the three terms above
    dominant: np.ndarray        #: label of the most negative term (:data:`LOSS_COMPONENTS`), ``"none"`` if none is
    extinct: np.ndarray         #: bool: total cell number below ``num.B_extinct``


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a/b``; NaN where the denominator is not positive."""
    ok = b > 0.0
    return np.where(ok, a / np.where(ok, b, 1.0), np.nan)


def loss_decomposition(B: ArrayLike, F: ArrayLike, Sec11: ArrayLike, B_wt: ArrayLike, F_wt: ArrayLike,
                       Sec11_wt: ArrayLike, p: ParamSet) -> LossDecomposition:
    """Death, dedifferentiation and per-cell secretory failure, never merged (SPEC 5.1).

    Inputs are the class aggregates of the genotype and of the wild-type run of the same ensemble member at the
    same age and environment, each ``(N,)``: total number ``B = SUM_k B_k`` (:func:`cell_number`), functional mass
    ``F = SUM_k B_k Id_k`` (:func:`functional_mass`) and capacity ``Sec11`` (:func:`secretory_capacity`). They are
    the trajectory records ``"B"``, ``"F"``, ``"Sec11"``.

    Per-cell secretion of differentiated cells is ``Sec11/F`` (number-weighted over differentiated cells), so
    ``Sec11 = B * (F/B) * (Sec11/F)`` and the decomposition
    ``ln(Sec11/Sec11_wt) = ln_number + ln_identity + ln_function`` is exact. An exactly extinct population has
    ``ln_number = -inf`` and NaN fractions; ``dominant`` is then ``"death"``.
    """
    B, F, Sec11 = _f64(B), _f64(F), _f64(Sec11)
    B_wt, F_wt, Sec11_wt = _f64(B_wt), _f64(F_wt), _f64(Sec11_wt)
    frac, frac_wt = _ratio(F, B), _ratio(F_wt, B_wt)                # differentiated fraction
    per_cell, per_cell_wt = _ratio(Sec11, F), _ratio(Sec11_wt, F_wt)    # ISR(11 mM) per differentiated cell
    with np.errstate(divide="ignore", invalid="ignore"):
        ln_number = np.log(_ratio(B, B_wt))
        ln_identity = np.log(_ratio(frac, frac_wt))
        ln_function = np.log(_ratio(per_cell, per_cell_wt))
    extinct = B < _row(p, "num.B_extinct")
    terms = np.nan_to_num(np.stack([ln_number, ln_identity, ln_function]), nan=0.0, neginf=-np.inf, posinf=np.inf)
    worst = np.argmin(terms, axis=0)
    labels = np.array(LOSS_COMPONENTS)[worst]
    dominant = np.where(extinct, LOSS_COMPONENTS[0], np.where(terms.min(axis=0) < 0.0, labels, "none"))
    return LossDecomposition(
        L_death=1.0 - _ratio(B, B_wt), L_dediff=1.0 - frac, L_func=1.0 - _ratio(per_cell, per_cell_wt),
        ln_number=ln_number, ln_identity=ln_identity, ln_function=ln_function,
        ln_Sec11=ln_number + ln_identity + ln_function, dominant=dominant, extinct=extinct)


# ---------------------------------------------------------------------------------------------------------------------
# outcome class (SPEC 5.4)
# ---------------------------------------------------------------------------------------------------------------------
def _event(t: ArrayLike | None, like: np.ndarray) -> np.ndarray:
    """Event indicator from an event time (NaN = no event); all False if the time is not given."""
    return np.zeros(like.shape, dtype=bool) if t is None else ~np.isnan(_f64(t))


def outcome_class(p: ParamSet, *, M7: ArrayLike, M11: ArrayLike, M11_wt: ArrayLike, t_dx7_std: ArrayLike,
                  t_dx11_std: ArrayLike, L_death_early: ArrayLike, L_dediff_early: ArrayLike,
                  L_death_cross: ArrayLike, L_death_end: ArrayLike, hypo: ArrayLike,
                  G_end_std: ArrayLike | None = None, t_dx7_ref: ArrayLike | None = None,
                  G_end_ref: ArrayLike | None = None, M_imm: ArrayLike | None = None,
                  M_imm_wt: ArrayLike | None = None) -> np.ndarray:
    """Outcome class per genotype and member (SPEC 5.4), a string array ``(N,)`` with values from
    ``types.OUTCOME_CLASSES``.

    Parameters (each ``(N,)`` or scalar)
    ----------
    M7, M11, M11_wt : margins of the genotype and ``M11`` of the member's wild type (censored margins sit at the
        bracket end, so the inequalities below read them as bounds).
    t_dx7_std, t_dx11_std : event times at scenario ``STD`` (NaN = no event).
    L_death_early, L_dediff_early : death and dedifferentiation components at ``org.t_loss1_y`` (age 30) at ``STD``.
    L_death_cross : ``L_death`` at the ``dx11`` crossing at ``STD`` (ignored where there is no ``dx11``).
    L_death_end : ``L_death`` at the horizon at ``STD``.
    hypo : the flag of :func:`hypo_flag`.
    G_end_std, G_end_ref, t_dx7_ref : fasting glucose at the horizon at ``STD`` / ``REF`` (for the flag ``ifg``)
        and the ``dx7`` time at ``REF``; evidence of a shifted set-point. Optional: what is not given counts as
        absent.
    M_imm, M_imm_wt : immune margins of the genotype and the wild type; without them (or where NaN) no row is
        ``immune_only``.

    Rules of SPEC 5.4, applied in this order (the table of 5.4 is not exclusive; the first match wins):

    1. ``dx11`` at ``STD``: ``cell_loss`` if ``L_death >= 0.2`` at the crossing or ``>= 0.5`` at the horizon,
       else ``secretory_failure``.
    2. ``L_death >= 0.5`` at the horizon without ``dx11``: ``cell_loss``.
    3. ``hypo``: ``hyperinsulinism``.
    4. ``dx7`` or ``ifg`` at ``REF`` or ``STD`` while ``M7 < M11 - 1``, with death and dedifferentiation
       components below 5% at 30 y: ``set_point``.
    5. ``dx7`` without ``dx11`` at ``STD`` that is not a set-point (a case the table of 5.4 leaves open):
       ``cell_loss`` if ``L_death >= 0.2`` at the horizon, else ``secretory_failure``.
    6. No event at ``STD``: ``reduced_margin`` if ``M11 < M11_wt - 0.25``; else ``immune_only`` if
       ``M_imm < M_imm_wt - 0.25`` (fails only on the immune ladder, read against the wild type because the wild
       type itself fails on ``IMM``); else ``normal``.

    Thresholds: ``org.class_death_cross``, ``class_death_end``, ``class_setpoint_gap``, ``class_loss_small``,
    ``class_margin_drop``.
    """
    M7, M11, M11_wt = _f64(M7), _f64(M11), _f64(M11_wt)
    shape = np.broadcast_shapes(M7.shape, M11.shape, M11_wt.shape, _f64(t_dx7_std).shape, (p.n,))
    like = np.empty(shape)
    dx7_std, dx11_std = _event(t_dx7_std, like), _event(t_dx11_std, like)
    L_end = _f64(L_death_end)
    death_cross, death_end = _row(p, "org.class_death_cross"), _row(p, "org.class_death_end")
    margin_drop, small = _row(p, "org.class_margin_drop"), _row(p, "org.class_loss_small")

    hyperglycaemic = dx7_std | _event(t_dx7_ref, like)
    for G_end in (G_end_std, G_end_ref):
        if G_end is not None:
            hyperglycaemic = hyperglycaemic | ifg_flag(G_end, p)
    set_point = (hyperglycaemic & (M7 < M11 - _row(p, "org.class_setpoint_gap"))
                 & (_f64(L_death_early) < small) & (_f64(L_dediff_early) < small))
    if M_imm is None or M_imm_wt is None:
        immune = np.zeros(shape, dtype=bool)
    else:
        immune = _f64(M_imm) < _f64(M_imm_wt) - margin_drop       # False where either margin is NaN

    normal, set_pt, reduced, secretory, loss, immune_only, hyper = OUTCOME_CLASSES
    conditions = [
        dx11_std & ((_f64(L_death_cross) >= death_cross) | (L_end >= death_end)),
        dx11_std,
        L_end >= death_end,
        np.asarray(hypo, dtype=bool),
        set_point,
        dx7_std & (L_end >= death_cross),
        dx7_std,
        M11 < M11_wt - margin_drop,
        immune,
    ]
    choices = [loss, secretory, loss, hyper, set_pt, loss, secretory, reduced, immune_only]
    return np.select([np.broadcast_to(c, shape) for c in conditions], choices, default=normal)
