"""One evaluation per composed parameter row (SPEC 7.2, 5.4, 5.5): :func:`evaluate`.

For every row: (1) the demand ladder ``DEM`` (level ``log2 S = 1`` is scenario ``STD``, level 0 is ``REF``);
(2) the bisection rounds for ``M7`` and ``M11``; (3) where asked, the immune ladder ``IMM`` for ``M_imm``. The
fixed-environment outcomes of SPEC 5.5 are read from the ``STD`` level of the ladder run, relative to the wild
type of the same ensemble member in the same environment (SPEC 5.1), which is evaluated in the same batch (once
per distinct wild-type row).

All rows of a call are batched together per stage, and a row's result is bitwise independent of the other rows
(test N07). :class:`EngineEvaluator` wraps :func:`evaluate` for one member as the ``Evaluator`` the screen runner
injects.
"""
from __future__ import annotations

import numpy as np

from ..cache import cache_key
from ..organism.readouts import hypo_flag, loss_decomposition, outcome_class
from ..params import ParamSet
from ..types import EVAL_FLAG_KEYS, EVAL_STD_KEYS, EvalResult, Margin, Reference
from .margins import LadderResult, ladder_margins
from .reference import calibrate_reference, match_rows, wild_type_rows

__all__ = ["evaluate", "EngineEvaluator", "STD_LEVEL", "REF_LEVEL", "STD_RECORDS"]

#: Ladder levels (``log2 S_target``) of scenario ``DEM`` that are the scenarios ``STD`` and ``REF`` (SPEC 7.2).
STD_LEVEL: float = 1.0
REF_LEVEL: float = 0.0

#: Records kept from the ladder run for the outcomes of SPEC 5.5.
STD_RECORDS: tuple[str, ...] = ("G_fast", "I_fast", "A1c", "B", "F", "Sec11", "D_cum")


def _nearest(t_years: np.ndarray, t: float) -> int:
    """Index of the record closest to time ``t`` (years)."""
    return int(np.argmin(np.abs(t_years - t)))


def _std_outcomes(dem: LadderResult, p: ParamSet, own: np.ndarray, wild: np.ndarray, M_imm: np.ndarray,
                  ) -> dict[str, np.ndarray]:
    """Outcomes of SPEC 5.5 at scenario ``STD`` for the rows ``own`` against their wild-type rows ``wild``
    (indices into the evaluated batch)."""
    i_std, i_ref = dem.level_index(STD_LEVEL), dem.level_index(REF_LEVEL)
    t_years = dem.t_years
    at_std = {name: dem.records[name][:, :, i_std] for name in STD_RECORDS}                # (T, n_all)
    t_dx7 = dem.t_event["dx7"][own, i_std]
    t_dx11 = dem.t_event["dx11"][own, i_std]

    def losses(t_index: np.ndarray | int):
        """Loss decomposition (SPEC 5.1) at one record per row."""
        pick = lambda name, rows: at_std[name][t_index, rows]
        return loss_decomposition(pick("B", own), pick("F", own), pick("Sec11", own),
                                  pick("B", wild), pick("F", wild), pick("Sec11", wild), p)

    std: dict[str, np.ndarray] = {"t_dx7": t_dx7, "t_dx11": t_dx11}
    for label, name in (("30", "org.t_loss1_y"), ("45", "org.t_loss2_y"), ("60", "org.t_loss3_y")):
        loss = losses(_nearest(t_years, p.scalar(name)))
        std[f"L_death_{label}"], std[f"L_dediff_{label}"], std[f"L_func_{label}"] = (
            loss.L_death, loss.L_dediff, loss.L_func)
    end = losses(-1)
    crossing = np.minimum(np.searchsorted(t_years, np.nan_to_num(t_dx11, nan=t_years[-1])), t_years.shape[0] - 1)
    at_crossing = losses(crossing)

    floor = p.scalar("num.B_extinct")
    std["F_end"] = at_std["F"][-1, own]
    std["lnF"] = np.log(np.maximum(std["F_end"], floor) / np.maximum(at_std["F"][-1, wild], floor))
    one_year = _nearest(t_years, p.scalar("org.t_hypo_y"))
    std["D_cum"] = at_std["D_cum"][-1, own]
    std["G_fast_1y"] = at_std["G_fast"][one_year, own]
    std["G_fast_end"] = at_std["G_fast"][-1, own]
    std["I_fast_1y"] = at_std["I_fast"][one_year, own]
    std["A1c_end"] = at_std["A1c"][-1, own]
    std["hypo"] = hypo_flag(std["G_fast_1y"], p)
    std["class"] = outcome_class(
        p, M7=dem.margin["dx7"][own], M11=dem.margin["dx11"][own], M11_wt=dem.margin["dx11"][wild],
        t_dx7_std=t_dx7, t_dx11_std=t_dx11, L_death_early=std["L_death_30"], L_dediff_early=std["L_dediff_30"],
        L_death_cross=at_crossing.L_death, L_death_end=end.L_death, hypo=std["hypo"],
        G_end_std=std["G_fast_end"], t_dx7_ref=dem.t_event["dx7"][own, i_ref],
        G_end_ref=dem.records["G_fast"][-1, own, i_ref], M_imm=M_imm[own], M_imm_wt=M_imm[wild])
    return {key: std[key] for key in EVAL_STD_KEYS}


def evaluate(p: ParamSet, ref: Reference, *, K: int | None = None, immune: bool | np.ndarray = False) -> EvalResult:
    """Evaluate every composed parameter row (SPEC 7.2): margins, immune margin and ``STD`` outcomes.

    Parameters
    ----------
    p : composed parameters, ``N`` rows (gene effects already applied; ``genes.compose.compose``).
    ref : reference constants of the rows' ensemble members from ``calibrate_reference`` on their wild-type
        parameters (``N`` rows, or one row if all rows belong to one member). It must carry the wild-type rows
        (``Reference.wt``): losses and outcome classes are defined against the member's wild type.
    K : class count; default (and required to equal) that of ``ref``.
    immune : run the immune ladder ``IMM`` for these rows (scalar or bool ``(N,)``; SPEC 7.2: singles and
        genotypes with an immune-interface or apoptosis locus). Elsewhere ``M_imm`` is NaN.

    Returns
    -------
    EvalResult with ``margin`` (``M7``, ``M11`` on ``DEM``; censor flags; ``nonmonotone``), ``M_imm`` / ``c_imm``
    (bracket midpoint of the first failing ``IMM`` level, no bisection), ``std`` with the keys of
    ``types.EVAL_STD_KEYS`` and ``flags`` with those of ``types.EVAL_FLAG_KEYS``. ``clipped`` and
    ``extrapolated`` are composition flags (SPEC 6.4) and are False here; the caller copies them from
    ``ComposeReport``. Rows flagged ``invalid`` must not be scored.

    Cost: 12 ladder trajectories plus 4 to 8 bisection trajectories per row (plus 7 with ``immune``), and the
    same once per distinct wild type.
    """
    n = p.n
    ref = match_rows(ref, n)
    if K is not None and K != ref.K:
        raise ValueError(f"K = {K} but the Reference was calibrated for K = {ref.K}")
    run_immune = np.array(np.broadcast_to(np.asarray(immune, dtype=bool), (n,)))

    # the wild type of every row, in the row's environment and numerics, evaluated once per distinct row
    wt = wild_type_rows(p, ref)
    _, first, inverse = np.unique(wt.row_keys(), return_index=True, return_inverse=True)
    batch = ParamSet.concat([p, wt.take(first)])
    batch_ref = ref.take(np.concatenate([np.arange(n), first]))
    own, wild = np.arange(n), n + inverse
    immune_all = np.concatenate([run_immune, np.bincount(inverse, weights=run_immune, minlength=first.shape[0]) > 0])

    dem = ladder_margins(batch, batch_ref, "DEM", K=K, record=STD_RECORDS)
    n_all = batch.n
    M_imm = np.full(n_all, np.nan)
    c_imm = np.zeros(n_all, dtype=np.int8)
    nonmonotone = dem.nonmonotone["dx7"] | dem.nonmonotone["dx11"]
    n_fallback, invalid = dem.n_fallback.copy(), dem.invalid.copy()
    if immune_all.any():
        rows = np.flatnonzero(immune_all)
        imm = ladder_margins(batch.take(rows), batch_ref.take(rows), "IMM", events=("dx11",), rounds=0, K=K)
        M_imm[rows], c_imm[rows] = imm.margin["dx11"], imm.censor["dx11"]
        nonmonotone[rows] |= imm.nonmonotone["dx11"]
        n_fallback[rows] += imm.n_fallback
        invalid[rows] |= imm.invalid

    std = _std_outcomes(dem, p, own, wild, M_imm)
    flags = {"clipped": np.zeros(n, dtype=bool), "extrapolated": np.zeros(n, dtype=bool),
             "nonmonotone": nonmonotone[own], "n_fallback": n_fallback[own], "invalid": invalid[own] | invalid[wild]}
    margin = Margin(M7=dem.margin["dx7"][own], c7=dem.censor["dx7"][own], M11=dem.margin["dx11"][own],
                    c11=dem.censor["dx11"][own], nonmonotone=nonmonotone[own])
    return EvalResult(margin=margin, M_imm=np.where(run_immune, M_imm[own], np.nan),
                      c_imm=np.where(run_immune, c_imm[own], 0).astype(np.int8), std=std,
                      flags={key: flags[key] for key in EVAL_FLAG_KEYS})


class EngineEvaluator:
    """:func:`evaluate` for one ensemble member behind the ``Evaluator`` protocol of the screen runner
    (``evaluator(p, immune=...)``). Picklable; the reference is calibrated on first use in each process.

    Parameters
    ----------
    wt : the member's wild-type parameters, one row (run-level numerics already applied).
    K : class count (SPEC 4.8; 1 for nominal stages, 3 for ensemble stages and hits).
    """

    def __init__(self, wt: ParamSet, K: int = 3) -> None:
        if wt.n != 1:
            raise ValueError("EngineEvaluator serves one member: wt must have exactly one row")
        self.wt, self.K = wt, int(K)
        self._ref: Reference | None = None

    @property
    def ref(self) -> Reference:
        """Reference constants of the member (SPEC 4.6), computed once."""
        if self._ref is None:
            self._ref = calibrate_reference(self.wt, self.K)
        return self._ref

    @property
    def fingerprint(self) -> str:
        """Identifies the evaluator for the resume check of the screen runner."""
        return cache_key("engine", self.wt.row_keys().tolist(), self.K)

    def __call__(self, p: ParamSet, *, immune: bool | np.ndarray = False) -> EvalResult:
        return evaluate(p, self.ref, K=self.K, immune=immune)
