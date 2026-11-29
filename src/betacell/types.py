"""Cross-unit contracts (SPEC 8.3). All arrays are float64 unless a field says otherwise.

Shapes (SPEC 3.3): trajectory axis ``N`` is axis 0 of every parameter and state array; class axis ``K`` is axis 1
of slow-state arrays ``(N, K)``; parameters broadcast as ``(N, 1)``; the operating-point axis ``J = 2``
(0 = fasting, 1 = fed) is a LEADING axis of fast-map outputs ``(2, N, K)``.

Units (SPEC 3.1): glucose mM; Ca uM; insulin uU/ml; secretion granules/min/cell; slow / organism time in days;
ages and event times in years; cell number as fraction of the reference adult number; margins in log2 of the
insulin-resistance fold.

Additions to the SPEC 8.3 listing (all optional, with defaults, so code written from the SPEC still works):
``Reference.Prime_ref`` (the regression constant of SPEC 4.6 step 7), ``Reference.wt`` (the wild-type parameter
rows the constants were computed from), ``StepOut.n_fallback``, ``Environment.horizon_y`` and ``Environment.name``. ``SlowState.births`` is the bookkeeping state of Appendix B.1
item 5.
"""
from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, NamedTuple, Protocol, Sequence, runtime_checkable

import numpy as np

from .params import ParamSet, data_path

__all__ = [
    "OP_FASTING", "OP_FED", "INC", "FFA_MODES", "EVENT_KINDS", "CLAMPS", "OUTCOME_CLASSES",
    "STANDARD_RECORDS", "EVAL_STD_KEYS", "EVAL_FLAG_KEYS",
    "class_nodes", "load_environments",
    "FastMods", "FastOut", "SlowState", "Reference", "Event", "Environment", "EnvNow", "CellAlg", "StepOut",
    "Trajectory", "Margin", "EvalResult", "Evaluator",
]

OP_FASTING: int = 0     #: index of the fasting operating point on the leading axis J
OP_FED: int = 1         #: index of the fed operating point

#: Incretin state at the two operating points, shaped ``(2, 1, 1)`` to broadcast against ``(2, N, K)`` (SPEC 4.4).
INC: np.ndarray = np.array([0.0, 1.0]).reshape(2, 1, 1)
INC.setflags(write=False)

#: Lipid modes of SPEC 4.5; the index is the numeric code of the registry parameter ``env.ffa_mode``.
FFA_MODES: tuple[str, ...] = ("off", "const", "obesity")
EVENT_KINDS: tuple[str, ...] = ("remove_cells", "set_param", "scale_param")
#: Counterfactual clamps of ``simulate(..., clamps=...)`` (SPEC 7.7).
CLAMPS: tuple[str, ...] = ("hazard", "identity", "store", "gamma")
#: Outcome classes of SPEC 5.4 (values of ``EvalResult.std["class"]``).
OUTCOME_CLASSES: tuple[str, ...] = ("normal", "set_point", "reduced_margin", "secretory_failure", "cell_loss",
                                    "immune_only", "hyperinsulinism")

#: Record names ``simulate(record=...)`` understands; each is an array ``(T, N)`` in ``Trajectory.records``.
#: Extensive quantities (``B``, ``F``, ``D_cum``, ``births``) are sums over classes; all other per-class quantities
#: are cell-number-weighted means over classes. The suffix ``_k`` on a per-class name (``"B_k"``, ``"Id_k"`` ...)
#: asks for the unaggregated array ``(T, N, K)``.
STANDARD_RECORDS: tuple[str, ...] = (
    "G_fast", "G_fed", "I_fast", "I_fed", "A1c", "S", "FFA", "E", "age",        # organism and environment
    "B", "F", "D_cum", "births", "Sec11",                                       # number, functional mass, capacity
    "gamma", "C", "Bp", "s_ER", "X", "Mh", "Id", "O",                           # slow states
    "U", "att", "R", "CHOP", "Jsyn", "TX", "ROS", "W", "Prime", "h", "rho", "S_id",   # CellAlg
    "PF_fast", "PF_fed", "c_bar", "J_bar", "J_raw_bar",                         # fast read-outs
)

#: Keys of ``EvalResult.std`` (scenario ``STD``; SPEC 5.5 and the ``evals`` table of 7.9), each ``(N,)``.
#: ``hypo`` is bool, ``class`` is a string array with values from :data:`OUTCOME_CLASSES`; ``t_dx7`` / ``t_dx11``
#: are years since t = 0 with NaN = no event before the horizon. ``lnF`` is ``ln(F / F_wt)`` at the horizon;
#: ``F_end`` is the functional mass ``F = SUM_k B_k Id_k`` itself (fraction of the reference adult cell number),
#: which ``eps_F`` floors before taking the logarithm (SPEC 7.6).
EVAL_STD_KEYS: tuple[str, ...] = (
    "t_dx7", "t_dx11", "lnF", "F_end",
    "L_death_30", "L_death_45", "L_death_60",
    "L_dediff_30", "L_dediff_45", "L_dediff_60",
    "L_func_30", "L_func_45", "L_func_60",
    "D_cum", "G_fast_1y", "G_fast_end", "I_fast_1y", "A1c_end", "hypo", "class",
)
#: Keys of ``EvalResult.flags``, each ``(N,)``: bool except ``n_fallback`` (integer count of bisection fall-backs).
EVAL_FLAG_KEYS: tuple[str, ...] = ("clipped", "extrapolated", "nonmonotone", "n_fallback", "invalid")


def class_nodes(K: int) -> tuple[np.ndarray, np.ndarray]:
    """Heterogeneity classes of SPEC 4.8: nodes ``z`` ``(K,)`` and weights ``w`` ``(K,)`` (sum 1).

    Gauss-Hermite nodes on the log hazard half-point, ``K_P,k = K_P exp(sigma_het z_k)``. ``K = 1``: ``z = (0)``;
    ``K = 3``: ``z = (-sqrt 3, 0, +sqrt 3)``, ``w = (1/6, 2/3, 1/6)``; otherwise ``hermegauss(K)`` with
    normalised weights.
    """
    if K < 1:
        raise ValueError("K must be >= 1")
    if K == 1:
        return np.array([0.0]), np.array([1.0])
    if K == 3:
        return np.array([-np.sqrt(3.0), 0.0, np.sqrt(3.0)]), np.array([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0])
    z, w = np.polynomial.hermite_e.hermegauss(K)
    return z, w / w.sum()


def load_environments() -> dict[str, Any]:
    """Parsed ``data/environments.toml``: ``{"meta": ..., "scenario": {id: {...}}, "drug": {name: {...}}}``.

    The schema is documented at the top of that file. ``organism/environment.py: load_scenario`` turns a scenario
    table into an :class:`Environment`; ``fast/protocols.py`` reads the drug clamps.
    """
    return tomllib.loads(data_path("environments.toml").read_text(encoding="utf-8"))


def _row_index(n: int, idx: Any) -> np.ndarray:
    return np.atleast_1d(np.arange(n)[idx])


# ---------------------------------------------------------------------------------------------------------------------
# fast layer
# ---------------------------------------------------------------------------------------------------------------------
class FastMods(NamedTuple):
    """Slow-state modifiers handed to Tier R (SPEC 4.1). Each ``(N, K)``; wild type: ``gamma = 0``, others 1."""

    gamma: np.ndarray   #: adaptation, additive shift of the metabolic signal (R3)
    m_ox: np.ndarray    #: mitochondrial competence ``Mh * mt`` (R3)
    s_ER: np.ndarray    #: SERCA integrity (R6)
    C: np.ndarray       #: insulin store (R8)


class FastOut(NamedTuple):
    """Output record of Tier R (SPEC 4.1). Each ``(2, N, K)`` (both operating points) or ``(N, K)`` (one glucose)."""

    J: np.ndarray       #: glycolytic flux, fraction of glucokinase Vmax (R2)
    J_raw: np.ndarray   #: oxidative flux ``J m_ox`` (R3)
    J_m: np.ndarray     #: metabolic signal ``max(J_raw + gamma, 0)`` (R3)
    o: np.ndarray       #: K(ATP) open fraction, in [0, 1] (R4)
    PF: np.ndarray      #: active (plateau) fraction, in [0, 1] (R5)
    c: np.ndarray       #: mean cytosolic Ca, uM (R6)
    c_er: np.ndarray    #: ER Ca, uM (R6)
    GF: np.ndarray      #: granule flux, granules/min/cell (R10); drives workload
    ISR: np.ndarray     #: bioactive insulin secretion ``GF q_ins proc``, granule-equivalents/min/cell (R10)
    Tr: np.ndarray      #: proinsulin translation, fraction of maximum (R11)
    amp: np.ndarray     #: amplification factor (R7)
    eta: np.ndarray     #: released fraction of the resupply flux (R9)


# ---------------------------------------------------------------------------------------------------------------------
# slow layer
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class SlowState:
    """Slow state of all trajectories and classes (SPEC 4.3). Mutated in place by ``engine.kernel.step``.

    Per class, each ``(N, K)``: the states of the table in SPEC 4.3. Per trajectory, each ``(N,)``: ``A1c``, ``age``.
    """

    gamma: np.ndarray   #: adaptation of glucose sensitivity; reference 0; bounded by +-gam_max
    C: np.ndarray       #: insulin store; reference 1
    Bp: np.ndarray      #: folding capacity (chaperone pool); reference 1
    s_ER: np.ndarray    #: SERCA integrity; reference 1
    X: np.ndarray       #: oxidative damage; reference 1
    Mh: np.ndarray      #: healthy fraction of mitochondrial capacity; reference 1
    Id: np.ndarray      #: differentiated fraction of the class; reference 1
    B: np.ndarray       #: cell number of the class, fraction of the reference adult number; reference ``w_k B0``
    D_cum: np.ndarray   #: cumulative deaths of the class (bookkeeping)
    births: np.ndarray  #: cumulative births of the class (bookkeeping; ``B = B(0) + births - D_cum``)
    O: np.ndarray       #: IAPP oligomer burden; ``O_ref`` at reference, unused while ``slow.iapp_on = 0``
    A1c: np.ndarray     #: HbA1c estimate, %; NaN until the first step initialises it at ``A1c_inf``  (N,)
    age: np.ndarray     #: age, years  (N,)

    CLASS_FIELDS = ("gamma", "C", "Bp", "s_ER", "X", "Mh", "Id", "B", "D_cum", "births", "O")
    ROW_FIELDS = ("A1c", "age")

    @classmethod
    def reference(cls, n: int, w: Sequence[float] | np.ndarray, *, B0: Any = 1.0, age0: Any = 20.0,
                  O: Any = 0.0) -> "SlowState":
        """Reference state for ``n`` trajectories and class weights ``w`` ``(K,)``: ``gamma = 0``; ``C, Bp, s_ER,
        X, Mh, Id = 1``; ``B_k = w_k B0``; ``D_cum = births = 0``; ``A1c = NaN``; ``age = age0``.

        ``B0``, ``age0`` and ``O`` are scalars or per-row arrays (``(N,)`` or ``(N, 1)``).
        """
        w = np.asarray(w, dtype=np.float64).reshape(1, -1)
        k = w.shape[1]
        one = np.ones((n, k))
        col = lambda v: np.broadcast_to(np.asarray(v, dtype=np.float64).reshape(-1, 1), (n, 1))
        return cls(gamma=np.zeros((n, k)), C=one.copy(), Bp=one.copy(), s_ER=one.copy(), X=one.copy(),
                   Mh=one.copy(), Id=one.copy(), B=w * col(B0), D_cum=np.zeros((n, k)), births=np.zeros((n, k)),
                   O=one * col(O), A1c=np.full(n, np.nan), age=np.array(col(age0)[:, 0]))

    @property
    def n(self) -> int:
        return self.B.shape[0]

    @property
    def k(self) -> int:
        return self.B.shape[1]

    def copy(self) -> "SlowState":
        """Deep copy (states are mutated in place by the kernel)."""
        return SlowState(**{f.name: np.array(getattr(self, f.name)) for f in dataclasses.fields(self)})

    def take(self, idx: Any) -> "SlowState":
        """Rows selected by an integer array, boolean mask or slice (copies)."""
        rows = _row_index(self.n, idx)
        return SlowState(**{f.name: np.array(getattr(self, f.name)[rows]) for f in dataclasses.fields(self)})

    def validate(self) -> None:
        """Raise ``ValueError`` unless every field is float64 with the contract shape."""
        n, k = self.B.shape
        for name in self.CLASS_FIELDS:
            arr = getattr(self, name)
            if arr.shape != (n, k) or arr.dtype != np.float64:
                raise ValueError(f"SlowState.{name}: expected float64 ({n}, {k}), got {arr.dtype} {arr.shape}")
        for name in self.ROW_FIELDS:
            arr = getattr(self, name)
            if arr.shape != (n,) or arr.dtype != np.float64:
                raise ValueError(f"SlowState.{name}: expected float64 ({n},), got {arr.dtype} {arr.shape}")


@dataclass(frozen=True, eq=False)
class Reference:
    """Reference constants of one or more ensemble members (SPEC 4.6), computed by ``calibrate_reference`` from the
    WILD-TYPE parameters and never recomputed for mutants. One row per ``ParamSet`` row.

    Scalars per member are ``(N, 1)``; ``rho_norm`` is ``(N, K)``; ``z`` and ``w`` are ``(K,)``.
    """

    kappa_I: np.ndarray     #: plasma insulin per unit secretion: ``I = kappa_I SUM_k B_k Id_k ISR_k / k_I`` (O2)
    J_th: np.ndarray        #: ``hill(G_thr, K_GK, n_GK)`` of the wild type; fixes ``o_th`` (R4)
    K_TJ: np.ndarray        #: ``hill(G_T, K_GK, n_GK)`` of the wild type (R11)
    J_set: np.ndarray       #: daily mean oxidative flux at reference; set-point of the adaptation (S16)
    T_ref: np.ndarray       #: daily mean translation ``Tr`` at reference (S1)
    GF_ref: np.ndarray      #: daily mean granule flux at reference, granules/min; workload ``W = GFbar/GF_ref``
    c_ref: np.ndarray       #: daily mean cytosolic Ca at reference, uM (S13)
    phiCa_ref: np.ndarray   #: daily mean of ``hill(c_er, K_f, h_f)`` at reference (S2)
    kap: np.ndarray         #: clearance constant making ``Ubar = 1`` at reference (S3)
    att_ref: np.ndarray     #: daily mean translational attenuation at reference (S13)
    CHOP_ref: np.ndarray    #: daily mean CHOP at reference (S8, S15)
    R_ref: np.ndarray       #: daily mean IRE1 hyperactivation at reference
    Jsyn_ref: np.ndarray    #: un-normalised folded-proinsulin yield at reference (S5)
    TX_ref: np.ndarray      #: un-normalised TXNIP at reference (S9)
    ROS_ref: np.ndarray     #: ``rho_m + rho_er + rho_tx`` (S10)
    Sec11_ref: np.ndarray   #: per-cell ``ISR(11 mM, inc = 0)`` at the reference state (capacity ``Sec11``)
    I_ref: np.ndarray       #: fasting plasma insulin of the reference individual, uU/ml
    G_fed_ref: np.ndarray   #: fed glucose of the reference individual, mM
    O_ref: np.ndarray       #: IAPP oligomer burden at reference, ``k_nuc/k_clr`` (0 while the module is off)
    rho_norm: np.ndarray    #: ``h_ref,k / rho0``: balances replication against hazard per class  (N, K)
    z: np.ndarray           #: class nodes  (K,)
    w: np.ndarray           #: class weights, sum 1  (K,)
    Prime_ref: np.ndarray | None = None     #: priming at reference (SPEC 4.6 step 7); regression value only  (N, 1)
    #: Wild-type parameter rows of the members (the argument of ``calibrate_reference``), one row per Reference
    #: row. The engine needs them for everything defined against "the same member's wild type" (SPEC 5.1, 5.4,
    #: the ``gamma`` clamp of 7.7); None for references built by hand.
    wt: ParamSet | None = None

    ROW_FIELDS = ("kappa_I", "J_th", "K_TJ", "J_set", "T_ref", "GF_ref", "c_ref", "phiCa_ref", "kap", "att_ref",
                  "CHOP_ref", "R_ref", "Jsyn_ref", "TX_ref", "ROS_ref", "Sec11_ref", "I_ref", "G_fed_ref", "O_ref")

    @classmethod
    def build(cls, n: int = 1, K: int = 1, **values: Any) -> "Reference":
        """Reference with the given constants broadcast to contract shapes and every other constant NaN.

        For unit tests and stubs that need only some constants (Tier R needs ``J_th`` and ``K_TJ``). ``z`` and
        ``w`` default to :func:`class_nodes` of ``K``; ``rho_norm`` and ``Prime_ref`` accept scalars or arrays;
        ``wt`` is a ``ParamSet`` of ``n`` rows (or one row, tiled).
        """
        z, w = class_nodes(K)
        z = np.asarray(values.pop("z", z), dtype=np.float64)
        w = np.asarray(values.pop("w", w), dtype=np.float64)
        k = z.shape[0]
        out: dict[str, Any] = {"z": z, "w": w}
        out["rho_norm"] = np.array(np.broadcast_to(np.asarray(values.pop("rho_norm", np.nan), dtype=np.float64),
                                                   (n, k)))
        if "Prime_ref" in values:
            out["Prime_ref"] = np.array(np.broadcast_to(
                np.asarray(values.pop("Prime_ref"), dtype=np.float64).reshape(-1, 1), (n, 1)))
        wt = values.pop("wt", None)
        if wt is not None:
            if wt.n not in (1, n):
                raise ValueError(f"Reference.wt has {wt.n} rows for {n} reference rows")
            out["wt"] = wt if wt.n == n else wt.tile(n)
        for name in cls.ROW_FIELDS:
            v = np.asarray(values.pop(name, np.nan), dtype=np.float64).reshape(-1, 1)
            out[name] = np.array(np.broadcast_to(v, (n, 1)))
        if values:
            raise TypeError(f"unknown Reference fields {sorted(values)}")
        return cls(**out)

    @property
    def n(self) -> int:
        return self.kappa_I.shape[0]

    @property
    def K(self) -> int:
        return self.z.shape[0]

    def take(self, idx: Any) -> "Reference":
        """Rows selected by an integer array, boolean mask or slice (``z``, ``w`` are shared)."""
        rows = _row_index(self.n, idx)
        out: dict[str, Any] = {"z": self.z, "w": self.w, "rho_norm": self.rho_norm[rows]}
        for name in self.ROW_FIELDS:
            out[name] = getattr(self, name)[rows]
        if self.Prime_ref is not None:
            out["Prime_ref"] = self.Prime_ref[rows]
        if self.wt is not None:
            out["wt"] = self.wt.take(rows)
        return Reference(**out)

    def repeat(self, n: int) -> "Reference":
        """Each row ``n`` times consecutively (matches :meth:`ParamSet.repeat`)."""
        return self.take(np.repeat(np.arange(self.n), n))

    def tile(self, n: int) -> "Reference":
        """The whole block ``n`` times (matches :meth:`ParamSet.tile`)."""
        return self.take(np.tile(np.arange(self.n), n))


class CellAlg(NamedTuple):
    """Algebraic slow quantities of one step, from ``slow.cell.cell_algebra`` (SPEC 4.7 step 2). Each ``(N, K)``.

    ``U``, ``att``, ``R``, ``CHOP`` are DAILY MEANS over the two operating points (``Ubar`` ... of SPEC 4.3).
    """

    U: np.ndarray           #: unfolded-proinsulin burden, daily mean; 1 at reference (S3)
    att: np.ndarray         #: translational attenuation, daily mean (S3)
    R: np.ndarray           #: IRE1 hyperactivation, daily mean (S4)
    CHOP: np.ndarray        #: terminal UPR output, daily mean (S4)
    Jsyn: np.ndarray        #: folded proinsulin to granules, normalised; 1 at reference (S5)
    Bp_inf: np.ndarray      #: target of the chaperone pool (S7)
    TX: np.ndarray          #: TXNIP, normalised; 1 at reference (S9)
    s_inf: np.ndarray       #: target of SERCA integrity (S8)
    ROS: np.ndarray         #: ROS = target of oxidative damage X; 1 at reference (S10)
    W: np.ndarray           #: workload ``GFbar/GF_ref`` (S6)
    Prime: np.ndarray       #: BCL-2-family priming ratio (S13)
    h: np.ndarray           #: death hazard, 1/day (S14)
    rho: np.ndarray         #: replication rate, 1/day (S15)
    S_id: np.ndarray        #: identity stress (S12)
    gam_inf: np.ndarray     #: target of the adaptation gamma (S16)
    Mh_inf: np.ndarray      #: target of mitochondrial health (S11, relaxation form)
    tau_Mh: np.ndarray      #: effective time constant of Mh, days (S11)
    J_bar: np.ndarray       #: daily mean glycolytic flux
    J_raw_bar: np.ndarray   #: daily mean oxidative flux
    c_bar: np.ndarray       #: daily mean cytosolic Ca, uM


# ---------------------------------------------------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Event:
    """One scheduled event (SPEC 4.5). ``t_years`` is simulation time since t = 0 (not age), snapped to the grid.

    ``remove_cells``: ``B *= 1 - value``. ``set_param`` / ``scale_param``: parameter ``name`` is set to / multiplied
    by ``value`` from ``t_years`` on (drug clamps). Field order is that of SPEC 8.3: build with keywords.
    """

    t_years: float
    kind: Literal["remove_cells", "set_param", "scale_param"]
    name: str | None = None
    value: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in EVENT_KINDS:
            raise ValueError(f"unknown event kind {self.kind!r}; known: {EVENT_KINDS}")
        if self.name is not None and not isinstance(self.name, str):
            raise TypeError("Event.name must be a parameter name or None; pass value=... by keyword")
        if self.kind == "remove_cells":
            if self.name is not None:
                raise ValueError("remove_cells takes no parameter name")
            if not 0.0 <= float(self.value) <= 1.0:
                raise ValueError("remove_cells value must be a fraction in [0, 1]")
        elif not self.name:
            raise ValueError(f"{self.kind} needs a parameter name")
        if float(self.t_years) < 0.0:
            raise ValueError("Event.t_years must be >= 0")

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "Event":
        """Build from a TOML / YAML table ``{t_years, kind, name?, value}``."""
        extra = set(m) - {"t_years", "kind", "name", "value"}
        if extra:
            raise ValueError(f"unknown event keys {sorted(extra)}")
        return cls(t_years=float(m["t_years"]), kind=m["kind"], name=m.get("name"), value=float(m["value"]))


def _row_array(value: Any, label: str) -> np.ndarray:
    arr = np.array(value, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Environment.{label} must be finite")
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True, eq=False)
class Environment:
    """Environment of ``N`` trajectories (SPEC 4.5). ``S_target``, ``FFA``, ``E`` are ``(N,)`` (scalars and length-1
    arrays broadcast to the longest).

    ``S(t) = S_mult * S_target^min(t/ramp, 1)``; ``FFA(t) = clip(FFA_env + FFA_add, 0, 1)`` with ``FFA_env`` 0
    (``ffa_mode = "off"``), ``FFA`` (``"const"``) or ``(S - 1)/(S + 2)`` (``"obesity"``); ``E(t) = E_env(t) + E_add``
    with ``E_env`` = ``E`` or, from its start time on, the value of the last started segment of ``E_schedule``
    ``((t_start_y, value), ...)``. ``S_mult``, ``FFA_add``, ``E_add`` are gene handles read from the ``ParamSet``
    (``env.S_mult`` ...), not fields of this class.
    """

    S_target: np.ndarray                        #: final insulin-resistance fold  (N,)
    ramp_y: float = 10.0                        #: ramp duration, years
    ffa_mode: str = "off"                       #: one of :data:`FFA_MODES`
    FFA: np.ndarray | float = 0.0               #: lipid load in mode "const", in [0, 1]  (N,)
    E: np.ndarray | float = 0.0                 #: autoimmune pressure = cytokine level  (N,)
    E_schedule: tuple = ()                      #: piecewise-constant ``((t_start_y, value), ...)``, ascending
    events: tuple[Event, ...] = ()
    age0: float = 20.0                          #: age at t = 0, years
    horizon_y: float | None = None              #: scenario horizon, years; None = ``num.horizon_y``
    name: str = ""                              #: scenario id (``"STD"``, ``"DEM"`` ...); informational

    def __post_init__(self) -> None:
        if self.ffa_mode not in FFA_MODES:
            raise ValueError(f"unknown ffa_mode {self.ffa_mode!r}; known: {FFA_MODES}")
        arrays = {k: _row_array(getattr(self, k), k) for k in ("S_target", "FFA", "E")}
        n = max(a.shape[0] for a in arrays.values())
        for key, arr in arrays.items():
            if arr.shape[0] not in (1, n):
                raise ValueError(f"Environment.{key}: length {arr.shape[0]} does not broadcast to {n} rows")
            full = np.array(np.broadcast_to(arr, (n,)))
            full.setflags(write=False)
            object.__setattr__(self, key, full)
        if np.any(self.S_target <= 0.0):
            raise ValueError("Environment.S_target must be positive")
        sched = tuple((float(t), float(v)) for t, v in self.E_schedule)
        if any(b[0] <= a[0] for a, b in zip(sched, sched[1:])):
            raise ValueError("Environment.E_schedule start times must be strictly ascending")
        object.__setattr__(self, "E_schedule", sched)
        events = tuple(self.events)
        if not all(isinstance(e, Event) for e in events):
            raise TypeError("Environment.events must contain Event objects")
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "ramp_y", float(self.ramp_y))
        object.__setattr__(self, "age0", float(self.age0))
        if self.ramp_y <= 0.0:
            raise ValueError("Environment.ramp_y must be positive")

    @property
    def n(self) -> int:
        return self.S_target.shape[0]

    def with_changes(self, **changes: Any) -> "Environment":
        """Copy with fields replaced (``dataclasses.replace``)."""
        return dataclasses.replace(self, **changes)

    def take(self, idx: Any) -> "Environment":
        """Rows selected by an integer array, boolean mask or slice."""
        rows = _row_index(self.n, idx)
        return dataclasses.replace(self, S_target=self.S_target[rows], FFA=self.FFA[rows], E=self.E[rows])

    def repeat(self, n: int) -> "Environment":
        """Each row ``n`` times consecutively (matches :meth:`ParamSet.repeat`)."""
        return self.take(np.repeat(np.arange(self.n), n))

    def tile(self, n: int) -> "Environment":
        """The whole block ``n`` times (matches :meth:`ParamSet.tile`)."""
        return self.take(np.tile(np.arange(self.n), n))


class EnvNow(NamedTuple):
    """Environment at one time, from ``organism.environment.env_at`` (SPEC 4.7 step 0). Each ``(N, 1)``."""

    S: np.ndarray       #: insulin-resistance fold (includes ``env.S_mult``)
    FFA: np.ndarray     #: lipid load in [0, 1] (includes ``env.FFA_add``)
    E: np.ndarray       #: autoimmune pressure = cytokine level ``cyt`` (includes ``env.E_add``)


# ---------------------------------------------------------------------------------------------------------------------
# engine
# ---------------------------------------------------------------------------------------------------------------------
class StepOut(NamedTuple):
    """Result of one kernel step (SPEC 4.7)."""

    G: np.ndarray           #: glucose at the two operating points, mM  (2, N)
    I: np.ndarray           #: plasma insulin at the two operating points, uU/ml  (2, N)
    fast: FastOut           #: Tier R output at both points  (2, N, K)
    alg: CellAlg            #: algebraic slow quantities at the OLD state  (N, K)
    Sec11: np.ndarray       #: capacity at the standard challenge after the update  (N,)
    n_fallback: np.ndarray | None = None    #: bisection fall-backs of this step per row, integer  (N,)


@dataclass
class Trajectory:
    """Result of ``engine.simulate.simulate``.

    ``records[name]`` is ``(T, N)`` for the names of :data:`STANDARD_RECORDS` (``(T, N, K)`` for ``_k`` names) at
    the times ``t_years`` ``(T,)``. ``t_dx7`` / ``t_dx11`` ``(N,)``: start of the sustained run in years since
    t = 0, NaN if the event did not occur before the horizon (SPEC 5.2). ``flags``: ``"invalid"`` bool ``(N,)``
    (a state invariant of SPEC 7.7 was violated; never score the row), ``"n_fallback"`` integer ``(N,)``.
    """

    t_years: np.ndarray
    records: dict[str, np.ndarray]
    t_dx7: np.ndarray
    t_dx11: np.ndarray
    final: SlowState
    flags: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class Margin:
    """Safety margins of ``engine.margins.critical_margins`` (SPEC 5.3). Each ``(N,)``.

    ``M7`` / ``M11`` are ``log2 S*`` (bracket midpoints). ``c7`` / ``c11`` are censor flags, int8: ``-1`` = fails at
    the lowest ladder level (the margin is reported as ``num.ladder_lo`` and means "<="), ``+1`` = no failure up to
    the highest level (reported as ``num.ladder_hi``, means ">="), ``0`` = bracketed. ``nonmonotone`` is bool:
    a non-failing ladder level above a failing one.
    """

    M7: np.ndarray
    c7: np.ndarray
    M11: np.ndarray
    c11: np.ndarray
    nonmonotone: np.ndarray

    @property
    def n(self) -> int:
        return np.shape(self.M11)[0]

    def take(self, idx: Any) -> "Margin":
        rows = _row_index(self.n, idx)
        return Margin(**{f.name: np.asarray(getattr(self, f.name))[rows] for f in dataclasses.fields(self)})


@dataclass
class EvalResult:
    """One evaluation per row (SPEC 7.2), from ``engine.evaluate.evaluate`` or ``engine.toy.toy_evaluate``.

    ``M_imm`` ``(N,)`` is ``log2 E*`` on scenario ``IMM`` (NaN where the immune ladder was not run) with censor
    flag ``c_imm`` (int8, as in :class:`Margin`). ``std`` holds the fixed-environment outcomes at scenario ``STD``
    under the keys of :data:`EVAL_STD_KEYS`; ``flags`` the diagnostics under :data:`EVAL_FLAG_KEYS`.
    """

    margin: Margin
    M_imm: np.ndarray
    c_imm: np.ndarray
    std: dict[str, np.ndarray] = field(default_factory=dict)
    flags: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.margin.n

    def take(self, idx: Any) -> "EvalResult":
        """Rows selected by an integer array, boolean mask or slice (e.g. the inverse index of a deduplication)."""
        rows = _row_index(self.n, idx)
        return EvalResult(margin=self.margin.take(rows), M_imm=np.asarray(self.M_imm)[rows],
                          c_imm=np.asarray(self.c_imm)[rows],
                          std={k: np.asarray(v)[rows] for k, v in self.std.items()},
                          flags={k: np.asarray(v)[rows] for k, v in self.flags.items()})

    @classmethod
    def concat(cls, results: Sequence["EvalResult"]) -> "EvalResult":
        """Stack the rows of several results that carry the same ``std`` and ``flags`` keys."""
        if not results:
            raise ValueError("nothing to concatenate")
        first = results[0]
        for r in results[1:]:
            if set(r.std) != set(first.std) or set(r.flags) != set(first.flags):
                raise ValueError("EvalResults carry different std / flags keys")
        cat = lambda get: np.concatenate([np.asarray(get(r)) for r in results])
        margin = Margin(**{f.name: cat(lambda r, name=f.name: getattr(r.margin, name))
                           for f in dataclasses.fields(Margin)})
        return cls(margin=margin, M_imm=cat(lambda r: r.M_imm), c_imm=cat(lambda r: r.c_imm),
                   std={k: cat(lambda r, k=k: r.std[k]) for k in first.std},
                   flags={k: cat(lambda r, k=k: r.flags[k]) for k in first.flags})

    def to_frame(self, ids: Sequence[str] | np.ndarray):
        """pandas DataFrame, one row per evaluation, with the result columns of ``evals`` (SPEC 7.9):
        ``genotype_id, M7, c7, M11, c11, M_imm, c_imm``, the ``std`` keys, then the ``flags`` keys.

        The runner adds ``member_id, stage, profile, K, dt, wall_ms``.
        """
        import pandas as pd

        ids = list(ids)
        if len(ids) != self.n:
            raise ValueError(f"{len(ids)} ids for {self.n} rows")
        cols: dict[str, Any] = {
            "genotype_id": ids,
            "M7": np.asarray(self.margin.M7), "c7": np.asarray(self.margin.c7),
            "M11": np.asarray(self.margin.M11), "c11": np.asarray(self.margin.c11),
            "M_imm": np.asarray(self.M_imm), "c_imm": np.asarray(self.c_imm),
        }
        for key, val in self.std.items():
            cols[key] = np.asarray(val)
        flags = dict(self.flags)
        flags["nonmonotone"] = np.asarray(self.margin.nonmonotone) | np.asarray(
            flags.get("nonmonotone", False), dtype=bool)
        order = [k for k in EVAL_FLAG_KEYS if k in flags] + [k for k in flags if k not in EVAL_FLAG_KEYS]
        for key in order:
            cols[key] = np.asarray(flags[key])
        return pd.DataFrame(cols)


@runtime_checkable
class Evaluator(Protocol):
    """The evaluation function injected into the screen runner (SPEC section 10, U6).

    One composed parameter row in, one :class:`EvalResult` row out; ``immune`` asks for the ``IMM`` ladder (scalar
    or bool ``(N,)``). Implementations: a closure over ``engine.evaluate.evaluate`` with the member's ``Reference``,
    and ``engine.toy.ToyEvaluator``. Must be batch independent (test N07) and picklable for worker processes.
    """

    def __call__(self, p: ParamSet, *, immune: bool | np.ndarray = False) -> EvalResult: ...
