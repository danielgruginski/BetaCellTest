# betacell - implementation specification (SPEC v1.0)

Repository `/home/user/beta-cell-sim`, Python package `betacell` (src layout). Python 3.13, numpy 2.5, scipy 1.18,
pandas 3.0, matplotlib 3.11, PyYAML 6.0, pytest 9 are installed; `pyarrow` is not (declared dependency, CSV fallback).

User goal (verbatim): *"The goal is to map, from candidate genes into the inner works of the beta cell, what genetic
combinations could theoretically trigger the loss of those cells and diabetes"*.

This document is self-contained: an engineer implements a build unit (section 10) from this file alone.

---------------------------------------------------------------------------------------------------------------------

## 0. Status, epistemic rule, provenance tags

**What this software is.** Theoretical, hypothesis-generating research software. It is not a clinical predictor, not
a diagnostic and not validated against patient data. Every gene -> parameter mapping is a modelling assumption. The
software must print provenance and confidence next to every result (section 7.9).

**Epistemic rule (binding for code, data files and docs).** No number, equation or gene fact may be presented as
sourced unless its tag says so. Every registry parameter, every catalog effect and every acceptance range carries one
of these tags; the loaders reject entries without one.

| Tag | Meaning |
|---|---|
| `SRC-FILE` | Read this session in an author-distributed or curated model file saved under the scratchpad. `SRC-FILE+` means the spec author re-read that line in the saved file (IOM 1.7 + Chen file, Ha 2016 `human.ode`). Plain `SRC-FILE` means a research sweep read it and the spec author saw the sweep's transcription. |
| `HPO` | Gene -> disease -> inheritance taken from the HPO 2026-09-02 release files parsed by the gene research sweep. Says nothing about mechanism. |
| `SNIPPET` | Seen only as a web-search digest by a research sweep. The page was not opened. Weak. |
| `RECALLED` | From model memory, not verified this session. |
| `DERIVED` | Arithmetic from tagged inputs. |
| `RUN-P` | Number produced by one of the three design prototypes this session. |
| `RUN-S` | Number produced by the spec author's check prototype of the merged kernel (Appendix A). Human profile, one class, **pre-validation defaults** (plateau law `1 - exp(-D_+/3.5)`, `g_Kbg = 0.02`, explicit store update, WFS1 leak x2.5, no EIF2AK3 start-value term). Kept as the evidence behind the design decisions of section 2. Where a `RUN-S` and a `RUN-V` number exist for the same quantity, `RUN-V` is the value at the defaults of this document; the two differ by at most 0.15 in margins and 2% in glucose for the genotypes of Appendix A.2 except where Appendix B.1 says otherwise. |
| `CAL:<test ids>` | Free constant. Default is a prototype value; the calibration stage sets the final value against the named tests. Never literature-derived. |
| `ASSUMED` | Modelling or engineering choice of this specification. |
| `RUN-V` | Number produced by the independent validation prototype (Appendix B): written from this document's text, not from the spec author's code; human and mouse profiles, K = 1 and K = 3, Tier F, hours mode. |
| `CALIBRATED: <reason>` | Value or equation changed by the validation prototype so that the specified model behaves as required; the reason names the test. Still a free constant, never literature-derived. All such changes are listed in Appendix B.1. |

No journal full text was opened by anyone this session (network restriction). The strongest provenance in this
document is author model code. Every acceptance range is an `ASSUMED` tolerance around a fact that is at best `SNIPPET`.

**What the spec author ran (`RUN-S`).** An about 300-line numpy prototype of the merged kernel of section 4 (Tier R + slow
layer + organism, one class) at
`/tmp/claude-0/-home-user/401f2697-cd68-55dc-88f9-2ec89f1f6e63/scratchpad/design/spec_proto/` (`kernel.py`,
`panel.py`, `t_*.py`). It is a reference for build units U1, U3, U4 and U8, not code to import. Results: Appendix A.

**What the validation prototype ran (`RUN-V`).** A second, independent prototype written from the text of sections 4-7
(not from `spec_proto`) at `/tmp/claude-0/-home-user/401f2697-cd68-55dc-88f9-2ec89f1f6e63/scratchpad/design/proto/`
(`model.py` Tier R + slow + organism with K classes; `tierF.py` the 17-state ODE model; `t08_hours.py` hours mode;
`genes.py` 71 catalog alleles; `t*.py` checks). With the pre-validation defaults it reproduced the `RUN-S` reference
constants, the earlier behaviour table of 4.1 and Appendix A.1-A.2 to the printed digits, so the equations of this
document are sufficient to rebuild the kernel. It then ran what the spec author had not - Tier F (published
parameter set), hours mode, K = 3 (and K = 7 on 8 genotypes), a nominal singles + pairs screen on 4 processes - and
changed the model where it did not behave as required. The changes (B.1), results and regression values are in
Appendix B; sections 4-9 describe the model after those changes.
Still not run by anyone: the Tier F additions of 4.2 (transport front end, `chi`, `g_bg`, `secretion="gsis"`), the
sign-concordance audit `AUD`, mouse-profile margins, the ensemble and its acceptance filter, effect-size sampling,
triples, the IAPP module.

---------------------------------------------------------------------------------------------------------------------

## 1. Scope

### 1.1 Goals
1. **Gene layer**: a curated, machine-readable catalog of candidate genes and allele classes, each mapped to named
   model parameters with direction, magnitude per zygosity, mechanism, evidence grade, mapping confidence and provenance.
2. **Fast cell layer (ms to minutes)**: glucose uptake -> glucokinase -> metabolism -> K(ATP) -> electrical activity ->
   Ca (cytosol, microdomain, ER) -> granule exocytosis. Two tiers: a reduced algebraic map used everywhere (Tier R) and
   the published IOM 1.7 + Chen 2008 ODE model as reference (Tier F).
3. **Slow cell layer (hours to months)**: proinsulin load and folding, UPR (PERK, IRE1, ATF6, CHOP), ER Ca integrity,
   redox damage, mitochondrial health, insulin store, identity, BCL-2-family priming, death hazard, replication,
   adaptation of glucose sensitivity.
4. **Population and organism layer (days to years)**: class-structured beta-cell number coupled to a quasi-steady
   glucose-insulin loop, with insulin resistance, lipid load and autoimmune pressure as environment knobs.
5. **Combinatorial screen**: singles, pairs, triples and minimal failing sets; continuous safety margins; epistasis
   under several nulls; parameter and effect-size ensembles; negative controls; ranked, confidence-labelled output.

### 1.2 Non-goals (v1)
- No prediction of individual risk, penetrance or age of onset for real people.
- No development (pancreas formation, neonatal phases), no alpha or delta cells, no islet architecture or gap
  junctions, no liver or kidney genetics beyond the renal threshold, no drugs beyond parameter clamps.
- No closed-loop immune system: autoimmunity is a prescribed pressure `E(t)`.
- No stochastic single-cell simulation: class-structured hazards are the exact mean for about 1e9 cells.
- The human electrophysiology model (Riz 2014), IOM 2.0 mitochondria, IAPP amyloid (specified in 4.3.9, off by
  default) and minute-resolution meals are optional later stages.

### 1.3 Standing disclaimer (printed at the top of every report)
> Model-generated hypotheses. Gene-to-parameter mappings are assumptions with stated confidence. Margins are in model
> units of tolerated insulin resistance and have no validated relation to any clinical index. Absence of a predicted
> interaction is not evidence of absence: the screen can only find interactions among mechanisms that were put in.

---------------------------------------------------------------------------------------------------------------------

## 2. Design decisions and how the three candidate designs were merged

Base: the **validation-lens design** (reduced fast layer calibrated to physiological targets, margins, loss
decomposition, quarantine, controls). Grafted: the **architecture-lens** software structure (parameter registry,
relaxation-form kernel on a fixed time grid, batch independence, content-hashed chunks, toy kernel for parallel
development, stage plan) and the **physiology-lens** mechanisms (separate BH3-only and guardian terms, flux identities
of the ODE model as tests, incretin acting only on amplification, PERK-dependent replication, linearly implicit
treatment of the stiff loop).

Scores of the three candidate designs (1-10):

| Design | Mechanistic fidelity | Tractability | Validity / uncertainty handling | Implementability | Taken from it |
|---|---|---|---|---|---|
| Physiology lens | 9 | 5 | 6 | 6 | BH3-only / guardian split, MCL1-translation link, WFS1 -> ATF6 topology, PERK-dependent replication, incretin on amplification only, flux identities as Tier F tests, implicit treatment of stiffness, renal cap |
| Architecture lens | 7 | 9 | 7 | 9 | registry with roles and hashes, relaxation-form kernel on a fixed grid, batch independence, chunked resumable store, toy kernel, age-limited inducible replication, build lanes, public API shape |
| Validation lens (base) | 6 | 8 | 10 | 8 | Tier R equations, two margins, loss decomposition, flux-driven toxicity, quarantine, controls, calibration / hold-out split, two confidence fields, ensemble design |

| # | Contradiction | Resolution | Reason |
|---|---|---|---|
| 1 | Fast-layer reduction: two reductions derived from IOM 1.7 (burst-averaged mean field; flux balance) vs an algebraic map calibrated to data | Calibrated algebraic map (Tier R) is the model of record. IOM 1.7 + Chen (Tier F) is the reference for dynamic tests and a sign-concordance audit | In IOM 1.7 the K(ATP) conductance is about 0.21 nS at zero glucose and falls only 7% to threshold `RUN-P`; islets show about 4 nS falling below 0.5 nS `SNIPPET`. Both IOM-derived reductions inherit this: a 2.7-5% change of channel number or OXPHOS capacity moved the threshold by 1.5 mM or more, and halving channel number made the cell permanently active `RUN-P`, while carriers of recessive K(ATP) alleles are healthy `RECALLED`. Gene-dosage results would be artefacts |
| 2 | Cached response surface vs analytic map | No cache | Slow states and sampled effect sizes move more than 12 continuous fast inputs; a cache never hits |
| 3 | Slow integrator: implicit Euler on 18 ODEs (hours) vs exponential relaxation with UPR at quasi-steady state (days) | Relaxation form, UPR signalling at quasi-steady state in `days` mode, ODE `hours` mode for in-vitro tests. The one stiff loop (adaptation `gamma` against glucose) gets a linearly implicit step | 14 ms per 40-year trajectory `RUN-S` against 5-8 s. The explicit update of `gamma` is unstable for steps of 2 days or more; the linearly implicit step reproduces the 0.5-day result at 5-day steps `RUN-S` |
| 4 | Slow time unit: hours vs days | Days in slow and organism layers; hours-mode API converts | Screen runs span decades |
| 5 | What drives glucotoxicity: plasma glucose vs intracellular flux | Flux. TXNIP and identity stress follow glycolytic flux `J`; mitochondrial ROS follows oxidative flux `J_raw` | With glucose as driver, glucokinase-null cells "dedifferentiated from glucotoxicity" although they cannot metabolise glucose `RUN-P`. With ROS on glycolytic flux the redox-mitochondria loop ran away at a 30% antioxidant change `RUN-S`; the hybrid does not |
| 6 | Adaptation: gain on flux driven by glucose vs K(ATP) density vs additive shift driven by flux | Additive shift `gamma` on the metabolic signal with limited authority, sensing oxidative flux | It is the only variant in which a glucokinase hypomorph is a stable, non-progressive set-point shift (6.8 mM, mass unchanged over 40 y `RUN-S`); the other two lost 24-50% of mass `RUN-P` |
| 7 | Death law: escape-rate law `exp(-b(1-Pi)^1.5)` vs Hill function of priming | Hill, n = 4, with separate BIM, PUMA, MCL1, BCL2, BCL-XL, BAX terms inside the priming ratio | Bounded and monotone; the escape law is extremely sensitive in the working range by its author's own account |
| 8 | Heterogeneity: 9 classes (excitability x guardian), K = 1 / 9 (glucose sensitivity x folding), K = 3 on stress tolerance | K = 3 on the hazard half-point; K = 1 for scans, K = 7 for confirmation | Tier R is calibrated on islet-level dose-responses, so threshold heterogeneity is already inside it |
| 9 | Stochastic cell agents on hits | Not in v1 | Demographic noise is irrelevant at 1e9 cells; onset-time spread comes from the ensemble |
| 10 | Dedifferentiation as a mass pool vs a fraction | Fraction `Id` per class (equivalent to pools F = B Id, D = B (1 - Id)) | Same mathematics, fewer states |
| 11 | Separate secretory-capacity adaptation variable (sigma / kappa, 250 d) | Dropped. Compensation = `gamma`, store, chaperone induction, replication | Compensation passes its tests without it `RUN-S`; one fewer unidentifiable capacity constant |
| 12 | Primary phenotype: ln critical resistance at 7.0 mM vs two margins | Two margins in log2 units: `M7` (diagnostic threshold) and `M11` (loss of the compensated state) | A single 7.0 mM margin ranks GCK-MODY as the most dangerous lesion (M7 0.70 vs wild type 2.20 while M11 rises to 3.45 `RUN-S`) |
| 13 | Diabetes: 30 d vs 90 d sustained; with or without HbA1c | Fasting >= 7.0 mM or HbA1c estimate >= 6.5%, sustained 90 d | Matches the diagnostic definition `SNIPPET` |
| 14 | Gene schema: allele activity + dosage model + elasticity vs explicit het / hom magnitudes | Explicit het / hom magnitudes with lognormal priors; a helper derives them from dosage rules | No hidden dominance algebra; the GCK heterozygote needs 0.7, not 0.5 (10.6 mM vs 6.9 mM `RUN-P`, 9.9 vs 6.8 mM `RUN-S`) |
| 15 | Two subunits of one obligate complex on one parameter: product vs minimum | Minimum for loss-of-function scale effects inside a declared `complex` | The scarcer subunit limits channel number |
| 16 | Monotone-superset pruning | Not used | Sign-variable alleles exist (CHOP null, GCK hypomorph raises M11) `RUN-P` `RUN-S` |
| 17 | Ensemble size 32 / 64 / 128 | 64 accepted backgrounds (configurable), common random numbers | Cost fits in hours on 4 CPUs (7.5) |
| 18 | Validation library: pydantic vs dataclasses | Dataclasses with explicit checks | No extra dependency in the data path |
| 19 | Catalog and registry format | YAML for registry, catalog and validation data; TOML (stdlib `tomllib`) for run configs | One parser for curated data |
| 20 | Insulin sensitivity reference 0.8 (file) vs 1.2 | 1.2 `ASSUMED` | Only the fold `S` matters because `kappa_I` is calibrated; keeps prototype numbers comparable |

---------------------------------------------------------------------------------------------------------------------

## 3. Global conventions

### 3.1 Units
| Layer | Time unit | Other units |
|---|---|---|
| Tier F (ODE reference) | **ms** | V mV; conductance pS; current fA; capacitance fF; Ca, ADP, ATP, AMP, F6P, FBP uM; glucose mM; granule-pool rate constants are given per second and multiplied by 0.001 |
| Tier R (reduced fast map) | none (algebraic; time-averaged) | glucose mM; Ca uM; conductances relative to the reference maximal K(ATP) conductance; fluxes `J` as fraction of glucokinase Vmax; secretion in granules/min/cell |
| Slow cell layer | **day** | dimensionless states normalised to 1 at the reference individual (`gamma`: 0). Hours-mode time constants carry the suffix `_h` and are in hours |
| Organism | **day** | glucose mM (1 mM = 18.016 mg/dl); insulin uU/ml; cell number as fraction of the reference adult number; age in years |
| Screen | - | margins in log2 of insulin-resistance fold |

Conversions live only in `betacell/units.py`: `MGDL_PER_MM = 18.016`, `MS_PER_MIN = 60000`, `H_PER_DAY = 24`,
`D_PER_Y = 365.0`.

### 3.2 Names
- Parameters are registered once, under `fast.`, `slow.`, `org.`, `env.`, `init.`, `num.`. Code reads parameters only
  through a `ParamSet` (`p["slow.K_P"]`); an AST test fails if an equation module reads an unregistered name.
- In equations below the namespace prefix is dropped when unambiguous.
- Gene handles are ordinary parameters with `role: gene_handle` and default 1 (or 0 for shifts).
- Tests are named by id (`F02`, `S10`, `O03`, `G01`, `E01`, `N03`, `C02`); ids are stable keys in `targets.yaml`.
- Genotype string: `"GCK:GCK_lof/+ | WFS1:WFS1_lof/WFS1_lof"`; `+` is the reference allele; genes sorted alphabetically
  in the canonical id.

### 3.3 Array shapes
Every model function is elementwise numpy with no Python branch on values (masks and `np.where` only).
- Trajectory axis `N` (genotype x ensemble member x environment) is axis 0 of every parameter and state array.
- Class axis `K` is axis 1 of slow-state arrays: shape `(N, K)`. Parameters broadcast as `(N, 1)`.
- Operating-point axis `J = 2` (0 = fasting, 1 = fed) is a leading axis of fast-map outputs: shape `(2, N, K)`.
- float64 everywhere.

### 3.4 Profiles
Two species profiles, `human` (the research question) and `mouse` (where most validation facts come from). A profile
is an overlay on the registry. One parameter set cannot pass both species' tests; every reported number names its
profile. A calibrated overlay (`calibrated_<profile>.yaml`, written by the calibration unit) is applied last if present.

---------------------------------------------------------------------------------------------------------------------

## 4. The model

Helper functions used throughout: `hill(x, K, n) = x_+^n / (K^n + x_+^n)` with `x_+ = max(x, 0)`;
`(x)_+ = max(x, 0)`; `sp(x, s) = s ln(1 + exp(x/s))` (softplus); an overbar is the daily mean over the two
operating points, `xbar = (1 - w_fed) x_fasting + w_fed x_fed`.

Parameter tables give: registry name, default (human / mouse when they differ), unit, hard bounds, provenance.
Bounds are the registry's hard limits; composition clips to them and flags the run (6.4).

Coupling between layers (the only channels; everything else is internal to a layer):

| From -> to | Variables |
|---|---|
| gene layer -> all | composed `ParamSet` (multipliers, shifts, sets on `gene_handle` parameters) |
| organism -> fast | glucose `G_j` and incretin state `inc_j` at the two daily operating points |
| slow -> fast | `gamma`, `m_ox = Mh mt`, `s_ER`, `C` (as `FastMods`) |
| fast -> slow | per operating point: `J`, `J_raw`, `c`, `c_er`, `GF`, `Tr` (as `FastOut`) |
| fast + slow -> organism | per-cell `ISR_k(G, inc)`, class numbers `B_k`, differentiated fractions `Id_k` -> plasma insulin |
| environment -> slow, organism | `S(t)` (insulin action), `FFA(t)` (misfolding input, SERCA, ROS), `E(t)` (hazard, cytokines) |
| slow -> population | hazard `h`, replication `rho`, dedifferentiation and redifferentiation rates |

The single two-way loop across scales is the workload loop: glucose -> per-cell flux and secretion -> stress ->
number, identity and store -> insulin -> glucose.

### 4.1 Fast layer, Tier R - the reduced map (model of record)

Inputs: extracellular glucose `G` (mM); incretin state `inc` (0 fasting, 1 fed); a `ParamSet`; slow-state modifiers
`gamma` (adaptation), `m_ox = Mh * mt` (mitochondrial competence), `s_ER` (SERCA integrity), `C` (insulin store).
Output record `FastOut` (all arrays): `J, J_raw, J_m, o, PF, c, c_er, GF, ISR, Tr, amp, eta`.

```
(R1)  transport     G_i is the root in [0, G] of the transporter balance
                    V_glut [ G/(K_glut + G) - G_i/(K_glut + G_i) ] = J(G_i)        (J of (R2); unique root)
                    CORRECTED (8.4.1): solved to convergence. Before, "two fixed-point passes starting at
                    G_i = G: a = clip( G/(K_glut + G) - J(G_i)/V_glut , 0, 0.999 ) ; G_i = K_glut a/(1 - a)".
(R2)  GK flux       J = v_GK (1 - phi_G6PC2)/(1 - phi_ref) hill(G_i, K_GK, n_GK) + v_HK G_i/(K_HK + G_i)
(R3)  signal        J_raw = J m_ox ;   J_m = max(J_raw + gamma, 0)
(R4)  K(ATP)        o    = 1 / ( 1 + exp( kappa (J_m - J_half) ) / f_ATP^nK )        (exponent clipped to [-50, 50])
                    o_th = 1 / ( 1 + exp( kappa (J_th - J_half) ) )                   J_th = hill(G_thr, K_GK, n_GK)
                    g    = gbar_KATP o + g_Kbg o_th
(R5)  activity      D = ln( o_th g_Ca / g ) ;  D_+ = sp(D, w_th) ;  x = D_+ / D_sat ;
                    PF = clip( x - sp(x - 1, w_sat) , 0, 1 )          (linear in D_+ with a smooth cap at 1)
                    CALIBRATED: F05. The earlier law PF = 1 - exp(-D_+/D_s), D_s = 3.5, with g_Kbg = 0.02
                    saturated at 0.67 (D <= ln(1/g_Kbg) = 3.9), so continuous activity was unreachable.
(R6)  calcium       c_a' = c_r + (c_a - c_r) g_Ca g_Kv^(-e_Kv) ;   c = c_r + (c_a' - c_r) PF
                    H    = (1 - PF) hill(c_r, K_S, 2) + PF hill(c_a', K_S, 2)
                    c_er = c + cer_max serca s_ER H / leak
                    cmd_a' = cmd_r + (cmd_a - cmd_r) g_Ca
(R7)  amplification camp = max( 1 + a_inc inc - gi_tone , camp_min )
                    amp  = 1 + v_amp amp_gain hill(J_m, K_amp, n_amp) camp
(R8)  supply        trig = min(PF g_Ca, 1) ;  avail = (1 + K_C) C/(K_C + C)
                    r3   = [ r3b + r30 ( amp trig + tau_r (1 - PF) ) ] avail exo
(R9)  release       cK  = (1 - PF) c_r/(c_r + K_p) + PF c_a'/(c_a' + K_p) ;   r2 = r20 exo prime cK
                    k_f = (1 - PF) kfus(cmd_r) + PF kfus(cmd_a')
                    x   = r2 k_f/(k_f + r_m2) ;   eta = x/(r_m3 + x)
(R10) secretion     GF  = isr_scale * 60 * r3 * eta           granule flux, granules/min/cell
                    ISR = GF q_ins proc                       bioactive insulin, granule-equivalents/min/cell
(R11) synthesis     Tr  = T_min + (1 - T_min) hill(J_m, K_TJ, n_TJ)      K_TJ = hill(G_T, K_GK, n_GK)
```
`kfus(c_md)` is the rapid-equilibrium closure of the three-Ca fusion sensor of the Chen pool model, with
`k = k1 ca_sens` `SRC-FILE+ (commented code in the IOM 1.7 + Chen file; Ha & Sherman 2020 pathway file)`:
```
C4 = k c_md/(3 k_m1 + u1)
C3 = [2 k c_md/(2 k_m1 + k c_md)] / (1 - [3 k_m1/(2 k_m1 + k c_md)] C4)
C2 = [3 k c_md/(2 k c_md + k_m1)] / (1 - [2 k_m1/(2 k c_md + k_m1)] C3)
C1 = [r1/(3 k c_md + r_m1)]       / (1 - [k_m1/(3 k c_md + r_m1)] C2)
kfus = u1 C4 C3 C2 C1                                                    (1/s)
```
(R9) is the exact steady state of the two slow Chen pools: with `N5 = r2 N6/(k_f + r_m2)` the released fraction of
the resupply flux is `eta` `DERIVED`. Check value: `kfus(0.24) = 0.0165 /s, kfus(1.15) = 0.441 /s` `DERIVED`
(reproduced: 0.0165, 0.4408 `RUN-V`).

**`J_th` and `K_TJ` are reference constants, not functions of the mutant's parameters** (clarified after the
validation run; the formulas printed inside (R4) and (R11) are their definitions): they are computed once in
`calibrate_reference` from the wild-type `K_GK`, `n_GK`, `G_thr`, `G_T` (4.6 step 1), stored in `Reference`, and
are NOT recomputed when a genotype changes `fast.K_GK` or `fast.v_GK`. `o_th` therefore is a fixed "conductance at
threshold" of the member; it contains neither `f_ATP` nor `gbar_KATP`. Recomputing them per genotype would make a
`K_GK` allele move the threshold conductance and the biosynthesis half-point together with the flux, which cancels
most of its effect.

**Solving (R1)** `ASSUMED` (numerics; `num.glut_newton` 2, `num.glut_newton_extra` 4, `num.glut_tol` 1e-8,
`num.glut_bisect` 60). Unknown: the inside occupancy `a = G_i/(K_glut + G_i)` in `[0, occ]`, `occ = G/(K_glut + G)`;
residual `g(a) = a + J(G_i(a))/V_glut - occ`, increasing with `dg/da >= 1`, `g(0) <= 0 <= g(occ)`. With
`G_i = K_glut a/(1 - a)` both terms of (R2) are sigmoids of `ln G_i`, so
`dg/da = 1 + [ n_GK s h (1 - h) + v_HK hk (1 - hk) ] / (V_glut a (1 - a))` (`s` the prefactor of (R2), `h`, `hk`
the saturations of glucokinase and hexokinase). Every element takes `glut_newton` Newton steps from `a = occ`
(clipped to `[0, occ]`), then (R2) is evaluated at the result; because `dg/da >= 1` the root is within `|g|` of
`a`, so `|g| <= glut_tol a (1 - a)` bounds the relative error of `G_i` by `glut_tol`. Elements that do not meet
it take `glut_newton_extra` more Newton steps, and those still outside the tolerance are bisected
(`glut_bisect` halvings of `[0, occ]`). Which path an element takes depends on its own values only, so batch
independence stays bitwise (N07). Measured (implementation, 4000 glucose levels from 0.3 to 80 mM per case): the
wild type and every row with `V_glut` x0.7 or more stop after the two steps (relative error of `G_i` at most
3.5e-10 human, 1.9e-11 mouse at x1; 3.8e-9 at x0.7); x0.5 and x0.2 need one extra step at some glucose levels,
x0.05 one or two; at the hard bound x0.01 (`V_glut` 0.5) 4% (human) to 26% (mouse) of the levels reach the
bisection, as do corners of the bounds box (for example `V_glut` 1.05, `K_glut` 1.26, `v_GK` 2.44, `K_GK` 2.66,
`n_GK` 2.70 at 10.4 mM, where Newton alone cycles). Against an independent Brent solve the map agrees to 2e-8 on
1500 random rows of the bounds box. Cost: Tier R 0.18-0.20 us per (row, operating point) in batches of 4000,
against 0.165-0.19 us with the two passes in the same session (+10-20%).
**Why the two passes had to go**: they end above the root, i.e. with too much intracellular glucose. For the wild
type the excess is small but not zero (`G_i` up to 7e-5 too high, `J` up to 4e-5 human / 7e-5 mouse); for
`V_glut` x0.05 (`SLC2A2_lof` hom) `G_i` was 8-50% too high between 5 and 25 mM, so that lesion was understated
(fasting glucose at S = 1: 6.44 mM with two passes, 7.67 mM converged; 8.4.1). Tier F's optional front end (4.2)
solves the same balance by `glut_bisect` bisection steps.

What each stage is and where genes enter:
- (R2) glucokinase rate law of the author file `SRC-FILE+`. `phi_G6PC2` is the futile-cycle fraction; `phi_ref` is
  a fixed normaliser equal to the wild-type value, so wild-type `J = v_GK hill(G_i)`.
- (R4) replaces the nucleotide stage of the ODE model by a logistic in metabolic signal (decision 1). `f_ATP` is the
  fold change of the ATP half-inhibition of the channel; it shifts the curve by `nK ln(f_ATP)/kappa` in `J`.
  This is the one stage that is deliberately not a reduction of Tier F.
- (R5) sharp threshold in the conductance margin `D`, then a rise of the active fraction `PF` that is linear in `D`
  (above threshold `D` is close to `kappa (J_m - J_th)`, so `PF` is close to linear in metabolic signal) and reaches
  continuous activity at `D = D_sat`. `g_Kbg` bounds `D` by `ln(g_Ca/g_Kbg)` = 6.2 at the default, above `D_sat`;
  a background-K gain of function lowers that bound and so caps `PF` below 1 (x3.6: cap 0.88; x6: 0.79).
- (R6) two-state (silent / active) averages. `g_Kv` is the relative repolarising K conductance: less of it gives more
  Ca per unit active time `ASSUMED`.
- (R7)-(R8) secretion is Ca-gated, metabolically amplified granule supply. The gate `trig` makes amplification and
  incretin ineffective at resting Ca. Incretin and Gi tone act only through `camp` on amplification, so they have no
  effect at basal glucose (1.00x at 3 mM, 1.7x at 11 mM `RUN-S`).
- (R10) `q_ins` is insulin per granule, `proc` the processed (bioactive) fraction. Workload uses `GF`, plasma insulin
  uses `ISR`.

**Tier R parameters**

| Name | Default (human / mouse) | Unit | Bounds | Provenance |
|---|---|---|---|---|
| `fast.v_GK` | 1 | rel. | 0.01-3 | normalisation; gene handle |
| `fast.K_GK`, `fast.n_GK` | 8.0, 1.7 | mM, - | 2-20; 1-3 | `SRC-FILE+` IOM 1.7 file (`kgk`, `ngk`); enzyme S0.5 7-8 mM `SNIPPET` |
| `fast.phi_G6PC2`, `fast.phi_ref` | 0.12, 0.12 | - | 0-0.5; fixed | `CAL:G18`; knockout gives -9% fasting glucose `RUN-S` |
| `fast.v_HK`, `fast.K_HK` | 0, 0.05 | rel., mM | 0-0.5; fixed | `ASSUMED` (disallowed low-Km hexokinase) |
| `fast.K_glut`, `fast.V_glut` | 6 / 17, 50 | mM, rel. | 1-30; 0.5-500 | K `SNIPPET`; V `ASSUMED` (transport far above phosphorylation `RECALLED`) |
| `fast.kappa` | 16 | - | 6-40 | `CAL:F08,F09` |
| `fast.J_half` | 0.10 / 0.25 | - | 0.02-0.6 | `CAL:F02,F03` |
| `fast.nK` | 5.5 | - | 2-12 | `CAL:G05` |
| `fast.f_ATP` | 1 | fold | 0.3-100 | gene handle (ATP half-inhibition fold) |
| `fast.gbar_KATP` | 1 | rel. | 0.01-3 | gene handle (channel number); absolute scale 4 nS only for reporting F08 `SNIPPET` |
| `fast.g_Kbg` | 0.002 | units of threshold conductance | 0-1 | `CALIBRATED: F05 (was 0.02, which capped PF at 0.67)`; gene handle (TALK-1 and other background K) |
| `fast.g_Ca`, `fast.g_Kv`, `fast.e_Kv` | 1, 1, 0.3 | rel. | 0.05-3; 0.1-3; fixed | gene handles; exponent `ASSUMED` |
| `fast.D_sat`, `fast.w_sat`, `fast.w_th` | 5.6, 0.05, 0.35 | - | 3-10; 0.01-0.2; 0.05-1 | `D_sat`, `w_sat` `CALIBRATED: F04, F05` (replace `fast.D_s` = 3.5, which no longer exists); `w_th` `CAL:F04` |
| `fast.G_thr` | 3.75 / 6.0 | mM | 2-9 | human 3-5 mM, mouse 5-7 mM `SNIPPET`; `CAL:F02,F03` |
| `fast.c_r`, `fast.c_a` | 0.06, 0.25 | uM | 0.03-0.12; 0.12-0.6 | `DERIVED` from the Tier F run table (0.058 silent; 0.114 at PF 0.30) `RUN-P` |
| `fast.cmd_r`, `fast.cmd_a` | 0.24, 1.15 | uM | 0.1-0.5; 0.5-3 | `DERIVED` from the same table (0.24; 0.51 at PF 0.30) |
| `fast.K_S`, `fast.cer_max` | 0.10, 500 | uM | 0.03-0.4; 150-1000 | `CAL:F12` (target ER Ca 200-500 uM `RECALLED`) |
| `fast.serca`, `fast.leak` | 1, 1 | rel. | 0.01-3; 0.2-10 | gene handles |
| `fast.r20`, `fast.K_p` | 0.006, 2.3 | 1/s, uM | 5e-4-0.05; fixed | r20 `SRC-FILE` (Chen 2008 original); K_p `SRC-FILE+` |
| `fast.r_m2`, `fast.r_m3` | 1e-3, 1e-4 | 1/s | fixed | `SRC-FILE+` |
| `fast.k1`, `fast.k_m1`, `fast.r1`, `fast.r_m1`, `fast.u1` | 20, 100, 0.6, 1, 2000 | /uM/s, 1/s | fixed | `SRC-FILE+` (`kp1, km1, r1, rm1, u1`) |
| `fast.r30`, `fast.r3b`, `fast.tau_r` | 1, 0.10, 0.08 | rel. | 0.3-3; 0-0.5; 0-0.5 | `CAL:F15,F16,F20` (the file's absolute r30 = 1.205 granules/s is not used) |
| `fast.v_amp`, `fast.K_amp`, `fast.n_amp` | 12, 0.47 / 0.62, 4 | - | 2-40; 0.2-0.9; 2-8 | `CAL:F15,F16,F23` |
| `fast.amp_gain` | 1 | rel. | 0.2-3 | gene handle (anaplerosis / amplifying signals) |
| `fast.a_inc`, `fast.gi_tone`, `fast.camp_min` | 0.8, 0, 0.3 | - | 0-3; 0-0.7; fixed | `CAL:F27` (1.3-3x at 11 mM `RECALLED`); gene handles |
| `fast.exo`, `fast.prime`, `fast.ca_sens` | 1, 1, 1 | rel. | 0.05-3 | gene handles (fusion machinery; priming; Ca sensor) |
| `fast.q_ins`, `fast.proc` | 1, 1 | rel. | 0.1-2; 0.05-1.2 | gene handles |
| `fast.K_C` | 0.3 | - | 0.05-2 | `ASSUMED` |
| `fast.isr_scale` | 1/586.222 / 3/451.632 | - | derived | sets GF(16.7 mM) to 1 / 3 granules/min/cell `DERIVED` from perifusion digest + 1000 cells per islet `ASSUMED`; `CALIBRATED: recomputed for the new (R5)` (was 1/382 / 3/307); reproduced: 1.0000 / 3.0000 `RUN-V` with the two-pass (R1); with the converged (R1) the same constant gives 0.999985 / 2.99991 and was not re-derived (it is a unit choice: it cancels against `kappa_I` and `GF_ref` in every other output) |
| `fast.G_T`, `fast.T_min`, `fast.n_TJ` | 5.5, 0.04, 3 | mM, -, - | 3-9; 0.01-0.2; 1-6 | 25-fold span `SNIPPET`; half-maximal biosynthesis 5-7 mM `RECALLED` |
| `fast.mt` | 1 | rel. | 0.2-1.3 | gene handle (mitochondrial genome / translation / coupling competence) |

Behaviour with these defaults (wild-type modifiers: `gamma = 0`, `m_ox = s_ER = C = 1`, `inc = 0`) `RUN-V`:

| Profile | PF at 3 / 4 / 5 / 7 / 9 / 11 / 15 / 20 / 25 mM | mean Ca 3 -> 16.7 mM | ER Ca 3 -> 11 mM | Hill fit of GF (1-30 mM): EC50, n | GF(16.7)/GF(3) | incretin fold at 3 / 11 mM |
|---|---|---|---|---|---|---|
| human | 0.007 / 0.062 / 0.225 / 0.574 / 0.830 / 0.956 / 0.991 / 0.994 / 0.994 | 0.061 -> 0.249 uM | 134 -> 418 uM | 8.48 mM, 4.96 | 87.6 | 1.004 / 1.711 |
| mouse | 0.000 / 0.001 / 0.003 / 0.129 / 0.406 / 0.628 / 0.893 / 0.977 / 0.989 | 0.060 -> 0.239 uM | 132.5 -> 320 uM | 12.16 mM, 4.85 | 70.8 | 1.000 / 1.663 |

Full table (regression values for `tier_r`; the implementation must agree to the printed digits, last digit +-1;
human / mouse). Values of the validation prototype with the converged (R1) `RUN-V` (rerun for 8.4.1). Eleven
entries differ in the last digit(s) from the two-pass values printed before (human PF(9) 0.831, GF(7) 0.2895,
GF(9) 0.6103; mouse o(7) 5.63e-2, o(11) 3.06e-3, amp(11) 6.84, eta(9) 0.7662, GF(7) 0.1556, GF(9) 0.6867, GF(11)
1.4273, GF(16.7) 3.0000); all other entries, the Hill fit and the ratios are unchanged to the printed digits:

| G (mM) | J | o | PF | c (uM) | c_er (uM) | amp | eta | GF | Tr |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.156 / 0.153 | 0.291 / 0.824 | 0.007 / 0.000 | 0.061 / 0.060 | 134.4 / 132.5 | 1.14 / 1.04 | 0.5963 / 0.5900 | 0.0114 / 0.0424 | 0.120 / 0.117 |
| 5 | 0.301 / 0.298 | 3.83e-2 / 0.317 | 0.225 / 0.003 | 0.103 / 0.061 | 199.7 / 133.3 | 2.74 / 1.61 | 0.7130 / 0.5929 | 0.0568 / 0.0436 | 0.422 / 0.414 |
| 7 | 0.429 / 0.426 | 5.14e-3 / 5.64e-2 | 0.574 / 0.129 | 0.169 / 0.084 | 304.0 / 170.9 | 5.92 / 3.19 | 0.8005 / 0.6729 | 0.2894 / 0.1555 | 0.670 / 0.665 |
| 9 | 0.531 / 0.530 | 1.01e-3 / 1.12e-2 | 0.830 / 0.406 | 0.218 / 0.137 | 380.6 / 253.7 | 8.44 / 5.18 | 0.8369 / 0.7661 | 0.6102 / 0.6865 | 0.792 / 0.791 |
| 11 | 0.611 / 0.612 | 2.82e-4 / 3.07e-3 | 0.956 / 0.628 | 0.242 / 0.179 | 418.0 / 320.2 | 9.89 / 6.83 | 0.8502 / 0.8094 | 0.8311 / 1.4270 | 0.852 / 0.853 |
| 16.7 | 0.754 / 0.759 | 2.84e-5 / 2.90e-4 | 0.993 / 0.942 | 0.249 / 0.239 | 429.1 / 413.9 | 11.43 / 9.30 | 0.8537 / 0.8488 | 1.0000 / 2.9999 | 0.916 / 0.917 |
| 25 | 0.853 / 0.860 | 5.87e-6 / 5.76e-5 | 0.994 / 0.989 | 0.249 / 0.248 | 429.6 / 427.9 | 11.99 / 10.45 | 0.8539 / 0.8534 | 1.0504 / 3.5480 | 0.940 / 0.941 |

`PF` and `GF` are non-decreasing in glucose on a 0.5 mM grid from 1 to 30 mM in both profiles. Continuous activity
at 25 mM (F05) is reproduced (0.99). Remaining soft miss: the human Hill coefficient of `GF` (4.96) sits at the upper
edge of the F16 window (2-5). Cost: 0.15-0.17 us per (row, operating point) evaluation in batches of 8000 `RUN-V`
(two-pass (R1); 0.18-0.20 us with the converged (R1) in the implementation).

### 4.2 Fast layer, Tier F - reference ODE model (IOM 1.7 + Chen 2008 pools)

Implemented exactly as the author file "IOM 1.7 + Chen secretion" (Fletcher, Marinelli, Bertram, Satin, Sherman 2022)
`SRC-FILE+`, with switchable additions. 17 states: `V, n, c, c_er, c_md, ADP, F6P, FBP, af, N6, N5, N1, N2, N3, N4, NF, NR`.
Tier F parameters live under `fastF.` in the registry with the file's values as defaults.

```
J_GK    = x_GK v_GK G_i^n_GK/(G_i^n_GK + K_GK^n_GK)                          G_i = G unless transport is switched on
ATP     = 0.5 ( A_tot - ADP + sqrt( max( (A_tot - ADP)^2 - 4 ADP^2 , 0 ) ) ) ;   AMP = ADP^2/ATP
PFK:    w(a,b,g,d) = (AMP/K1)^a (FBP/K2)^b (F6P^2/K3)^g (ATP^2/K4)^d
                     / ( f_amp^(a g) f_mt^(a d) f_fbp^(b g) f_bt^(b d) f_atp^(g d) )         a,b,g,d in {0,1}
        J_PFK = v_PFK [ w(1,1,1,0) + k_PFK SUM_{g=1, (a,b,d) != (1,1,0)} w ] / SUM_{all 16} w
J_PDH   = v_PDH [ c_m/(c_m + K_CaPDH) ] sqrt( max(FBP, 0) ) ,   c_m = k_cam c
J_prod  = chi exp( r + k_y J_PDH ) ADP                                        chi = 1 (addition: mitochondrial competence)
J_hyd   = ( v_hb + v_h ( J_PMCA + J_SERCA/2 ) ) ATP
MgADP = 0.165 ADP ;  ADP3 = 0.135 ADP ;  ATP4 = 0.05 ATP
o_inf   = [ 0.08 (1 + 2 MgADP/k_dd) + 0.89 (MgADP/k_dd)^2 ] / [ (1 + MgADP/k_dd)^2 (1 + ADP3/k_td + ATP4/k_tt) ]
V_K     = 23.537 ln(K_o/120)
m_inf = 1/(1 + exp((v_m - V)/s_m)) ;  n_inf = 1/(1 + exp((v_n - V)/s_n)) ;  q_inf = c^4/(k_d^4 + c^4)
I_Ca = g_Ca m_inf (V - V_Ca) ;  I_K = g_K n (V - V_K) ;  I_KCa = g_KCa q_inf (V - V_K)
I_KATP = gbar_KATP o_inf (V - V_K) ;  I_bg = g_bg (V - V_K)                   g_bg = 0 (addition)
J_PMCA = nu_PMCA c^2/(c^2 + K_PMCA^2) ;  J_SERCA = nu_SERCA c^2/(c^2 + K_SERCA^2) ;  J_leak = p_leak (c_er - c)

dV/dt    = -( I_Ca + I_K + I_KCa + I_KATP + I_bg ) / C_m
dn/dt    = ( n_inf - n ) / tau_n
dc/dt    = f_ca ( -alpha I_Ca - J_PMCA - J_SERCA + J_leak )
dc_er/dt = f_ca sigma_er ( J_SERCA - J_leak )
dc_md/dt = f_ca ( -alpha I_Ca / v_md - B_md ( c_md - c ) )
dADP/dt  = ( J_hyd - J_prod ) / tau_a
dF6P/dt  = 0.3 ( J_GK - J_PFK ) ;   dFBP/dt = J_PFK - 0.5 J_PDH
d(af)/dt = ( sqrt(FBP)/( sqrt(FBP) + k_af ) - af ) / tau_af
r3 = r3_bas + r30 [ c/(c + K_p) ] (1 + v_af af) ;   r2 = r20 c/(c + K_p)            (per second)
dN6/dt = ts ( r3 + r_m2 N5 - (r_m3 + r2) N6 )                       ts = 0.001 (rates per s, time in ms)
dN5/dt = ts ( r_m1 N1 - (r1 + r_m2) N5 + r2 N6 )
dN1/dt = ts ( -(3 k_p1 c_md + r_m1) N1 + k_m1 N2 + r1 N5 )
dN2/dt = ts ( 3 k_p1 c_md N1 - (2 k_p1 c_md + k_m1) N2 + 2 k_m1 N3 )
dN3/dt = ts ( 2 k_p1 c_md N2 - (k_p1 c_md + 2 k_m1) N3 + 3 k_m1 N4 )
dN4/dt = ts ( k_p1 c_md N3 - (3 k_m1 + u1) N4 )
dNF/dt = ts ( u1 N4 - u2 NF ) ;   dNR/dt = ts ( u2 NF - u3 NR )
ISR_F  = 60 * 9 * u3 * NR                                           (file's output; 9 = insulin scaling per granule)
```
| Parameter | Value | Parameter | Value |
|---|---|---|---|
| v_GK, K_GK, n_GK | 0.0070 uM/ms, 8.0 mM, 1.7 | K1, K2, K3, K4 | 30, 1, 50000, 1000 |
| f_amp, f_atp, f_fbp, f_bt, f_mt | 0.02, 20, 0.2, 20, 20 | k_PFK, v_PFK | 0.040, 0.0075 uM/ms |
| v_PDH, K_CaPDH, k_cam | 0.0125, 200 uM, 400 | k_y, r | 25, 0.75 |
| v_h, v_hb | 5.0, 1 | A_tot, tau_a | 3000 uM, 300000 ms |
| g_Ca, V_Ca, v_m, s_m | 1000 pS, 25, -20, 12 mV | g_K, v_n, s_n, tau_n | 2700 pS, -16, 5 mV, 20 ms |
| g_KCa, k_d (Hill 4) | 500 pS, 0.5 uM | gbar_KATP, k_tt, k_dd, k_td | 26000 pS, 1, 17, 26 uM |
| K_o | 5.0 mM (V_K = -74.8 mV) | alpha | 4.5e-6 uM/(fA ms) |
| nu_PMCA, K_PMCA | 0.04 uM/ms, 0.1 uM | nu_SERCA, K_SERCA | 0.35 uM/ms, 0.2 uM |
| p_leak | 0.0002 /ms | v_md, B_md | 0.0055, 10 /ms |
| f_ca, sigma_er, C_m | 0.01, 31, 5300 fF | k_af, tau_af, v_af | 10, 50000 ms, 8 |
| K_p, r3_bas, r30, r20 | 2.3 uM, 0.075, 1.205 /s, 0.015 /s | k_p1, k_m1, r1, r_m1 | 20 /uM/s, 100, 0.6, 1 /s |
| r_m2, r_m3, u1, u2, u3 | 0.001, 0.0001, 2000, 3, 0.02 /s | | |

All values `SRC-FILE+`. Initial conditions from the file: V -60, n 0, c 0.1, c_er 185, ADP 780, F6P 60, FBP 40, af 0,
N6 218.017777, N5 24.539936, N1 14.71376, N2 0.612519, N3 0.0084499, N4 5.098857e-6, NF 0.003399, NR 0.50988575;
`c_md(0) = 0.1` `ASSUMED` (the file gives none).

Additions (all `ASSUMED`, off or neutral by default): the transport / G6PC2 / HK1 front end of (R1)-(R2) evaluated at
quasi-steady state (`G_i` replaces `G`, the bracket of (R2) replaces the Hill term); `chi`; `g_bg`; multipliers on
`gbar_KATP, k_tt, g_Ca, g_K, nu_SERCA, p_leak, r20, r30, k_p1` for the audit; and a named parameter set
`secretion="gsis"` with `r3_bas = 0`, `r20 = 0.006` (Chen 2008 original values `SRC-FILE`). The published set gives a
stimulated/basal ratio of only about 2.5 `RUN-P` (2.41 `RUN-V`, point 5 below).

Numerics: `scipy.integrate.solve_ivp(method="LSODA", rtol=1e-6, atol=1e-9, max_step=200)` (ms); clamp the
adenylate-kinase radicand and `FBP` at 0 as written; equilibrate 60 simulated minutes at 3 mM, then at each glucose
level simulate **80 min and average over the last 30 min** `CALIBRATED: 20 min is too short, the glycolytic
oscillation has a period of about 4 min and the granule pools relax over 20-25 min (RUN-V)` on the solver's own time
points by the trapezoid rule; plateau fraction = fraction of time with `V > -50 mV`. Write the right-hand side with
scalar `math` functions, not numpy (17 states; numpy scalars are about 10x slower). Measured cost with a
pure-Python right-hand side, one core `RUN-V`: 3 s per 60-80 simulated minutes when silent, 40-64 s per 80 simulated
minutes when bursting (2.5-4.2 million right-hand-side calls); `max_step` has no effect on the result (PF 0.3034
with and without it); tolerances `1e-4/1e-7`, `1e-6/1e-9`, `1e-8/1e-11` give PF 0.3030 / 0.3034 / 0.3033 and mean
c 0.1130 uM in all three at 11 mM (29 / 47 / 78 s per 60 simulated min); `BDF` gives the same numbers 3x slower
(148 s), `RK45` the same 8x slower (366 s). No solver failure and no negative state at any level from 3 to 25 mM
(minimum over all non-voltage states 4e-6, the `N4` pool).

Regression values of the transcription (not validation) `RUN-V` (published parameter set, 80 min per level, last
30 min; tolerance for regression tests: PF +-0.02, mean Ca +-0.003 uM, ER Ca +-10 uM, ATP/ADP +-0.01, period +-15 s):

| G (mM) | PF | V range (mV) | cytosolic Ca mean [min, max] (uM) | ER Ca (uM) | microdomain Ca mean (uM) | ATP/ADP | `<J_PDH>/(2 J_GK)` | `ISR_F` | burst period (s) |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.000 | -65.2..-61.6 (sub-threshold oscillation) | 0.058 [0.055, 0.061] | 134 | 0.239 | 2.01 | (not stationary over 30 min: 1.04) | 54.9 | - |
| 3.5 | 0.000 | -65.2..-61.2 | 0.059 | 138 | 0.244 | 2.03 | 0.98 | 58.0 | - |
| 4 | **0.079** | -66.9..-20.9 | 0.069 [0.056, 0.149] | 189 | 0.306 | 2.00 | 0.97 | 68.6 | 2 bursts in 30 min |
| 4.5 | 0.000 | -63.4 (steady) | 0.059 | 142 | 0.249 | 2.07 | 1.000 | 64.6 | - |
| 5 | 0.000 | -63.0 (steady) | 0.060 | 146 | 0.255 | 2.10 | 1.000 | 67.3 | - |
| 5.5 | 0.000 | -62.7 (steady) | 0.061 | 151 | 0.261 | 2.11 | 1.000 | 69.9 | - |
| 6 | 0.188 | -66.9..-20.9 | 0.091 [0.068, 0.155] | 303 | 0.405 | 1.96 | 1.02 | 89.2 | 247 |
| 7 | 0.223 | -67.0..-20.9 | 0.097 [0.070, 0.162] | 337 | 0.438 | 1.97 | 1.02 | 97.6 | 231 |
| 8 | 0.248 | same | 0.099 [0.070, 0.170] | 347 | 0.460 | 2.00 | 0.99 | 104.5 | 243 |
| 9 | 0.235 | same | 0.101 [0.071, 0.168] | 361 | 0.453 | 2.01 | 1.00 | 108.0 | 248 |
| 10 | 0.278 | same | 0.107 [0.073, 0.174] | 387 | 0.489 | 2.02 | 1.00 | 115.4 | 244 |
| 11 | 0.298 | -66.1..-20.9 | 0.113 [0.075, 0.178] | 423 | 0.507 | 2.01 | 1.00 | 121.4 | 238 |
| 13 | 0.312 | same | 0.117 [0.078, 0.184] | 444 | 0.523 | 2.03 | 1.00 | 126.7 | 230 |
| 15 | 0.330 | same | 0.121 [0.079, 0.187] | 465 | 0.539 | 2.03 | **0.97** | 131.2 | - |
| 16.7 | 0.332 | same | 0.122 [0.080, 0.187] | 470 | 0.541 | 2.03 | **0.94** | 132.1 | 226 |
| 20 | 0.333 | same | 0.122 [0.080, 0.188] | 472 | 0.542 | 2.03 | **0.89** | 132.6 | - |
| 25 | 0.333 | same | 0.122 [0.080, 0.188] | 473 | 0.543 | 2.03 | **0.84** | 132.8 | - |

Footnote to the 3 mM row (corrected, 8.4.1). The row is now the stated protocol like every other row: 60 min
equilibration at 3 mM from the file's initial conditions, then 80 min at 3 mM, last 30 min (prototype `tierF.py
level 3.0 80` and the implementation agree: microdomain Ca 0.2386, ATP/ADP 2.006, `ISR_F` 54.91). The values
printed before (microdomain Ca 0.240, `ISR_F` **50.3**) were the 30-60 min window of the equilibration run itself,
in which the granule pools are still filling from the file's initial conditions; PF, the voltage range, cytosolic
and ER Ca are the same in both windows. In a 1060-min run at 3 mM every 30-min window that starts after 140 min
gives `ISR_F` 55.3-56.4, mean 55.9 (the sub-threshold oscillation never becomes stationary, so the 30-min mean
keeps moving by about 1%), i.e. 54.9 is within 3% of the long-run basal rate and 50.3 was 10% below it.

What these runs establish about the published model (all `RUN-V`; none of it is a transcription error - the
transcription was checked term by term against the author file):
1. **Bursting**: slow (glycolytic) bursts with period 226-248 s (about 4 min, inside the "2-7 min" window of F06),
   cytosolic Ca oscillating between 0.07 and 0.18 uM, spikes peaking at -21 mV, from 6 to 25 mM.
2. **No continuous activity at high glucose**: PF saturates at 0.33 from 15 mM upwards. F05 fails in Tier F by a
   wide margin and cannot be repaired without re-tuning the published electrical and glycolytic parameters; Tier R
   (0.99 at 25 mM after the change to (R5)) and Tier F therefore disagree in magnitude above about 11 mM. The audit
   `AUD` compares signs only, and only at 7 and 11 mM, so it is unaffected.
3. **`F6P` has no steady state above about 13 mM**: glucokinase flux exceeds the maximal attainable PFK flux, so `F6P`
   grows without bound (190 uM at 11 mM, 310 at 13, 560 and rising at 15, 1100 -> 1220 uM within 10 min at 20 mM,
   1480 -> 1660 at 25 mM) and the flux identity `<J_PDH> = 2 J_GK` fails (0.97 / 0.94 / 0.89 / 0.84 at 15 / 16.7 /
   20 / 25 mM). Electrical activity, Ca and secretion stay bounded because PFK is saturated, so short high-glucose
   protocols still run, but **Tier F is not a valid steady-state reference above 13 mM**. Consequences adopted in this
   document: the flux-identity test N10 is restricted to 4.5-13 mM; the audit staircase of 7.8 stops at 13 mM
   `CALIBRATED: F6P runaway`; `F6P` is excluded from Tier F state-range checks above 13 mM; protocols at 16.7 mM
   (F17, F20, F25) are limited to 40 min after the step.
4. **A window of activity at 4 mM**: sub-threshold glycolytic oscillations at 3-3.5 mM, two full bursts per 30 min at
   4 mM (PF 0.08), a stable silent steady state at 4.5-5.5 mM, bursting from 6 mM. This is the "pulsatile basal
   secretion" behaviour the source file was published for, and it makes PF non-monotone in glucose. The Tier F
   threshold metric of F02 is therefore defined as **the lowest glucose above which PF > 0.05 at every higher tested
   level** (6 mM here), not "the lowest glucose with PF > 0.05" (which returns 4 mM) `CALIBRATED: non-monotone PF`.
5. Stimulated / basal secretion `ISR_F(16.7)/ISR_F(3)` = 132.1 / 54.9 = **2.41** (2.6 was computed with the
   50.3 of the equilibration window; 2.34-2.39 against the long-run basal rate); ATP/ADP is nearly flat
   (1.96-2.11) across the whole glucose range, i.e. the K(ATP) signal of this model is carried by the oscillation, not by the mean.

Exact time-average identity to test: `<J_PDH> = 2 J_GK` within 2% for steady or periodic states between 4.5 and
13 mM, averaged over an integer number of periods. Measured over a fixed 30-min window: within 0.3% at 4.5-5.5 and
9-13 mM, up to 2.3% at 6-8 mM, where the window holds only 6-7 bursts (window effect); the test therefore uses
4.5, 5, 9, 10, 11 and 13 mM or averages over whole periods.

**What Tier F is used for:** dynamic acceptance tests (F01, F06, F07, F13, F17, F20-F25), the Ca sub-maps
(`c_r, c_a, cmd_r, cmd_a` of Tier R are read from it), and the sign-concordance audit `AUD`: for each parameter pair
below, the signs of d(PF), d(mean c), d(mean secretion) with respect to ln(parameter) at 7 and 11 mM (mouse profile,
+-20% central difference) must agree between tiers. Magnitudes are reported, not gated. Tier F is never run inside a
screen. Its K(ATP) conductance tests (F08F, F09F) are registered as expected failures.

| Tier R | Tier F | Tier R | Tier F |
|---|---|---|---|
| `v_GK`, `K_GK` | `v_GK`, `K_GK` | `serca` | `nu_SERCA` |
| `gbar_KATP` | `gbar_KATP` | `leak` | `p_leak` |
| `f_ATP` | `k_tt` | `exo` | `r20` and `r30` together |
| `g_Ca` | `g_Ca` | `ca_sens` | `k_p1` |
| `g_Kv` | `g_K` | `mt` | `chi` |
| `g_Kbg` | `g_bg` (0 -> 10 pS as the "up" case) | | |

### 4.3 Slow cell layer (time unit: day)

One copy of the state per trajectory and class: arrays of shape `(N, K)`.

| State | Meaning | Reference | Time constant | Provenance of the time constant |
|---|---|---|---|---|
| `gamma` | adaptation of glucose sensitivity (additive shift of the metabolic signal) | 0 | `tau_g` 2.14 d | `SRC-FILE+` Ha 2016 `tau_g` |
| `C` | insulin store (1 = about 1e4 granules) | 1 | `tau_C` 33 d / 10 d | `DERIVED` from 1e4 granules and about 300 granules/day; inputs `SNIPPET` / `RECALLED` and mutually inconsistent |
| `Bp` | folding capacity (BiP-like chaperone pool; adaptive UPR output) | 1 | `tau_B` 2.76 d | `DERIVED` from Diedrichs 2018 `kdB = 2.514e-4 /min` `SRC-FILE` (fibroblast model) |
| `s_ER` | SERCA integrity | 1 | `tau_s` 1 d | `ASSUMED` (12-24 h) |
| `X` | oxidative damage (integrated ROS) | 1 | `tau_X` 14 d | `ASSUMED` |
| `Mh` | healthy fraction of mitochondrial capacity | 1 | `tau_M` 20 d | `ASSUMED` |
| `Id` | fraction of the class that is differentiated (secreting) | 1 | `1/k_re` 60 d, `1/k_de` 40 d | `ASSUMED`; reversal within weeks `RECALLED` |
| `B` | cell number of the class (fraction of reference adult number) | `w_k B0` | from `rho`, `h` | |
| `D_cum` | cumulative deaths of the class | 0 | - | bookkeeping |
| `O` | IAPP oligomer burden (only if `slow.iapp_on = 1`) | `O_ref` | `1/k_clr` 60 d | `ASSUMED` |

Per-trajectory (not per class): `A1c` (HbA1c estimate, %), `age` (years), counters for the diagnosis rules.

#### 4.3.1 Proinsulin load and the ER balance (evaluated at each operating point j)
```
(S1)  J0_j   = f_ins Tr_j / T_ref                                              unattenuated synthesis
(S2)  Phi_j  = Bp [ w_f fold phiCa_j phiX + (1 - w_f) ( (1 - w_aut) erad + w_aut aut ) ]      clearance capacity
      phiCa_j = hill(c_er_j, K_f, h_f) / phiCa_ref ;   phiX = 1/(1 + k_fX (X - 1)_+)
(S3)  burden production  S_tr,j = J0_j f_mis (1 + k_mut m_frac) ;   external  S_x = S_ext + k_lipo FFA
      U_j is the positive root of   kap Phi_j U = S_tr,j / (1 + U perk/K_att) + S_x :
          a = kap Phi_j perk/K_att ;  b = kap Phi_j - S_x perk/K_att ;  c = -(S_tr,j + S_x)
          U_j = ( -b + sqrt(b^2 - 4 a c) ) / (2 a)                              (perk floored at 1e-6)
      att_j = 1/(1 + U_j perk/K_att)                                            translational attenuation
(S4)  a6sig  = atf6 ( 1 + k_W (1 - min(wfs1, 1)) )                              WFS1 loss disinhibits ATF6
      R_j    = ire1 hill(U_j, K_R, 4)                                           IRE1 hyperactivation (RIDD, JNK)
      CHOP_j = chop hill( U_j [ (1 - a_6) perk + a_6 a6sig ] , K_c, n_c )       terminal UPR
(S5)  phix_j = export (1 + K_x^-2) / (1 + (U_j/K_x)^2)                          ER exit (congestion)
      Jsyn   = mean_j[ J0_j (1 - m_frac) att_j (1 - rho_ridd R_j) phix_j ] / Jsyn_ref       folded proinsulin to granules
(S6)  dC/dt  = [ Jsyn - s_frac W - (1 - s_frac) C ] / tau_C ,   W = GFbar / GF_ref           (workload)
(S7)  ind    = i_X xbp1 ire1 + i_6 a6sig + i_4 min(perk, 1)                     adaptive induction strength (1 in wild type)
      dBp/dt = ( Bp_inf - Bp ) / tau_B ,  Bp_inf = bip [ 1 + beta_B ind ( A(Ubar) - A(1) ) ] ,  A(u) = u^2/(K_A^2 + u^2)
```
- `U` is the unfolded / misfolded proinsulin burden (1 at reference). (S3) is a load / capacity balance with
  translational attenuation in the structure of the Trusina and Diedrichs models (production divided by
  `1 + eIF2a-P/K`; Diedrichs form `SRC-FILE`); the algebraic closure and constants are `ASSUMED`.
- `m_frac` is the fraction of proinsulin output that is a dominant misfolding mutant: it removes that fraction from
  the yield (S5) and multiplies the burden by `1 + k_mut m_frac` (S3). `f_mis` is the misfolding propensity of
  wild-type product (translation fidelity).
- `Phi` separates productive folding (share `w_f`, needs ER Ca, sensitive to oxidative damage) from disposal
  (ERAD and autophagy). Both scale with the adaptive pool `Bp`.
- (S7) weights `i_6 : i_4 : i_X = 0.57 : 0.33 : 0.10` are the ratio of the ATF6, ATF4 and XBP1 induction constants of
  BiP mRNA in Diedrichs 2018 (`alphaA6 0.012, alphaA4 0.007, alphaX 0.002` `SRC-FILE`, fibroblasts); using them for
  beta cells is `ASSUMED`. The ATF4 share makes part of the adaptive response PERK-dependent.

#### 4.3.2 ER Ca integrity, TXNIP, redox, mitochondria
```
(S8)  ds_ER/dt = ( s_inf - s_ER ) / tau_s
      s_inf = (1 + k_sC CHOP_ref) / ( 1 + k_sC CHOPbar + k_sX (X - 1)_+ + k_sF FFA + k_sN cyt )
(S9)  TX   = txnip [ hill(Jbar, k_tx J_set, 2) + t_U (CHOPbar + Rbar) ] / TX_ref           driven by GLYCOLYTIC flux
(S10) AOX  = aox ( 1 + n_N nrf2 X/(K_N + X) ) / ( 1 + n_N/(K_N + 1) )
      ROS  = [ rho_m (J_raw_bar/J_set)(1 + d_mito (1 - Mh)) + rho_er Jsyn + rho_tx TX + rho_cy cyt + rho_F FFA + rho_O O~ ]
             / ( AOX ROS_ref )                                                  mitochondrial term: OXIDATIVE flux
      dX/dt = ( ROS - X ) / tau_X
(S11) dMh/dt = [ q_mph (1 - Mh) - delta_M (X - 1)_+ Mh ] / tau_M
      relaxation form: Mh_inf = q_mph/(q_mph + delta_M (X-1)_+) ,  tau_eff = tau_M/(q_mph + delta_M (X-1)_+)
      m_ox = Mh mt   is handed to Tier R (R3)
```
`cyt = E(t)` is the cytokine level set by the immune knob (4.5). `O~ = O - O_ref` if the IAPP module is on, else 0.
Closed loops: CHOP -> SERCA down -> ER Ca down -> `phiCa` down -> `U` up (ER loop); ROS -> `Mh` down -> more ROS
per unit flux and lower ATP signal -> glucose up (redox-mitochondria loop).

**Design rule (decision 5):** no slow equation reads plasma glucose. Toxicity is driven by intracellular flux:
`Jbar` (glycolytic; TXNIP and identity) and `J_raw_bar` (oxidative; ROS and the adaptation controller).

#### 4.3.3 Identity
```
(S12) S_id   = w_iX (X - 1)_+ + w_iU (Ubar - 1)_+ + w_iG ( Jbar/(k_ok J_set) - 1 )_+ + w_iC cyt
      dId/dt = k_re redif (1 - Id) - k_de id_frag hill(S_id, K_id, q_id) Id
```
`Id` multiplies the number of secreting cells, not the per-cell rate. Dedifferentiated cells do not secrete and die
at the class hazard. `k_de/k_re = 1.5` caps dedifferentiation at 60%, between the two disputed human estimates
(32% vs "minimal" `SNIPPET`); the ratio is an ensemble parameter.

#### 4.3.4 Priming, hazard, replication, adaptation, number
```
(S13) Act   = ( b_bim bim + (1 - b_bim) puma ) [ w_C CHOPbar + w_J Rbar + w_T (TX - 1)_+ + w_dam (X - 1)_+
                                                 + w_Ca calp ( cbar/c_ref - c_tox )_+ + w_cy cyt_sens cyt + w_O O~ ]
      Guard = g_M mcl1 min( attbar/att_ref , att_cap ) + g_2 bcl2 + g_X bclxl
      Prime = bax Act / Guard
(S14) h     = h0 + exec h_max hill(Prime, K_P,k , n_P) + h_imm ,     K_P,k = K_P exp(sigma_het z_k)
      h_imm = kap_imm vis E(t) ( 1 + v_U (Ubar - 1)_+ )
(S15) gW    = max( ( hill(W, K_W, 4) - hill(1, K_W, 4) ) / ( 1 - hill(1, K_W, 4) ) , 0 )
      cap   = c_inf + (1 - c_inf) exp( -(age - age_ref)_+ / tau_age )
      prep  = 1 - p_rep ( 1 - min(perk, 1) )^2
      rho   = rho_norm,k rho0 rep prep [ (1 - CHOPbar)_+ / (1 - CHOP_ref) ] ( 1 + cap (F_rho - 1) gW )
(S16) dgamma/dt = ( gam_max tanh( (J_raw_bar - J_set)/J_w ) - gamma ) / tau_g
(S17) dB/dt = ( rho - h ) B ;   dD_cum/dt = h B
```
- MCL1 is short-lived and translation-dependent, so its share of `Guard` scales with attenuation: PERK protects the
  ER but lowers the guardian `RECALLED`. The cap `att_cap` stops unattenuated translation from raising it without bound.
- `h0 = rho0` at reference; baseline turnover is balanced at every age (`gW = 0` at `W = 1`), and only the inducible
  part of replication declines with age (`cap`).
- (S16) is an integral-like controller with limited authority: it pins the daily mean oxidative flux to `J_set` while
  `|gamma| < gam_max`. Because it senses flux through glucokinase and mitochondria, a defect there is *defended* at a
  higher glucose (regulated set-point) instead of being compensated.
- `exec` scales execution downstream of MOMP (caspases, XIAP).
- **Range of the Ca-overload term** `RUN-V`: `cbar <= c_r + (c_a - c_r) = 0.25 uM`; the human `c_ref` is 0.108 uM
  (fasting glucose sits above the human activity threshold), the mouse `c_ref` 0.069 uM. The term
  `(cbar/c_ref - c_tox)_+` is therefore 0 in any normoglycaemic state, switches on when the daily mean active
  fraction exceeds about 0.54 (human; sustained glucose above about 7 mM) or 0.18 (mouse), and is at most 0.80
  (human) or 2.1 (mouse), i.e. at most 0.40 or 1.06 in `Act` per unit `calp`. Alleles that act only through
  `slow.calp` (WFS1, CISD2) have no effect until the genotype is hyperglycaemic. With the pre-validation plateau law
  (`PF <= 0.67`) the human term never exceeded 0.03 and was effectively dead.

#### 4.3.5 Slow-layer parameters
All slow parameters are dimensionless unless a unit is stated in the Default or Meaning column; rates are per day.

| Name | Default (human / mouse) | Meaning | Bounds | Provenance |
|---|---|---|---|---|
| `slow.f_ins`, `slow.f_mis` | 1, 1 | insulin gene output; misfolding propensity of wild-type product | 0.01-3; 0.3-10 | gene handles |
| `slow.m_frac`, `slow.k_mut` | 0, 10 / 26 | dominant-mutant share; burden per unit share | 0-1; 2-60 | handle; `CAL:G09,G11` (10: human-profile `dx7` at 0.32 y with `m_frac` 0.5; 26: mouse 9 mM crossed at 5.6 weeks with `m_frac` 0.25 `RUN-V`) |
| `slow.S_ext`, `slow.k_lipo` | 0, 0.6 | chemical and lipotoxic misfolding inputs | 0-20; 0-3 | protocol input; `CAL:S07` |
| `slow.K_att`, `slow.perk` | 1, 1 | attenuation half-point; PERK output | 0.1-50; 0.01-2 | `ASSUMED` `CAL:G12`; handles |
| `slow.w_f`, `slow.w_aut` | 0.8, 0.3 | share of clearance by productive folding; autophagy share of disposal | 0.5-0.95; 0-0.6 | `ASSUMED` |
| `slow.fold`, `slow.erad`, `slow.aut`, `slow.bip`, `slow.export` | 1 | chaperone capacity; ERAD; autophagy; BiP dosage; ER exit | 0.05-3 | gene handles |
| `slow.K_f`, `slow.h_f`, `slow.k_fX` | 150 uM, 2, 0.15 | Ca dependence of folding; oxidative impairment | 50-400; 1-4; 0-1 | `ASSUMED` |
| `slow.beta_B`, `slow.K_A` | 3, 2 | maximal chaperone induction (Bp up to 3.4); half-point | 0.5-8; 1-6 | `ASSUMED` `CAL:S05` |
| `slow.i_6`, `slow.i_4`, `slow.i_X` | 0.57, 0.33, 0.10 | ATF6, ATF4 and XBP1 shares of adaptive induction | sum = 1 | `DERIVED` from Diedrichs `SRC-FILE`; transfer `ASSUMED` |
| `slow.xbp1`, `slow.ire1`, `slow.atf6`, `slow.wfs1`, `slow.chop` | 1 | pathway dosages | 0-3 | gene handles |
| `slow.k_W` | 1.0 | ATF6 disinhibition at complete WFS1 loss | 0-3 | `ASSUMED`; topology from Erguler 2013 `SRC-FILE` |
| `slow.K_c`, `slow.n_c`, `slow.a_6` | 4, 3, 0.3 | CHOP induction; ATF6 share of CHOP drive | 1.5-10; 1-6; 0-0.6 | `CAL:G09,G10` |
| `slow.K_R`, `slow.rho_ridd` | 5, 0.5 | IRE1 hyperactivation; RIDD strength | 2-12; 0-0.9 | `ASSUMED`; RIDD exists `SNIPPET` |
| `slow.K_x` | 3 | ER-exit congestion half-point | 1.2-10 | `CAL:G09,G10` |
| `slow.tau_B`, `slow.tau_s`, `slow.tau_X`, `slow.tau_M`, `slow.tau_C` | 2.76, 1, 14, 20, 33 / 10 | days | x0.5-x2 | see state table |
| `slow.s_frac` | 0.5 | secreted share of synthesis at reference | 0.2-0.8 | `ASSUMED` |
| `slow.k_sC`, `slow.k_sX`, `slow.k_sF`, `slow.k_sN` | 1.5, 0.15, 0.5, 1 | SERCA inhibition by CHOP, damage, lipid, cytokines | 0-5 | `ASSUMED`; directions `SNIPPET` |
| `slow.txnip`, `slow.k_tx`, `slow.t_U` | 1, 1.67, 0.3 | TXNIP dosage; flux half-point relative to `J_set`; UPR induction | 0-3; 1.1-3; 0-1 | handle; `ASSUMED` `CAL:G19` |
| `slow.aox`, `slow.nrf2`, `slow.n_N`, `slow.K_N` | 1, 1, 1, 2 | basal antioxidant capacity; inducibility dosage; induction; half-point | 0.2-3; 0-3; 0-3; 0.5-6 | handles; `ASSUMED` (low islet capacity `SNIPPET` is in the normalisation) |
| `slow.rho_m`, `slow.rho_er`, `slow.rho_tx`, `slow.rho_cy`, `slow.rho_F`, `slow.d_mito` | 0.6, 0.25, 0.15, 0.5, 0.3, 2 | ROS source weights; extra leak of damaged mitochondria | 0-1 (first three sum to 1); 0-2; 0-2; 0-5 | `ASSUMED` |
| `slow.q_mph`, `slow.delta_M` | 1, 0.3 | mitophagy capacity; damage rate | 0.1-3; 0-1 | handle; `ASSUMED` |
| `slow.k_re`, `slow.k_de` | 1/60, 1.5/60 | 1/day | x0.3-x3 | `ASSUMED` `CAL:G07,S12` |
| `slow.K_id`, `slow.q_id`, `slow.w_iX`, `slow.w_iU`, `slow.w_iG`, `slow.w_iC`, `slow.k_ok` | 2, 3, 1, 0.5, 1.5, 0.5, 1.25 | identity stress | 0.5-6; 2-5; 0-3 (weights); 1.05-2 | `ASSUMED` |
| `slow.id_frag`, `slow.redif` | 1, 1 | dedifferentiation fragility; redifferentiation capacity | 0.2-5 | gene handles |
| `slow.w_C`, `slow.w_J`, `slow.w_T`, `slow.w_dam`, `slow.w_Ca`, `slow.w_cy`, `slow.c_tox` | 6, 6, 0.5, 0.5, 0.5, 1, 1.5 | priming weights; Ca-overload onset | 0-20; fixed | `ASSUMED` `CAL:S09,G09,G12,G19` |
| `slow.b_bim`, `slow.g_M`, `slow.g_2`, `slow.g_X`, `slow.att_cap` | 0.6, 0.4, 0.3, 0.3, 1.25 | BIM share of activators; guardian shares (sum 1); cap | 0.3-0.8; -; 1-2 | `ASSUMED`; which inputs act on which protein `SNIPPET` |
| `slow.bim`, `slow.puma`, `slow.mcl1`, `slow.bcl2`, `slow.bclxl`, `slow.bax`, `slow.exec`, `slow.calp`, `slow.cyt_sens`, `slow.vis` | 1 | BCL-2-family dosages; execution; calpain gain; cytokine sensitivity; immune visibility | 0-3 | gene handles |
| `slow.K_P`, `slow.n_P` | 3.8, 4 | hazard half-point and steepness | 2-8; 3-6 | `CAL:S12,S13,G09`: 3.8 gives a hazard of 4.6x baseline one year after `dx7` and 13x late in the untreated course `RUN-V` (about 3x and 7x with the pre-validation defaults `RUN-S`); n >= 4 `ASSUMED` |
| `slow.h0`, `slow.rho0` | 1.3e-4 / 2e-2 | 1/day | 0.5e-4-5e-4 / 0.5e-2-3e-2 | human `DERIVED` from Ha 2016 (`P/tau_b`, `tau_b = 8570` `SRC-FILE+`); mouse `RECALLED` 1-3 %/day |
| `slow.h_max` | 0.02 / 0.08 | 1/day | 0.005-0.2 | `CAL:S12,S13,G09` |
| `slow.F_rho`, `slow.K_W`, `slow.rep` | 2 / 3, 2, 1 | maximal replication fold; workload half-point; replication dosage | 1-4.5; 1.2-4; 0.1-3 | `ASSUMED` (human "under 2x"); handle |
| `slow.p_rep` | 0.8 | PERK dependence of replication | 0-1 | `ASSUMED` `CAL:G12` (`RECALLED`: proliferation defect of PERK-null beta cells) |
| `slow.c_inf`, `slow.tau_age`, `slow.age_ref` | 0.5 / 1, 15 y, 20 y | age decline of inducible replication | 0-1; 5-40; fixed | `ASSUMED` from "turnover confined to the first three decades" `SNIPPET` |
| `slow.gam_max`, `slow.J_w`, `slow.tau_g` | 0.12, 0.03, 2.14 d | adaptation authority, band, time constant | 0.03-0.3; 0.01-0.1; 1-5 | `CAL:O02,O03,G01`; Ha 2016 uses +-0.1 in the same role `SRC-FILE+` |
| `slow.kap_imm`, `slow.v_U` | 2e-3 /day, 0.3 | killing rate per unit E; visibility gain under ER stress | 1e-4-2e-2; 0-2 | `ASSUMED` |
| `slow.sigma_het` | 0.25 | log-SD of stress tolerance across classes | 0-0.6 | `RECALLED` (protein-level CV 0.2-0.3) |
| `slow.lambda_vitro` | 1 | hazard multiplier in culture protocols (hours mode only) | 0.1-100 | `CAL:S06` |
| `slow.tau_E_h`, `tau_x_h`, `tau_A4_h`, `tau_CHOP_h`, `tau_R_h`, `tau_b_h`, `tau_U_h`, `tau_P_h` | 0.5, 2.5, 4.3, 3.0, 2, 13, 0.2, 6 | hours (hours mode only) | x0.5-x2 | x, A4, CHOP, b `DERIVED` from Diedrichs rates `SRC-FILE`; E, R, P `ASSUMED`; U `CALIBRATED: S02 (was 1; 4.3.6)` |
| `slow.iapp_on`, `slow.iapp`, `slow.k_nuc`, `slow.k_clr`, `slow.w_O`, `slow.rho_O` | 0, 1, 1/3650, 1/60, 0.5, 0.2 | IAPP module switch and constants | - | `ASSUMED`, not run |

#### 4.3.6 Hours mode (in-vitro protocols; no organism loop)
Medium glucose is fixed, one operating point (`inc = 0`), mean = that point. The six signalling variables become
dynamic; all other slow states keep their day-scale equations (time converted to hours). Integrator:
`solve_ivp(method="LSODA", rtol=1e-6, atol=1e-9)` on one cell or a small batch.
```
dU/dt    = [ S_tr att + S_x - kap Phi U ] / tau_U_h ,   att = 1/(1 + Ep/K_att)
dEp/dt   = ( perk U - Ep ) / tau_E_h
dA4/dt   = ( Ep - A4 ) / tau_A4_h
dCHOP/dt = ( chop hill( (1 - a_6) A4 + a_6 a6sig U , K_c, n_c ) - CHOP ) / tau_CHOP_h
dx/dt    = ( A(U) - x ) / tau_x_h
db/dt    = ( bip [ 1 + beta_B ind ( x - A(1) ) ] - b ) / tau_b_h ;   dBp/dt = ( b - Bp ) / (24 tau_B)
dR/dt    = ( ire1 hill(U, K_R, 4) - R ) / tau_R_h
dPeff/dt = ( Prime - Peff ) / tau_P_h ;   h = lambda_vitro [ h0 + exec h_max hill(Peff, K_P, n_P) ]
```
With slow states frozen, the steady state of these equations equals the `days`-mode closed forms (S3)-(S5), (S7)
(unit test N05, tolerance 1e-6; measured difference 2e-16 at 5.5, 11 and 25 mM `RUN-V`). Drug clamps: thapsigargin
`fast.serca = 0.02`; tunicamycin-like `slow.S_ext > 0`; palmitate-like `FFA = 1`.

Rules added by the validation run (`RUN-V`, human profile, one cell):
- **Initial state** `ASSUMED`: the hours-mode fixed point at the protocol's baseline glucose with all states dynamic
  and the hazard switched off, obtained by integrating 200 days (4800 h) from the reference state. At 5.5 mM this is
  NOT the reference individual (whose day is split between 5.00 and 5.38 mM): `U` 1.071, `CHOP` 0.0188, `Bp` 1.068,
  `s_ER` 0.978, `X` 1.116, `Mh` 0.966, `C` 0.748, `gamma` +0.047, `Prime` 0.244.
- In hours mode the per-point quantities replace the daily means: `CHOPbar -> CHOP`, `Rbar -> R`, `Ubar -> U`,
  `attbar -> 1/(1 + Ep/K_att)`, `Jbar -> J`, `cbar -> c`, `W = GF/GF_ref`; `gamma` follows (S16) with time in hours.
- `tau_U_h` is **0.2 h** `CALIBRATED: S02` (was 1). The relaxation rate of `U` is `kap Phi/tau_U_h`; with SERCA
  blocked `Phi` falls to about 0.2, so 1 h gave half-times of 2.4 h for `U` and 2.9 h for eIF2a-P (target < 1 h) and
  10.1 h for CHOP. With 0.2 h: eIF2a-P 0.86 h, XBP1s 2.1 h, ATF4 3.7 h, CHOP 6.2 h, BiP mRNA 9.5 h, priming `Peff`
  9.2 h, hazard about 14 h (half-times of the 0-24 h change); hazard 1.00x baseline at 2 h, 37x at 24 h and 4.6x at
  96 h (the chaperone pool catches up); 0.78% dead at 96 h. The order of S01 holds when the hazard itself (not
  `Peff`) is timed.
  `tau_U_h` does not enter `days` mode.
- 96 h at 5.5 mM gives 0.052% dead cells with `lambda_vitro = 1` (S06 wants 0.2-1.5%, so calibration will set
  `lambda_vitro` to about 4-30); 25 mM gives a hazard of 6.7x at 24 h and 8.2x at 96 h, dead fraction 0.35% = 6.7x
  control (above the S06 range 1.5-4x: with continuous activity at 25 mM the Ca-overload term is on; with the
  pre-validation plateau law the ratio was 3.5x. `w_Ca` or `c_tox` is the constant to calibrate on S06).
  A 2 h thapsigargin pulse returns every marker to within 9% of baseline by 24 h (S03; the
  largest residual is `Peff` at 1.08x). `FFA = 1` for 96 h raises the hazard only 1.5x at 24-48 h and 1.2x at 96 h
  with `k_lipo = 0.6` (S07 wants 2-9x: `k_lipo` must be raised by the calibration stage; not changed here because
  it also enters the `OB` scenario).
- Cost: 300-600 right-hand-side calls and 0.05-0.2 s per 96 h protocol; LSODA `1e-6/1e-9` had no failure.

#### 4.3.7 IAPP module (optional, human profile, off by default)
`dO/dt = k_nuc iapp W^2 - k_clr aut O`; `O_ref = k_nuc/k_clr`; `O~ = O - O_ref` enters (S10) and (S13). Not run by
anyone this session; genes that need it are flagged `requires_module: iapp` and excluded from default panels.

### 4.4 Organism layer (time unit: day)

For each operating point j (fasting: `R = R0`, `inc = 0`; fed: `R = meal R0`, `inc = 1`; weights `1 - w_fed`, `w_fed`):
```
(O1) R_j = ( E_G0 + (S_I/S(t)) I_j ) G_j + k_ren sp(G_j - G_ren, s_ren)
(O2) I_j = kappa_I SUM_k B_k Id_k ISR_k(G_j, inc_j) / k_I
(O3) dA1c/dt = ( A1c_inf - A1c ) / tau_A1c ,   A1c_inf(%) = ( Gbar + 2.5944 ) / 1.5944
```
(O1)-(O2) is the Topp / Ha-Satin-Sherman loop (`G' = R0 - (E_G0 + S_I I) G`, `I' = b ISR/BV - k I` `SRC-FILE+`) at
quasi-steady state, plus renal loss and a fed operating point. One scalar root in `G_j` per trajectory and operating
point; the residual `(O1 right side) - R_j` is increasing in `G_j`.

| Name | Default (human / mouse) | Unit | Bounds | Provenance |
|---|---|---|---|---|
| `org.R0` | 47.96 | mM/day | fixed | `DERIVED` 864 mg/dl/day `SRC-FILE+` / 18.016 |
| `org.E_G0` | 1.44 | 1/day | fixed | `SRC-FILE+` |
| `org.S_I` | 1.2 | ml/uU/day | fixed | `ASSUMED` (Ha 0.8 `SRC-FILE+`, Topp 0.72 `SRC-FILE`); only the fold `S` matters |
| `org.k_I` | 700 | 1/day | fixed | `SRC-FILE+` |
| `org.G_fast_ref` | 5.0 / 6.0 | mM | 4.3-5.6 / 5-7 | `CAL:O01`; `kappa_I` is derived from it (4.6) |
| `org.meal`, `org.w_fed` | 2.2, 0.4 | -, - | 1.2-4; 0.2-0.6 | `ASSUMED`; reference fed glucose 5.38 mM, HbA1c estimate 4.86% (slightly low) `RUN-V` |
| `org.k_ren`, `org.G_ren`, `org.s_ren` | 6, 10, 0.5 | 1/day, mM, mM | 1-20; 6-13; fixed | `ASSUMED` (renal threshold about 10 mM `RECALLED`); `G_ren` is a gene handle |
| `org.tau_A1c` | 40 | day | 20-60 | `ASSUMED`; eAG regression `SNIPPET` |
| `org.G_dx7`, `org.G_dx11`, `org.A1c_dx` | 7.0 / 9.0, 11.1 / 13.9, 6.5 / off | mM, mM, % | fixed | human `SNIPPET`; mouse `ASSUMED` (mouse reference fasting is 6.0 mM) |
| `org.sustain_d` | 90 / 14 | day | fixed | `ASSUMED` |
| `org.cap_frac` | 0.40 | - | 0.2-0.6 | `ASSUMED` |

Read-outs (`organism/readouts.py`): fasting and fed glucose, HbA1c estimate, fasting insulin, HOMA-IR `= G I/22.5`,
HOMA-B `= 20 I/(G - 3.5)` `SNIPPET`, disposition index `= I_fasting S_I/S`, per-class and total `B`, `Id`, `C`,
hazard, cumulative deaths. Reference human `RUN-V`: fasting 5.00 mM, insulin 6.79 uU/ml, HOMA-IR 1.51, HOMA-B 91%.
Note for implementers: without insulin the fasting glucose of the model is capped by the renal term at
`(R0 + k_ren G_ren)/(E_G0 + k_ren)` = 14.51 mM in both profiles (22.2 mM at the fed point) `DERIVED`, reproduced
`RUN-V`. The mouse decompensation threshold `G_dx11` = 13.9 mM is therefore reached only when insulin is below
about 5% of reference; mouse `dx11` times are late for that reason (Akita-like: `dx7` at 5.6 weeks, `dx11` at 14 weeks).

### 4.5 Environment and scenarios

| Knob | Registry name | Definition |
|---|---|---|
| insulin-resistance fold | `env.S_target`, `env.ramp_y`, `env.S_mult` | `S(t) = S_mult * S_target^min(t/ramp, 1)` (geometric ramp from 1 starting at t = 0; `ramp_y` = 10 y human, 0.1 y mouse). `S_mult` (default 1) is the genotype's out-of-cell contribution |
| lipid load | `env.ffa_mode`, `env.FFA`, `env.FFA_add` | `FFA(t) = clip(FFA_env + FFA_add, 0, 1)`; `ffa_mode = "off"`: 0; `"const"`: `env.FFA`; `"obesity"`: `(S - 1)/(S + 2)` with the current `S` |
| autoimmune pressure | `env.E`, `env.E_add`, `env.E_schedule` | `E(t) = E_env(t) + E_add`; default constant `env.E`; optional piecewise-constant schedule `[(t_start_y, value), ...]`. `cyt = E` |
| initial state | `init.B0`, `init.age0` | cell number at t = 0 relative to reference (developmental genes, pancreatectomy at t = 0); starting age 20 y (human), ignored for mouse (`c_inf = 1`) |
| events | `Environment.events` | list of `Event(t_years, kind, value)`: `remove_cells` (`B *= 1 - value`), `set_param` (`name`, `value`; drug clamps), `scale_param` |

Drug clamps as `set_param` / `scale_param` events or protocol settings: sulfonylurea `fast.gbar_KATP x0.02`
`CALIBRATED: F21 (x0.03 gave a mouse active fraction of 0.27 at 3 mM, target > 0.3; x0.02 gives 0.34 mouse, 0.55
human)`; diazoxide `fast.f_ATP x10` `CALIBRATED: F20 (x5 left the human profile at threshold at 16.7 mM: active
fraction 0.03 and secretion 2.7x basal; x10 gives 0.97x basal human, 1.005x mouse)`; nifedipine `fast.g_Ca x0.1`;
GLP-1 `inc = 1`; thapsigargin `fast.serca = 0.02`. Clamp sizes are protocol assumptions (saturating drug), not
gene effects.

Standard scenarios (`data/environments.toml`):

| Id | Profile | Definition | Use |
|---|---|---|---|
| `REF` | both | `S_target = 1`, no lipid, `E = 0`; horizon 40 y (human, age 20-60), 1 y (mouse) | reference, drift tests |
| `DEM` | human | demand ladder `log2 S_target` in {-1, -0.5, ..., 4.5}, 10-y ramp, horizon 40 y | margins M7, M11 |
| `STD` | human | `S_target = 2` | standard environment for fixed-environment outcomes |
| `OB` | human | `DEM` with `ffa_mode = "obesity"` | margin under lipid load (`M11_ob`) |
| `IMM` | human | `log2 E` in {-6, -5, -4, -3, -2, -1, 0} at `S_target = 1` `CALIBRATED: the wild type already fails at 2^-4 (dx11 at 39.8 y), so the old lowest level -4 censored M_imm of the reference (RUN-V)` | immune margin `M_imm` |
| `PX50` | human | `remove_cells 0.5` at age 30, `S_target = 1` | O04, O06 |
| `M-REF`, `M-HFD`, `M-PX60`, `M-PX90` | mouse | reference; `S_target = 3` over 0.1 y with `FFA = 0.5`; remove 60% / 90% at t = 0 | mouse anchors |
| `VITRO-*` | both | hours mode: glucose 5.5 / 11 / 25 mM; thapsigargin; `FFA = 1`; pulse-washout | S01-S09 |

### 4.6 Reference normalisation (`engine/reference.py: calibrate_reference`)

For a given baseline `ParamSet` (one ensemble member; **wild-type genotype**), compute constants so that the
reference individual is an exact fixed point of the whole model with fasting glucose `G_fast_ref`. Gene effects are
applied afterwards to the parameter set; the reference constants of the member are **not** recomputed for mutants.

Algorithm (all with `gamma = 0`, `m_ox = 1`, `s_ER = 1`, `C = 1`, `Bp = 1`, `X = 1`, `Mh = 1`, `Id = 1`, `SUM_k B_k = 1`):
1. `J_th = hill(G_thr, K_GK, n_GK)`; `K_TJ = hill(G_T, K_GK, n_GK)`.
2. Fasting point: evaluate Tier R at `G_fast_ref`, `inc = 0`. `I_ref = (R0/G_fast_ref - E_G0)/S_I` (renal term is
   negligible there; include it for exactness). `kappa_I = I_ref k_I / ISR(G_fast_ref)`.
3. Fed point: solve (O1)-(O2) for `G_fed_ref` with `R = meal R0`, `inc = 1`.
4. Daily means at the two points: `T_ref = Trbar`, `J_set = J_raw_bar` (equals `Jbar`), `GF_ref = GFbar`, `c_ref = cbar`,
   `phiCa_ref = mean_j hill(c_er_j, K_f, h_f)`.
5. `kap`: bisection on `kap` in [0.05, 5] (60 iterations) so that the daily mean of `U_j` from (S3) is exactly 1 with
   `Phi_j = w_f phiCa_j + (1 - w_f)`.
6. With that `U_j`: `att_ref = attbar`; `CHOP_ref = CHOPbar`; `R_ref = Rbar`; `Jsyn_ref` = the mean in (S5) before
   normalisation; `TX_ref = hill(J_set, k_tx J_set, 2) + t_U (CHOP_ref + R_ref)`; `ROS_ref = rho_m + rho_er + rho_tx`.
7. Per class: `Prime_ref = (w_C CHOP_ref + w_J R_ref)/(g_M + g_2 + g_X)`; `h_ref,k = h0 + h_max hill(Prime_ref, K_P,k, n_P)`;
   `rho_norm,k = h_ref,k / rho0`.
8. `Sec11_ref = ISR(11 mM, inc = 0)` at the reference state (per cell); `O_ref` if the IAPP module is on.

Reference constants with the defaults `RUN-V` (human / mouse; regression values, to the printed digits, last
digit +-1; prototype with the converged (R1), 8.4.1 - with the two-pass (R1) `kappa_I` was 83706 / 65217, a
change of 1.2e-4 / 2.8e-4 that follows from `ISR(G_fast_ref)` falling by the same fraction; every other constant
is unchanged to the printed digits):
`kappa_I` 83716 / 65235; `J_th` 0.216 / 0.380; `K_TJ` 0.346; `J_set` 0.312 / 0.380; `T_ref` 0.446 / 0.586;
`c_ref` 0.1082 / 0.0690 uM; `phiCa_ref` 0.657 / 0.488; `kap` 0.499 / 0.500; `att_ref` 0.500; `CHOP_ref` 0.0154;
`R_ref` 0.0016; `Jsyn_ref` 0.499; `TX_ref` 0.269; `Prime_ref` 0.102; `I_ref` 6.79 / 5.46 uU/ml; `G_fed_ref`
5.38 / 6.60 mM; `GF_ref` 0.085 / 0.087 granules/min. With these the reference individual stays at state 1 to
5.7e-13 for 40 years (human, 5-day steps, K = 1 and K = 3) and to 4 decimals for 1 year (mouse, 0.5-day steps)
`RUN-V`. (Pre-validation values `RUN-S`: `kappa_I` 43258 / 38657, `GF_ref` 0.163 / 0.149, `G_fed_ref` 5.41 / 6.51,
`phiCa_ref` 0.698 / 0.505.)

### 4.7 Timescale bridging and the integration algorithm

| Separation | Fast side | Slow side | Method | Error control |
|---|---|---|---|---|
| A: ms -> minutes | spikes, bursts, Ca, pools | everything else | Tier R closed forms with separate silent / active averages (R6, R9) | audit `AUD` against Tier F; Tier F re-simulation of hits (7.8) |
| B: minutes -> hours | plasma glucose and insulin | cell state | algebraic root of (O1)-(O2) | residual below `1e-5 R_j`; fallback counted |
| C: hours -> day | meals; UPR signalling | day-scale states | two operating points; all nonlinear quantities are evaluated per point and then averaged (never at mean glucose); `Ep, A4, CHOP, x, R` at quasi-steady state | hours mode equals closed forms (N05); optional meal-resolved check on hits is stage 7 |
| D: days -> years | `gamma`, `s_ER`, `Bp` | `X`, `Mh`, `C`, `Id`, `B` | fixed time grid; exact exponential relaxation per state; linearly implicit steps for `gamma` and for the store `C` (the two states whose target depends steeply on themselves) | step-halving on hits; N03 |

**Time grid.** Uniform, fixed before the run, identical for every row of a batch: `num.dt` = 5 d (human), 0.5 d
(mouse). Event times are snapped to the grid. A row's result must not depend on which other rows share its batch
(test N07, bitwise).

**One step of `days` mode** (`engine/kernel.py: step`), for all `N` trajectories and `K` classes at once:
```
0. t -> S(t), FFA(t), E(t), cyt = E ; apply events scheduled at t.
1. Organism solve: G_j (j = 0, 1) from (O1)-(O2) with the current slow state.
     Newton with finite-difference slope (h = 1e-4 G), warm-started from the previous step's G_j (first step: from
     (G_fast_ref, G_fed_ref); the validation prototype started from 5 mM and all its fall-backs were in steps 0-1), 4 iterations,
     updates clipped to [-0.3 G, +0.5 G], G kept in [0.3, 80] mM.
     Rows with |residual| > 1e-5 R_j take the result of a 45-step bisection on [0.3, 80] mM instead. The choice is
     made PER ROW (np.where on the row's own residual), so a row never depends on its batch (N07); count fallbacks.
     Keep FastOut at both points.
2. Algebraic slow quantities (S1)-(S5), (S7)-(S10), (S12)-(S15) and the gamma target of (S16).
3. Linearly implicit gamma step:
     gam_inf  = gam_max tanh((J_raw_bar - J_set)/J_w)
     repeat step 1 once with gamma + eps (eps = 0.004, all classes shifted together, warm start) -> gam_inf_eps
     slope    = min( (gam_inf_eps - gam_inf)/eps , 0 )
     a        = 1 - exp(-dt/tau_g)
     gamma   <- clip( gamma + a (gam_inf - gamma)/(1 - a slope) , -gam_max, gam_max )
4. Other states, all from the quantities of step 2 (computed at the old state):
     Bp, s_ER, X :  y <- y_inf + (y - y_inf) exp(-dt/tau)
     Mh         :  same with Mh_inf and tau_eff of (S11)
     Id         :  Id_inf = r/(r + d), r = k_re redif, d = k_de id_frag hill(S_id, K_id, q_id) ;
                   Id <- Id_inf + (Id - Id_inf) exp(-dt (r + d))
     C          :  a = dt/tau_C ;  C <- max( (C + a Jsyn) / (1 + a (s_frac W/C + 1 - s_frac)) , 1e-3 )
                   (linearly implicit in the two loss terms; W and Jsyn from step 2, C on the right side is the old
                   value; same fixed point as (S6), positivity preserving.)
                   CALIBRATED: numerical stability. The earlier explicit update
                   "C + dt [Jsyn - s_frac W - (1 - s_frac) C]/tau_C" is unstable at 5-day steps once the workload
                   is high (W above about 3): C then flips between the floor 0.001 and 0.25 on alternate steps
                   after decompensation and t_dx11 is wrong by up to 2.1 years (13.55 y instead of 11.40 y on the
                   S = 5.66 run); BIM-null M11 came out as 4.17 instead of 3.11 (RUN-V).
     B, D_cum   :  g = rho - h ;  phi = expm1(dt g)/g  (phi = dt where |g dt| < 1e-12) ;
                   D_cum <- D_cum + h B phi ;  births <- births + rho B phi ;  B <- B + g B phi   (= B exp(dt g))
                   CALIBRATED: with the earlier "D_cum + h B dt" the bookkeeping test N11 closed only to 4.5e-7;
                   with the exact integral of the step it closes to 5e-15 (RUN-V). `births` is a bookkeeping state
                   like D_cum.
     A1c        :  relaxation to A1c_inf (initialised at A1c_inf on the first step) ;   age <- age + dt/365
5. Capacity at a standard challenge: Sec11 = SUM_k B_k Id_k ISR_k(11 mM, inc = 0) / Sec11_ref   (one Tier R call).
6. Counters and events: dx7, dx11 (5.2); invariants (7.7); record if requested.
```
Why step 3 is mandatory `RUN-S`, confirmed `RUN-V`: with the explicit update `gamma <- gamma + a (gam_inf - gamma)`
the reference individual is stable at 0.5-day and 1-day steps, oscillates with period 2 between 4.5 and 5.5 mM at
2-day steps and between 3.9 and 6.3 mM at 5-day steps. With the two linearly implicit updates (gamma, store), end
states at 40 years on the 12-level demand ladder agree with the fully explicit 0.5-day run to 4 significant
figures at 1, 2.5, 5 and 10-day steps; event times differ from that reference by at most (`t_dx7` / `t_dx11`)
0.008 / 0.015 y at 1-day, 0.021 / 0.042 y at 2.5-day, **0.048 / 0.084 y at 5-day** and 0.093 / 0.179 y at 10-day
steps (do not use 10) `RUN-V`.
**These limits hold for the wild type on the demand ladder only.** Genotypes that fail at a fixed environment are
less accurate (implementation, scenario `REF`, difference to the fully explicit 0.5-day run in years, `t_dx7` /
`t_dx11`; K = 1, in brackets K = 3):

| Genotype | explicit 0.5-day run (y) | 5-day steps | 2.5-day steps | 1-day steps |
|---|---|---|---|---|
| `WFS1_lof` hom | 14.58 / 14.93 | -0.130 / -0.112 (-0.110 / -0.085) | -0.041 / -0.037 (-0.027 / -0.023) | +0.001 / +0.003 |
| `EIF2AK3_lof` hom | 2.51 / 6.86 | +0.122 / +0.137 (+0.133 / +0.140) | +0.060 / +0.062 (+0.064 / +0.071) | +0.023 / +0.022 |
| `INS_misfold` het | 0.22 / 0.39 | +0.100 / +0.095 (+0.090 / +0.086) | +0.059 / +0.047 (+0.056 / +0.045) | +0.026 / +0.021 |
| `m_frac` 0.25 | 22.01 / 22.61 | +0.084 / +0.103 (+0.082 / +0.110) | +0.049 / +0.055 (+0.048 / +0.062) | +0.026 / +0.026 |
| `KCNJ11_gof_strong` het | 0.00 / 2.15 | 0 / +0.016 (0 / +0.027) | 0 / +0.010 (0 / +0.007) | 0 / +0.003 |

With K = 7, the class count of the confirmation (same five genotypes, each against its own explicit K = 7 run):
at 5-day steps -0.108 / -0.082, +0.134 / +0.140, +0.090 / +0.086, +0.082 / +0.108, 0 / +0.022; at 2.5-day steps
-0.026 / -0.021, +0.066 / +0.064, +0.056 / +0.045, +0.048 / +0.060, 0 / +0.008.

So an event time from a screen run (5-day steps) is known to **0.15 y** (largest measured error 0.140 y), and
from the confirmation of a hit (2.5-day steps, 7.8) to **0.08 y** (largest measured 0.071 y: `EIF2AK3_lof` hom,
`t_dx11`, K = 3); the error has either sign. Margins are not affected at this level (N03: 2.5
and 5-day steps differ by less than 0.05). Event times quoted for a reported hit must be those of its
confirmation run (`confirmation` table, 7.9), with this accuracy stated.
Cost `RUN-V` (one core, per trajectory-step; a 40-year trajectory is 2920 steps): batch 4000: 5.8 us (K = 1), 11.4 us
(K = 3), i.e. 17 ms and 33 ms per 40-year trajectory; batch 1000: 7.3 / 14.6 us; batch 100: 33 / 40 us; batch 10:
270 / 280 us; a single row: 2.0-2.5 ms (6-7 s per trajectory). K = 3 costs 1.95x K = 1 at large batches.
Solver fall-backs: 276 of 7.9 million row-solves (0.003%) on the 33-genotype panel of Appendix B.4.

**Integration modes**

| Mode | Use | Dynamic states | Integrator |
|---|---|---|---|
| `tierF` | pharmacology, biphasic step, audit, hit re-simulation | 17 fast states; slow modifiers frozen | LSODA |
| `hours` | in-vitro protocols 0-96 h | 4.3.6 | LSODA |
| `days` | lifetime runs; the screen | 4.3 with UPR signalling at quasi-steady state | fixed grid as above |

### 4.8 Heterogeneity classes
`K` classes with Gauss-Hermite nodes on the log hazard half-point: `K_P,k = K_P exp(sigma_het z_k)`.
K = 1 (nominal stages, 7.5): `z = (0)`, `w = (1)`. K = 3 (default of the API; ensemble stage and confirmation):
`z = (-sqrt 3, 0, +sqrt 3)`, `w = (1/6, 2/3, 1/6)`. K = 7
(confirmation): nodes and normalised weights from `numpy.polynomial.hermite_e.hermegauss(7)`. All classes share
glucose and insulin; each has its own slow state; `B_k(0) = w_k B0`. Rationale: the hazard is a steep function; a
single class crosses it all at once, which exaggerates cliffs and therefore synthetic interactions.
Measured effect `RUN-V` (2344 nominal genotype sets, K = 3 against K = 1): margins lower by 0.055 on average, at most
0.09 (M11) and 0.12 (M7) apart; pairwise `eps_M` correlation 0.982, class agreement 99.6%; K = 7 equals K = 3 within
0.04 on the 8 genotypes tried. What K changes is the time course after failure: with K = 3 a tolerant class
survives (cell number 0.02 and hazard 3.3x baseline at 40 y on the S = 5.66 run, against 0.00 and 13x with K = 1)
and event times at a fixed environment move by years (`dx7` of the KCNJ11-mild x NFE2L2 pair at `STD`: 21.1 y
with K = 1, 13.8 y with K = 3). The cliff itself is not softened (11.3 risk 4).

---------------------------------------------------------------------------------------------------------------------

## 5. Definitions: cell loss, secretory failure, diabetes, outcome metrics

### 5.1 Three kinds of loss, never merged
All relative to the same ensemble member's wild-type run at the same age and environment (`_wt`).

| Component | Definition | Reversible |
|---|---|---|
| **death** | `L_death = 1 - SUM_k B_k / SUM_k B_k,wt`; also cumulative deaths `SUM_k D_cum,k` (separates "started with fewer cells" and "failed to expand" from "lost more") | no |
| **dedifferentiation** | `L_dediff = SUM_k B_k (1 - Id_k) / SUM_k B_k` | yes |
| **secretory failure per cell** | `L_func = 1 - ISR_cell(11 mM; current slow state) / ISR_cell(11 mM; wild-type slow state)`, number-weighted over differentiated cells | partly (store, `gamma`) |

Functional mass `F = SUM_k B_k Id_k`. Secretory capacity `Sec11 = SUM_k B_k Id_k ISR_k(11 mM, inc = 0) / Sec11_ref`.
Exact decomposition reported for every run: `ln(Sec11/Sec11_wt) = ln(B/B_wt) + ln(Id-weighted fraction ratio) +
ln(per-cell ISR ratio)`. A hit is labelled by its dominant term. Developmental defects are not simulated; they enter
only as `init.B0` and are tagged `developmental`.

### 5.2 Diabetes and decompensation
| Event | Definition |
|---|---|
| `dx7` (diagnostic hyperglycaemia) | fasting glucose `>= org.G_dx7` **or** HbA1c estimate `>= org.A1c_dx`, on every step for `org.sustain_d` consecutive days. `t_dx7` = start of that run |
| `dx11` (loss of the compensated state, "decompensation") | fasting glucose `>= org.G_dx11` **and** `Sec11 < org.cap_frac`, sustained `org.sustain_d` days. If the genotype changes `org.G_ren` by more than 5%, the glucose part is replaced by `>= org.G_dx7` |
| `ifg` | fasting 5.6-6.9 mM (human) at the horizon |
| `hypo` | fasting glucose < 3.5 mM (human) at 1 year; never counted as protection |

### 5.3 Safety margins (primary phenotypes)
- `M7(g)  = log2 S*`, `S*` = smallest `S_target` on scenario `DEM` for which `dx7` occurs before the horizon.
- `M11(g) = log2 S*` likewise for `dx11`. **Headline phenotype for "loss".**
- `M_imm(g) = log2 E*` on scenario `IMM` for `dx11`.
- Search bracket `log2 S` in [-1, 4.5]; a margin at a bracket end is censored (`cens = -1` low, `+1` high) and treated
  as an inequality (7.6). Wild type, human `RUN-V`: K = 1: `M7 = 2.23`, `M11 = 2.23`; K = 3: `M7 = 2.17`,
  `M11 = 2.17` (pre-validation defaults, K = 1: 2.20 / 2.27 `RUN-S`). The two margins coincide for the wild type
  at this resolution: once the diagnostic threshold is crossed under pure demand the untreated system always goes
  on to decompensate within the horizon. They separate for set-point genotypes (GCK het: 0.70 vs 3.30).

Algorithm `engine/margins.py: critical_margins`: (1) run the 12 ladder levels as one batch; (2) for each event, the
first failing level gives a bracket of width 0.5; (3) `num.bisect_rounds = 4` bisection rounds, each one trajectory
per row and event, give resolution 0.5/16 = 0.03; (4) return the bracket midpoint. Failure is assumed monotone in
`S_target`; the ladder run checks this (a non-failing level above a failing one sets flag `nonmonotone`).

### 5.4 Outcome classes (per genotype, member; scenario `STD` unless stated)
| Class | Rule |
|---|---|
| `normal` | no event at `STD`, `M11 >= M11_wt - 0.25` |
| `set_point` | `dx7` or `ifg` at `REF` or `STD` while `M7 < M11 - 1`, and death and dedifferentiation components below 5% at 30 y |
| `reduced_margin` | no event at `STD`, `M11 < M11_wt - 0.25` |
| `secretory_failure` | `dx11` at `STD` with `L_death < 0.2` at the crossing |
| `cell_loss` | `dx11` at `STD` with `L_death >= 0.2` at the crossing, or `L_death >= 0.5` at the horizon |
| `immune_only` | fails only on `IMM` |
| `hyperinsulinism` | `hypo` flag |

### 5.5 Metrics written per (genotype, member)
`M7, M11, M_imm` with censor flags; at `STD`: `t_dx7`, `t_dx11` (censored at horizon), `ln F/F_wt` (`lnF`) and
the functional mass itself at the horizon (`F_end`, fraction of the reference adult cell number; needed by
`eps_F`, 7.6), the three loss components at ages 30, 45, 60, fasting glucose and insulin at 1 y and at the
horizon, HbA1c estimate, `hypo`, class; diagnostics (`clipped`, `extrapolated`, `nonmonotone`, solver fallbacks,
`invalid`).

---------------------------------------------------------------------------------------------------------------------

## 6. Gene layer

### 6.1 Where it lives
Data, not code: `src/betacell/data/genes/<module>.yaml`, one file per module (`glucose_sensing, mitochondria,
katp_channels, ion_channels, ca_handling, exocytosis, insulin_gene, er_upr, proteostasis_autophagy, redox, apoptosis,
cell_cycle, identity_tf, incretin_gpcr, insulin_signalling, immune_interface, amyloid, out_of_cell, developmental`),
plus `panels.yaml`. Python code contains no gene name. The loader (`genes/catalog.py`) validates every entry against
the parameter registry.

### 6.2 File format (exact) and worked example
```yaml
# data/genes/katp_channels.yaml
- gene: KCNJ11
  hgnc_id: HGNC:6257
  module: katp_channels
  complex: KATP                      # optional obligate-complex id (composition rule 6.4)
  acts_in: beta_cell                 # beta_cell | organism_insulin_action | organism_immune | developmental
  evidence_grade: A                  # A monogenic + mechanism | B strong functional | C GWAS/suggestive | D speculative
  disease: [PNDM2, TNDM3, MODY13, HHF2, T2D-GWAS]
  inheritance: [AD, AR]
  provenance_gene: {tag: HPO, ref: "HPO 2026-09-02 genes_to_disease / phenotype.hpoa"}
  alleles:
    - id: KCNJ11_gof_strong          # allele CLASS, not a specific variant unless named
      class: GoF                     # LoF | hypomorph | GoF | dominant_negative | derepression | risk_common | protective
      screen: false                  # true: allele enters the default combinatorial panel
      screen_zygosity: het           # het | hom ; zygosity used when the allele enters a panel
      species_of_evidence: [human, mouse]
      mapping_confidence: high       # high | medium | low | unknown  (parameter, direction AND magnitude)
      requires_module: null          # e.g. iapp
      mechanism: "reduced ATP inhibition of Kir6.2; channel stays open at high glucose"
      effects:
        - param: fast.f_ATP          # must exist in the registry with role gene_handle
          kind: scale                # scale (multiply) | shift (add) | set (replace)
          het: {median: 3.2, gsd: 1.3}
          hom: {median: 12.0, gsd: 1.5}
          sign_flip_prob: 0.0        # probability that the direction is wrong (drawn once per ensemble member)
          calibrated_by: [G05]       # acceptance tests allowed to tune this number
          provenance: {tag: SNIPPET, ref: "Proks 2004 PNAS digest: ATP IC50 6.6 -> about 21 uM (heterozygous mix) -> about 83 uM (homomeric)"}
      notes: "sulfonylurea clamp = fast.gbar_KATP x0.02 (G06, hold-out)"
    - id: KCNJ11_lof
      class: LoF
      screen: true
      screen_zygosity: het
      species_of_evidence: [human, mouse]
      mapping_confidence: high
      mechanism: "fewer functional channels"
      effects:
        - param: fast.gbar_KATP
          kind: scale
          het: {median: 0.5, gsd: 1.5}
          hom: {median: 0.05, gsd: 2.0}
          sign_flip_prob: 0.0
          calibrated_by: [G08]
          provenance: {tag: ASSUMED, ref: "channel number proportional to functional subunit dosage"}
    - id: KCNJ11_E23K
      class: risk_common
      screen: true
      screen_zygosity: hom
      species_of_evidence: [human]
      mapping_confidence: low
      odds_ratio: {value: 1.15, tag: RECALLED, ref: "Gloyn 2003"}
      mechanism: "very small loss of ATP inhibition (unproven)"
      effects:
        - param: fast.f_ATP
          kind: scale
          het: {median: 1.02, gsd: 2.0}      # gsd applies to (median - 1) for |ln median| < 0.1, see 6.5
          hom: {median: 1.04, gsd: 2.0}
          sign_flip_prob: 0.1
          calibrated_by: [G30]
          provenance: {tag: ASSUMED, ref: "scaled by liability calibration (9.4)"}
```
Worked composition for genotype `"KCNJ11:KCNJ11_lof/+ | ABCC8:ABCC8_lof/+ | GCK:GCK_lof/+"` at median effects:
`fast.gbar_KATP`: both are LoF scale effects in complex `KATP` -> `min(0.5, 0.5) = 0.5` (not 0.25);
`fast.v_GK = 1 * 0.70 = 0.70`; every other parameter unchanged; no clipping; `ComposeReport` lists three applied
effects, one complex-min event, flags `clipped = False`, `extrapolated = False`.

Loader rules (violations raise `CatalogError` with file and gene):
1. every `effects[*].param` exists in the registry and has `role: gene_handle`; `scale` medians > 0; `gsd >= 1`;
   every effect and every gene has a provenance block with a known tag;
2. genes with `acts_in != beta_cell` may only target `env.*`, `init.B0` or `org.G_ren`; beta-cell genes may carry
   `env.*` effects in addition, for their peripheral action (IRS2, INSR);
3. `mapping_confidence` sets a minimum `gsd`: high 1.15, medium 1.5, low 2.0, unknown 3.0 and
   `sign_flip_prob >= 0.3`; a magnitude tagged `ASSUMED` or `RECALLED` needs `gsd >= 1.5` unless a listed
   `calibrated_by` test currently passes;
4. if the run's profile is not in `species_of_evidence`, the log-GSD is multiplied by 1.5 (species transfer);
5. `evidence_grade: D`, `requires_module` not enabled, and quarantined modules (9.6) are excluded from default panels;
6. two different `set` effects on one parameter in one genotype raise at composition time.

### 6.3 Genotype and dosage
`Genotype = {gene: (allele_id | "+", allele_id | "+")}`. Heterozygous = one non-reference allele, uses the `het`
magnitude; homozygous = the same allele twice, uses `hom`; compound heterozygous = product of the two `het` effects
per parameter (for `set`: an error unless equal). Magnitudes are stated explicitly by the curator. The helper
`genes.schema.derive_dosage(activity, model, e)` generates defaults:

| model | het multiplier for a null allele | Use |
|---|---|---|
| `additive` | 0.5 | enzymes and channels with clinically visible carriers |
| `haplosufficient` (e = 0.3) | 0.5^0.3 = 0.81 | recessive disease genes with clinically normal carriers (default for AR loss of function) |
| `dominant_negative(n)` | 0.5^n | n-mer assemblies poisoned by a mutant subunit |
| calibrated | stated number + `calibrated_by` | when an anchor exists (GCK het = 0.70) |

### 6.4 Composition: genotype -> ParamSet (`genes/compose.py`)
For each parameter p with base value `theta0_p` (the ensemble member's value):
```
m_p     = PROD over effects of kind scale on p, where LoF/hypomorph scale effects of genes sharing one `complex`
          are first reduced to their MINIMUM (one factor per complex)
d_p     = SUM of shift effects on p
theta_p = clip( set_p  if a set effect exists  else  theta0_p * m_p + d_p ,  lo_p , hi_p )
```
- Order-independent by construction (tested with random permutations).
- Clipping to hard bounds sets `clipped = True` on the row. Leaving the parameter's *calibrated domain* (registry
  field `domain`, the box over which Tier R was calibrated and audited) sets `extrapolated = True`. Neither is silent.
- Two genes on the same parameter (outside a complex) multiply. Their combination is reported as a **dose-response
  pair** against the single-parameter curve `M(theta_p)` (9 points), not as genetic epistasis (7.6).
- Vectorised: genotypes x effects is a sparse matrix of log-multipliers; composing 100,000 genotypes is one
  sparse-dense product plus the complex-min pass.

### 6.5 Effect-size uncertainty (`genes/sampling.py`)
`ln m ~ Normal(ln median, (ln gsd)^2)`. For near-neutral medians (`|ln median| < 0.1`, common variants) the draw is on
the deviation instead: `m = 1 + (median - 1) exp(ln(gsd) z)`. One standard-normal score `z` per (allele, ensemble
member), shared by all effects of the allele and by its het and hom forms, and reused for every genotype of that
member (common random numbers: epistasis is computed on paired draws). Truncation keeps a loss <= 1 and a gain >= 1
unless the sign flip fires (probability `sign_flip_prob`, one Bernoulli per allele and member): then `m -> 1/m`,
`d -> -d`. `set` effects are not sampled. Scores come from a scrambled Sobol sequence (`scipy.stats.qmc.Sobol`)
seeded from the run config.

**Pairing of the scores with the members** (`sample_effect_draws(..., decorrelate=True)`, the default; 8.4.1).
The Sobol design has two dimensions per allele (size score `z`, flip score `u`): 594 dimensions for the 297
alleles of the packaged catalog, sampled at 64 points. Its low-order projections are far from independent at that
size, so each allele's column is permuted over the members by an independent permutation (named stream
`"effects"`, sub-stream 1): every allele keeps exactly its stratified Sobol scores (a Latin hypercube whose
strata are the Sobol points), only the pairing between alleles changes. What this provides is assumption 11 of
11.1 (independent effect-size uncertainty): without it the effect sizes of some allele pairs move together across
the ensemble and bias exactly the per-pair summaries the screen reports (`P_syn`, quantiles of `eps`). Measured on
the packaged catalog (43,956 allele pairs, seeds 0, 1, 2, 11; correlation `r` of the `z` scores of two alleles
across the members):

| Members | Design | pairs with abs(r) > 0.5 | largest abs(r) | rms r (independent draws: 1/sqrt(n - 1)) |
|---|---|---|---|---|
| 64 | raw Sobol rows (`decorrelate=False`) | 1273-1286 (2.9%) | 0.88-0.94 | 0.144-0.146 (0.126) |
| 64 | default pairing | 0-2 (0.005% at most) | 0.48-0.55 | 0.125-0.126 |
| 64 | independent normal draws, for comparison | 0-1 | 0.49-0.52 | 0.125-0.126 |
| 32 | raw / default | 2677-2693 (6.1%) / 149-169 (0.36%) | 0.96-0.98 / 0.68-0.70 | 0.207-0.209 / 0.178-0.180 (0.180) |
| 128 | raw / default | 566-575 (1.3%) / 0 | 0.86-0.89 / 0.35-0.37 | 0.099-0.100 / 0.089 (0.089) |

The default pairing is statistically indistinguishable from independent draws in these statistics (at 32 members
independent draws also give 0.35% of the pairs above 0.5), and the flip scores `u` are equally uncorrelated with
the size scores of every allele (rms 1/sqrt(n - 1) within 0.4%; raw: 3.1% of the cross pairs above 0.5).
Price: with the default pairing member `i` does not keep its scores when `n_members` changes (the raw Sobol rows
are extensible); ensembles are therefore not nested. Common random numbers are untouched: within a member an
allele has one `z` and one `u` for all its effects, zygosities and genotypes.

### 6.6 The initial catalog

Reading the tables. Effects are medians: `x0.7` scale, `=0` set, `+0.05` shift; `het ; hom` (a single value is
the screen-zygosity value); `flip 0.3` = `sign_flip_prob`; `<gene>_lof` stands for one allele per listed gene. A dagger marks the
screen allele(s) of the default `core` panel with its zygosity. `ev` = evidence grade (A-D) from the gene research
sweep; `map` = mapping confidence assigned here. **Every magnitude is an `ASSUMED` prior unless a `CAL` anchor or a
`SNIPPET` fold is named.** Gene -> disease -> inheritance statements are `HPO` unless marked; mechanism statements
are `SNIPPET` (search digest) or `RECALLED` as marked `[S]` / `[R]`. Nothing in these tables was checked against a
full text.

**Glucose sensing**

| Gene | ev | map | Alleles and effects | Mechanism (one line) | Provenance of the biology |
|---|---|---|---|---|---|
| GCK | A | high | `GCK_lof` (het†): `fast.v_GK` x0.70 ; x0.05 `CAL:G01`. `GCK_gof` (het): `fast.K_GK` x0.60 ; x0.45. `GCK_common` (hom): `fast.v_GK` x0.99 ; x0.98 `CAL:G30` | glucose sensor; heterozygous loss is a regulated set-point shift | HPO: MODY2 AD, PNDM AR, hyperinsulinism AD; stable fasting 5.4-8.3 mM [S] |
| G6PC2 | B | high | `G6PC2_lof` (hom†): `fast.phi_G6PC2` x0.5 ; =0. `G6PC2_raising` (hom): x1.04 ; x1.08, flip 0.3 | futile cycle opposing glucokinase sets the secretion threshold | knockout mice about -15% fasting glucose [S]; allele labelling inconsistent [S] |
| SLC2A2 | B | medium (mouse), low (human) | `SLC2A2_lof` (hom†): `fast.V_glut` x0.5 ; x0.05 | glucose entry; the model predicts no heterozygous effect | HPO: Fanconi-Bickel AR; human beta cells use GLUT1/3 [R] |
| SLC2A1 | D | low | `SLC2A1_lof` (het): `fast.V_glut` x0.5 | main human beta-cell transporter | HPO (no diabetes feature) |
| HK1 | A/B | medium | `HK1_derep` (het†): `fast.v_HK` =0.15 ; =0.30 | disallowed low-Km hexokinase switched on: secretion at low glucose | non-coding variants in congenital hyperinsulinism [S] |

**Mitochondria and metabolic coupling**

| Gene | ev | map | Alleles and effects | Mechanism | Provenance |
|---|---|---|---|---|---|
| MT-TL1 | A | medium | `MTTL1_3243_h30` (heteroplasmy 0.3, "het"†): `fast.mt` x0.76 ; `_h60` ("hom"): x0.52 (rule 1 - 0.8 h) | OXPHOS deficit lowers the ATP signal | HPO: MIDD/MELAS, maternal; onset about 32 y [S] |
| MT-TK, MT-TE | B | low | lof heteroplasmy 0.3 / 0.6: `fast.mt` x0.8 ; x0.6 | as MT-TL1 | HPO |
| POLG | B | low | `POLG_lof`: `fast.mt` x0.95 ; x0.6 | mtDNA depletion | HPO (no explicit diabetes tag) |
| TFB1M | C | low | `TFB1M_risk` (hom†): `fast.mt` x0.985 ; x0.97 `CAL:G30` | lower mitochondrial translation | [R] |
| UCP2 | C | low | `UCP2_lof` (het): `fast.mt` x1.08, flip 0.2. `UCP2_risk` (hom): x0.99 ; x0.98 | uncoupling lowers ATP yield | HPO polygenic; hyperinsulinism link [R] |
| NNT | C/D | low | `NNT_lof` (hom): `slow.aox` x0.97 ; x0.85 | mitochondrial NADPH for peroxide removal | HPO; mouse strain deletion [R] |
| SLC19A2 | A | low | `SLC19A2_lof` (hom): `fast.mt` x0.97 ; x0.6 | thiamine-dependent oxidative metabolism | HPO: TRMA AR, diabetes 7/7 |
| GLUD1 | A | medium | `GLUD1_gof` (het): `fast.amp_gain` x1.5 | glutamate dehydrogenase gain: hyperinsulinism | HPO: HI/HA AD |
| HADH | A | medium | `HADH_lof` (hom): `fast.amp_gain` x1.05 ; x1.4 | loss of GDH inhibition: hyperinsulinism | HPO AR |
| PC, MPC1, MPC2, GPD2, ME1, MDH1, SLC25A12 | C/D | low | `<gene>_lof`: `fast.amp_gain` x0.95 ; x0.8 and `fast.mt` x1 ; x0.95 | anaplerosis / shuttles feeding amplification | HPO for PC, MPC1; rest [R] |
| COQ2, COQ9, NARS2, LARS2, TARS2 | D | low | `<gene>_lof` (hom): `fast.mt` x0.97 ; x0.65 | respiratory chain / mitochondrial translation | HPO |
| PDHA1, MCU, MICU1, SLC8B1, SLC25A4, SLC25A5, ATP5F1A | D | low | `<gene>_red` (het): `fast.mt` x0.9 | single mitochondrial steps lumped into competence | [R]; individual steps need the IOM 2.0 core |

**K(ATP) channel**

| Gene | ev | map | Alleles and effects | Mechanism | Provenance |
|---|---|---|---|---|---|
| KCNJ11 | A | high (direction), medium (size) | `KCNJ11_gof_strong` (het): `fast.f_ATP` x3.2 ; x12 `CAL:G05`. `KCNJ11_gof_mild` (het†): x1.7 ; x3.0. `KCNJ11_lof` (het†, complex KATP): `fast.gbar_KATP` x0.5 ; x0.05. `KCNJ11_E23K` (hom†): `fast.f_ATP` x1.02 ; x1.04 `CAL:G30` | gain: channel stays open, no secretion; loss: tonic depolarisation | HPO: PNDM2, TNDM3, MODY13, HHF2; IC50 shift [S]; about 90% sulfonylurea transfer [S] |
| ABCC8 | A | high / medium | `ABCC8_gof` (het): `fast.f_ATP` x2.2 ; x6. `ABCC8_lof` (het†, complex KATP): `fast.gbar_KATP` x0.5 ; x0.05 | as KCNJ11 (MgADP activation / trafficking) | HPO: PNDM3, TNDM2, MODY12, HHF1 |

**Other ion channels**

| Gene | ev | map | Alleles and effects | Mechanism | Provenance |
|---|---|---|---|---|---|
| KCNK16 | A/B | low | `KCNK16_gof` (het†): `fast.g_Kbg` x3.6 ; x6 (fold `SNIPPET`). `KCNK16_A277E` (hom): x1.05 ; x1.1 | more background K current limits depolarisation | L114P MODY [S]. Effect is weak at the default `g_Kbg` `RUN-V`: the allele caps the active fraction at 0.87 (het) / 0.79 (hom) and lowers secretion at 11 mM by 14% / 22% (human), but fasting glucose stays 5.00 mM and M11 2.27 vs 2.23: the MODY phenotype is NOT reproduced (a larger fold on the small default conductance, or an effect on the threshold, would be needed; left to calibration) |
| KCNQ1 | B/C | unknown | `KCNQ1_risk` (hom†): `slow.rep` x0.985 ; x0.97 (imprinted CDKN1C route), flip 0.3. `KCNQ1_lof` (het): `fast.g_Kv` x0.9, flip 0.3 | locus acts mainly on mass via CDKN1C; channel role doubtful | [S] / [R] |
| KCNH6 | B | low | `KCNH6_lof` (het): `fast.g_Kv` x0.85, `fast.prime` x0.9 | early hypersecretion then failure | pedigree + mice [S] |
| KCNB1, KCNB2, KCNH2, KCNMA1 | D | low | `<gene>_lof` (het): `fast.g_Kv` x0.9 | repolarising K current | [R] |
| KCNJ15, KCNK3 | D | low | `<gene>_risk` (hom): `fast.g_Kbg` x1.05 | background K | HPO polygenic / [R] |
| CACNA1D | B/C | medium | `CACNA1D_lof` (het†): `fast.g_Ca` x0.85 ; x0.6. `CACNA1D_gof` (het): x1.2 | L-type Ca entry for exocytosis | HPO (non-diabetes syndromes); beta role [R] |
| CACNA1C | B/C | medium | `CACNA1C_gof` (het): `fast.g_Ca` x1.3. `CACNA1C_lof` (het): x0.85 | Timothy syndrome hypoglycaemia | HPO |
| CACNA1A, CACNA1H, CACNA1E, CACNB2, CACNA2D1 | D | low | `<gene>_lof` (het): `fast.g_Ca` x0.95 | other Ca-channel subunits (human P/Q, T; R-type) | [R]; proper mapping needs the human core |

**Ca handling**

| Gene | ev | map | Alleles and effects | Mechanism | Provenance |
|---|---|---|---|---|---|
| ATP2A2 | B | medium | `ATP2A2_lof` (het†): `fast.serca` x0.6 ; x0.15 | lower ER Ca impairs folding (ER loop) | HPO: Darier (skin); beta role [R] |
| ATP2A3, THADA | D, C | low | `<gene>_risk` (hom): `fast.serca` x0.98 ; x0.96 | ER Ca uptake | [R] |
| RYR2 | C/D | low | `RYR2_leak` (het†): `fast.leak` x1.3 ; x1.8 | leaky release channel depletes ER Ca | HPO: CPVT; beta role [R] |
| ITPR1, ITPR3, ORMDL3, SEC61A1 | D-C | low | `<gene>_leak` (het): `fast.leak` x1.1 (SEC61A1 also `slow.f_ins` x0.9) | ER Ca release / leak | [R]; HPO for SEC61A1 (no diabetes tag) |

**Exocytosis, granule content, processing**

| Gene | ev | map | Alleles and effects | Mechanism | Provenance |
|---|---|---|---|---|---|
| STX1A | C | medium | `STX1A_red` (het†): `fast.exo` x0.8 ; x0.5 | SNARE fusion machinery | reduced in T2D islets [S] |
| SNAP25, VAMP2 | C, D | medium | `<gene>_red` (het): `fast.exo` x0.8 | SNARE | HPO (neurological) |
| UNC13B, UNC13A, STXBP1, RIMS2 | C-D | medium | `UNC13B_red` (het†) and `<gene>_red`: `fast.prime` x0.8 ; x0.4 | granule priming | [R] |
| SYT7, SYT9 | C | low | `SYT7_lof` (het†): `fast.ca_sens` x0.85 ; x0.6 | Ca sensor of fusion. Phenotypically near-silent in Tier R `RUN-S` | [R] |
| RAB3A, RAB27A, SYTL4, RPH3AL, KIF5B, MYO5A, SOX4 | D | low | `<gene>_red` (het): `fast.exo` x0.9 | granule trafficking / supply | [R] |
| PCSK1 | A/B | medium | `PCSK1_lof` (het†): `fast.proc` x0.9 ; x0.3 | proinsulin conversion | HPO: PC1/3 deficiency AR |
| PCSK2, CPE | C, B | low | `PCSK2_lof`: `fast.proc` x0.95 ; x0.7. `CPE_lof`: `fast.proc` x0.95 ; x0.5 and `slow.export` x1 ; x0.8 | processing and sorting | HPO for CPE |
| PAM | B | medium | `PAM_risk` (hom†): `fast.q_ins` x0.91 ; x0.82 | lower insulin content (-17.6% on knockdown [S]) | coding risk alleles [S] |
| RREB1, STARD10 | B | medium, low | `RREB1_risk` (hom†): `fast.q_ins` x0.95 ; x0.9. `STARD10_risk` (hom†): `fast.q_ins` x0.975 ; x0.95, `fast.proc` x1 ; x0.97 | insulin content / granule biogenesis | [S] |
| CHGA, CHGB, SCG2 | D | low | `<gene>_red` (het): `fast.q_ins` x0.9 | granule matrix | [R] |
| SLC30A8 | A/B | unknown | `SLC30A8_lof` (het†, protective): `fast.q_ins` x1.10 ; x1.20, flip 0.4. `SLC30A8_R325W` (hom): x0.995 ; x0.99, flip 0.4 | granule zinc; truncating variants protective, mechanism unknown | 65% lower T2D risk in carriers [S] |
| TCF7L2 | B/C | low | `TCF7L2_risk` (hom†): `fast.a_inc` x0.92 ; x0.85, `fast.proc` x0.975 ; x0.95, `fast.exo` x0.985 ; x0.97 `CAL:G30` | incretin response, processing, secretion | odds ratio about 1.41 per allele [S] |
| ZMIZ1 | B | low | `ZMIZ1_risk` (hom†): `fast.exo` x0.975 ; x0.95 | exocytosis | [S] |
| RBMS1, CAMK1D, C2CD4A, C2CD4B, ARAP1, DGKB, PROX1, FADS1, CRY2, MADD, ANKH, HHEX, IGF2BP2 | C | unknown | `<gene>_risk` (hom): `fast.exo` x0.99 ; x0.98, flip 0.3 | generic secretion modifier; target parameter not known | [R] / [S]; extended panel only |

**Insulin gene and translation fidelity**

| Gene | ev | map | Alleles and effects | Mechanism | Provenance |
|---|---|---|---|---|---|
| INS | A | medium | `INS_misfold` (het; singles and rescue pairs only): `slow.m_frac` =0.5 ; =1.0 (mouse Ins2: =0.25 ; =0.5) `CAL:G09,G11`. `INS_null` (het†): `slow.f_ins` x0.75 ; x0.02 | dominant misfolding poisons folding of normal proinsulin; null lowers output | HPO: PNDM4, MODY10; Akita [S] |
| CDKAL1 | B/C | low | `CDKAL1_risk` (hom†): `slow.f_mis` x1.07 ; x1.15, `slow.f_ins` x1 ; x0.95 `CAL:G30` | tRNA-Lys modification: proinsulin mistranslation | [S] |
| TRMT10A | A | low | `TRMT10A_lof` (het†): `slow.f_mis` x1.1 ; x1.5, `slow.f_ins` x1 ; x0.8 | tRNA hypomodification | HPO AR (diabetes 3/3) |
| EEF1A2, EIF2A, EIF2S3 | D, D, A | low | `<gene>_red`: `slow.f_ins` x0.9 (EIF2S3 hemizygous: x0.7 and `slow.K_att` x1.5) | translation capacity | HPO (MEHMO for EIF2S3) |

**ER folding and UPR** (the PERK arm - EIF2AK3, EIF2S1, EIF2B1, PPP1R15B - is quarantined until G12 passes, 9.6)

| Gene | ev | map | Alleles and effects | Mechanism | Provenance |
|---|---|---|---|---|---|
| EIF2AK3 | A | low | `EIF2AK3_lof` (het†): `slow.perk` x0.81 ; x0.02, and hom only `init.B0` x1 ; x0.2 `CALIBRATED: G12 human analogue` (developmental component, tagged `developmental`, `ASSUMED` size) | no attenuation, no ATF4 arm, replication defect; biallelic loss also prevents the neonatal expansion of cell number, which the model does not simulate and therefore takes as a start value | HPO: Wolcott-Rallison AR, reduced beta cells. Without the `init.B0` term the model gives only a slow replicative decline (number 0.83 / 0.70 / 0.49 / 0.27 at 5 / 10 / 20 / 39 y, fasting 5.2 -> 5.9 mM, no event at S = 1); with both terms: fasting 6.5 mM at 1 y, 9.4 mM at 5 y, `dx7` at 2.6 y, `dx11` at 7.0 y, number 0.19 -> 0.04 in 10 y `RUN-V`. **Caveat**: the start value alone (80% fewer cells, no PERK lesion) is diabetic sooner (9.5 mM at 1 y, `dx7` at 0.2 y, B.4), and a start value of 0.3 alone regrows (0.31 -> 0.56 in 39 y). The PERK lesion itself raises the insulin yield per cell (no attenuation) and so delays the hyperglycaemia of the small start value while blocking regrowth: its acute effect on secretion has the opposite sign to the phenotype. With the lesion, start value x0.3 gives `dx7` at 16 y, x0.5 at 31 y |
| EIF2S1 | A/B | low | `EIF2S1_S51A` (het, engineered): `slow.K_att` x2 ; x50 | eIF2a cannot be phosphorylated | mouse knock-in fails on high-fat diet [S] |
| EIF2B1 | A/B | low | `EIF2B1_dn` (het): `slow.K_att` x3 | eIF2B insensitive to eIF2a-P | de novo PNDM [S] |
| PPP1R15B | A | low | `PPP1R15B_lof` (het†): `slow.K_att` x0.85 ; x0.3 | constitutive phosphatase lost: over-attenuation | HPO AR |
| DNAJC3 | A | medium | `DNAJC3_lof` (het†): `slow.fold` x0.9 ; x0.6, `slow.erad` x1 ; x0.8 | ER co-chaperone | HPO AR (diabetes 5/5) |
| HSPA5 | B | medium | `HSPA5_red` (het†): `slow.bip` x0.7 | master ER chaperone | [R] |
| ATF6 | B | medium | `ATF6_lof` (het†): `slow.atf6` x0.7 ; x0.1 | adaptive chaperone induction (and part of CHOP drive) | HPO: achromatopsia; beta role inferred |
| ERN1 | B | low | `ERN1_hyper` (het†): `slow.ire1` x1.5. `ERN1_red` (het): x0.6 | IRE1: adaptive XBP1 vs RIDD / JNK | [R] |
| XBP1 | C | medium | `XBP1_red` (het†): `slow.xbp1` x0.7 ; x0.2 | adaptive induction. Near-silent at share 0.10 `RUN-S` | HPO polygenic |
| DDIT3 | A (mechanism) | high | `DDIT3_null` (hom†): `slow.chop` x0.5 ; =0 | CHOP: terminal UPR; lowers SERCA and replication | deletion delays Akita diabetes [S] |
| WFS1 | A | medium | `WFS1_lof` (het†): `slow.wfs1` x0.5, `fast.leak` x1.4 ; hom `slow.wfs1` =0, `fast.leak` x5.0 `CALIBRATED: G13 human (was x2.5)`, `slow.calp` x2. `WFS1_common` (hom): `fast.leak` x1.015 ; x1.03 | ATF6 disinhibition, ER Ca leak, calpain | HPO: Wolfram AR (diabetes 20/20); mechanisms [S]. Leak x2.5 / x4 / x5 gives `dx7` at S = 1 never (number 0.83 at 39 y, M11 1.27) / 30.5 y / 14.5 y (human) `RUN-V`; x5 leaves the mouse profile non-diabetic for 1 y (6.2 mM, number 0.78). In the human profile the `calp` effect is inert (see 4.3.4 note on `c_tox`) and ATF6 disinhibition is net protective through chaperone induction: the whole phenotype comes from the leak |
| CISD2 | A | low | `CISD2_lof` (het†): `slow.calp` x1.2, `slow.q_mph` x0.9 ; hom `slow.calp` x2, `slow.q_mph` x0.7, `slow.aut` x0.7 | ER-mitochondria Ca, calpain, autophagy | HPO: Wolfram 2 AR |
| MANF | A/B | low | `MANF_lof` (het†): `slow.fold` x0.9 ; x0.7, `slow.export` x1 ; x0.8 | ER homeostasis factor | HPO AR; knockout cells [S] |
| YIPF5, IER3IP1 | A | medium | `YIPF5_lof` (het†), `IER3IP1_lof`: `slow.export` x0.85 ; x0.3 | proinsulin retained in the ER | HPO AR; mechanism [S] |
| SEL1L, SYVN1 | B, C | medium | `SEL1L_red` (het†): `slow.erad` x0.6 ; x0.2. `SYVN1_red` (het): `slow.erad` x0.7, `slow.atf6` x1.2 | ERAD; HRD1 also degrades ATF6 | [R] |

**Redox, mitophagy, autophagy**

| Gene | ev | map | Alleles and effects | Mechanism | Provenance |
|---|---|---|---|---|---|
| TXNIP | A (mechanism) | high | `TXNIP_null` (hom†): `slow.txnip` x0.5 ; =0 | glucose-induced pro-oxidant, pro-apoptotic node | deletion protects in ob/ob and streptozotocin models [S] |
| NFE2L2 | B | medium | `NFE2L2_red` (het†): `slow.nrf2` x0.5 ; x0.1 | antioxidant induction | HPO (gain syndrome); beta role [R] |
| GPX1, SOD2 | B, C | medium | `GPX1_lof` (het†): `slow.aox` x0.9 ; x0.8. `SOD2_risk` (hom†): x0.95 ; x0.9 | peroxide / superoxide removal | HPO |
| SOD1, CAT, GLRX, TXN2, PRDX3 | C/D | low | `<gene>_red` (het): `slow.aox` x0.95 | redox buffers | low islet antioxidant enzymes [S] |
| CLEC16A | B | medium | `CLEC16A_risk` (hom†): `slow.q_mph` x0.92 ; x0.85 | mitophagy | T1D locus; islet mechanism [S] |
| PINK1, PRKN | C | low | `PINK1_lof` (het†), `PRKN_lof`: `slow.q_mph` x0.9 ; x0.5 | mitophagy | HPO: Parkinson AR; beta role inferred |
| ATG7, ATG5 | B | low | `ATG7_red` (het†): `slow.aut` x0.7, `slow.q_mph` x0.8 ; hom x0.3, x0.5 | autophagy of aggregates and mitochondria | beta-cell knockout [R] |
| SQSTM1 | D | low | `SQSTM1_red` (het): `slow.aut` x0.8 | selective autophagy receptor | [R] |

**Apoptosis (BCL-2 family and execution)**

| Gene | ev | map | Alleles and effects | Mechanism | Provenance |
|---|---|---|---|---|---|
| BCL2L11 (BIM) | A (mechanism) | high (direction) | `BCL2L11_null` (hom†): `slow.bim` x0.5 ; =0 | BH3-only activator downstream of ER, oxidative and cytokine stress | deletion protects islets [S] |
| BBC3 (PUMA) | A (mechanism) | high (direction) | `BBC3_null` (hom†): `slow.puma` x0.5 ; =0 | BH3-only activator | [S] |
| BCL2, BCL2L1, MCL1 | B | medium | `BCL2_red` (het†): `slow.bcl2` x0.7. `BCL2L1_red` (het†): `slow.bclxl` x0.7. `MCL1_red` (het†): `slow.mcl1` x0.7. `BCL2_oe`: `slow.bcl2` x2 | guardians; MCL1 is translation-dependent | [S] / [R] |
| BAX, BAK1 | B | medium | `BAX_null` (hom†): `slow.bax` x0.8 ; x0.5. `BAK1_null`: same | pore-forming effectors | Bax deficiency protective [S] |
| HRK (DP5) | C | low | `HRK_null` (hom): `slow.cyt_sens` x0.9 ; x0.8 | cytokine / JNK-induced BH3-only | [R] |
| CASP3, CASP9, CASP8, TP53 | B, C | low | `<gene>_red` (het): `slow.exec` x0.8 | execution / damage-induced death | [R] |
| XIAP, BIRC5 | C | low | `<gene>_lof` (het): `slow.exec` x1.2 | caspase inhibitors | [R] |

**Cell cycle and mass**

| Gene | ev | map | Alleles and effects | Mechanism | Provenance |
|---|---|---|---|---|---|
| CDKN2A/CDKN2B | B/C | low | `CDKN2A_risk` (hom†): `slow.rep` x0.95 ; x0.9 `CAL:G30` | replicative capacity | 9p21 T2D locus [R] |
| CDK4, CDK6 | A/B, B | medium, low | `CDK4_lof` (het†): `slow.rep` x0.8 ; x0.3 and `init.B0` x1 ; x0.6. `CDK6_lof`: `slow.rep` x0.9 ; x0.5 | G1 kinases | Cdk4-null mice [S] |
| CCND2 | B | medium | `CCND2_red` (het†): `slow.rep` x0.8 ; x0.5. `CCND2_gof` (het): x1.5 | main beta-cell D-cyclin | [S] |
| DYRK1A | A/B | medium | `DYRK1A_het` (het†): `slow.rep` x0.6, `init.B0` x0.8 | haploinsufficiency lowers mass | mice [S] |
| MEN1, CDKN1C | A, B | medium, low | `MEN1_lof` (het†): `slow.rep` x2.0. `CDKN1C_lof` (maternal): `slow.rep` x1.5. `CDKN1C_gain`: x0.8 | brakes on replication | HPO |
| PTEN, TSC1, TSC2, STK11, RB1 | C, D | low | `<gene>_lof` (het): `slow.rep` x1.3 | growth brakes | HPO |

**Transcription factors and identity** (developmental roles are not represented; see the developmental table)

| Gene | ev | map | Alleles and effects | Mechanism | Provenance |
|---|---|---|---|---|---|
| HNF1A | A | low | `HNF1A_lof` (het†): `fast.mt` x0.85, `fast.V_glut` x0.7, `fast.v_GK` x0.9, `slow.f_ins` x0.85, `slow.id_frag` x2.0, `org.G_ren` x0.7. `HNF1A_common` (hom): `fast.mt` x0.995 ; x0.99 | metabolic and transport gene programme; low renal threshold | HPO: MODY3 AD; progressive, 63% by 25 y [S]. With this mapping the model gives 6.4 mM from the start, not a delayed progressive course `RUN-S` |
| HNF4A | A | low | `HNF4A_lof` (het†): `fast.mt` x0.88, `slow.f_ins` x0.85, `slow.id_frag` x1.5 | as HNF1A; neonatal hyperinsulinism not represented | HPO: MODY1 AD |
| HNF1B | A | low | `HNF1B_lof` (het†): `init.B0` x0.6, `slow.f_ins` x0.9 | hypoplasia plus dysfunction | HPO: MODY5 AD |
| PDX1 | A | medium | `PDX1_lof` (het†): `slow.f_ins` x0.8, `fast.v_GK` x0.9, `slow.bim` x1.3, `slow.puma` x1.3, `slow.id_frag` x1.5 ; hom `init.B0` =0 (developmental) | insulin and glucokinase transcription, survival | HPO: MODY4 AD, agenesis AR; Bim/Puma crosses [S] |
| NEUROD1 | A | low | `NEUROD1_lof` (het†): `slow.f_ins` x0.8, `slow.id_frag` x1.3 ; hom `slow.f_ins` x0.2 | insulin transcription | HPO: MODY6 AD, PNDM AR |
| NKX6-1 | B | medium | `NKX61_red` (het†): `slow.id_frag` x2.0 | maintains beta identity | [R] |
| FOXO1 | B | low | `FOXO1_red` (het†): `slow.id_frag` x1.3, `slow.f_ins` x1.1, `slow.rep` x1.2 ; hom `slow.id_frag` x2.0 ; flip 0.3 | loss favours dedifferentiation under stress but relieves Pdx1 repression | [S] / [R] (opposing effects) |
| GLIS3 | A | medium | `GLIS3_risk` (hom†): `slow.bim` x1.07 ; x1.15, `slow.cyt_sens` x1.15 ; x1.3, `slow.f_ins` x0.975 ; x0.95. `GLIS3_lof` (hom): `init.B0` x0.5, `slow.bim` x1.5, `slow.f_ins` x0.6 | shared T1D/T2D fragility (BIM splicing, insulin transcription) | HPO: neonatal diabetes AR; [S] |
| RFX6 | A | low | `RFX6_het` (het†): `fast.a_inc` x0.8, `slow.f_ins` x0.9 ; hom `init.B0` x0.2 | incretin and insulin programme | HPO: Mitchell-Riley AR; low-penetrance MODY [S] |
| MAFA, FOXA2, FOXA1 | A/B, C, D | low | `MAFA_red` (het): `slow.f_ins` x0.8, `fast.exo` x0.9. `FOXA2_red`, `FOXA1_red` (het): `slow.f_ins` x0.9, `slow.id_frag` x1.2 | maturation programme | HPO for MAFA (S64F itself not represented) |
| NKX2-2, ISL1, INSM1, RFX3, PAX6, ONECUT1, MYT1, PCBD1 | A-D | low | `<gene>_red` (het): `slow.id_frag` x1.2 (PCBD1 hom: `fast.mt` x0.95, `slow.f_ins` x0.95) | identity maintenance | HPO where syndromic |
| PAX4 | C (refuted as MODY [S]) | unknown | `PAX4_var` (het): `slow.id_frag` x1.1, flip 0.3 ; treated as grade D for panels | disputed | HPO lists MODY9; ClinGen refutes [S] |

**Incretin and GPCR signalling**

| Gene | ev | map | Alleles and effects | Mechanism | Provenance |
|---|---|---|---|---|---|
| GLP1R, GIPR | B | low | `GLP1R_risk` (hom†), `GIPR_risk` (hom†): `fast.a_inc` x0.95 ; x0.9. `GLP1R_lof` (het): x0.7 | incretin amplification (fed state only) | [R] / [S] |
| ADCY5 | B | low | `ADCY5_risk` (hom†): `fast.a_inc` x0.95 ; x0.9, `fast.amp_gain` x0.985 ; x0.97 | cAMP generation | HPO polygenic; islet effector [S] |
| MTNR1B, ADRA2A | B, C | low | `MTNR1B_risk` (hom†), `ADRA2A_risk` (hom†): `fast.gi_tone` +0.025 ; +0.05 | Gi tone lowers cAMP-dependent amplification | risk allele raises islet expression [S] / [R] |
| GNAS, RAPGEF4, PRKACA, PDE3B, FFAR1, GPR119 | D | low | `<gene>_red` (het): `fast.a_inc` x0.9 (PDE3B loss: x1.1; FFAR1, GPR119: `fast.amp_gain` x0.95) | cAMP pathway / lipid amplification | [R] |

**Insulin signalling inside the beta cell** (peripheral action goes to `env.S_mult`)

| Gene | ev | map | Alleles and effects | Mechanism | Provenance |
|---|---|---|---|---|---|
| IRS2 | B | low | `IRS2_red` (het†): `slow.rep` x0.8, `slow.bclxl` x0.9 ; hom `slow.rep` x0.5, `slow.bclxl` x0.7, `slow.id_frag` x1.3, `slow.f_ins` x0.9, `env.S_mult` x1.5 | survival and mass; mouse knockout fails to compensate | [S] |
| IRS1, INSR, AKT2, PIK3R1 | C, B, B, C | medium (S), low (beta) | `IRS1_risk` (hom): `env.S_mult` x1.03. `INSR_lof`: `env.S_mult` x1.5 ; x8, `slow.bclxl` x1 ; x0.9. `AKT2_lof` (het): `env.S_mult` x2. `PIK3R1_lof` (het): `env.S_mult` x2 | mostly peripheral insulin action | HPO |

**Immune interface inside the beta cell** (expressed only when `E > 0`)

| Gene | ev | map | Alleles and effects | Mechanism | Provenance |
|---|---|---|---|---|---|
| PTPN2, TNFAIP3, BACH2, IFIH1 | B | low | `PTPN2_risk` (hom†): `slow.cyt_sens` x1.15 ; x1.3. `TNFAIP3_risk` (hom†): x1.15 ; x1.3. `BACH2_risk` (hom†), `IFIH1_risk` (hom†): x1.1 ; x1.2. `IFIH1_lof` (het, protective): x0.8 | brakes on cytokine / interferon-induced death | T1D loci; knockdown raises cytokine apoptosis [S] |
| TYK2 | B | low | `TYK2_red` (hom†, protective): `slow.vis` x0.85 ; x0.7 | interferon -> MHC class I visibility | [S] |
| HLA-A, HLA-B, HLA-C, B2M, NLRC5, CIITA | B | low | `<gene>_risk` (hom): `slow.vis` x1.15 ; x1.3. `NLRC5_lof`, `B2M_lof`: `slow.vis` x0.6 | antigen presentation by the beta cell | [S] |
| STAT1, JAK1, JAK2, IFNAR1, IFNGR1, SOCS1, NFKB1, FAS, TNFRSF1A, IL1R1, CXCL10, CTSH, GSDMB, ERBB3 | C | low to unknown | `<gene>_lof` (het): `slow.cyt_sens` x0.8 (SOCS1 loss: x1.5; CTSH, GSDMB, ERBB3 risk: x1.05, flip 0.3) | cytokine signal transduction | HPO for immune syndromes; beta role [R] |

**Amyloid** (needs `slow.iapp_on = 1`; excluded from default panels)

| Gene | ev | map | Alleles and effects | Mechanism | Provenance |
|---|---|---|---|---|---|
| IAPP | B/C | low | `IAPP_S20G` (het): `slow.iapp` x2 ; x4 | amyloidogenic oligomers (human only) | [R] |

**Out-of-cell genes (may only target `env.*`)**

| Gene | ev | Alleles and effects | Why out of cell |
|---|---|---|---|
| TBC1D4 | B | `TBC1D4_lof`: `env.S_mult` x1.1 ; x2.5 | muscle glucose uptake (2-h glucose +3.8 mM in homozygotes [S]) |
| PPARG, LMNA, PLIN1, AGPAT2, BSCL2, ZMPSTE24, PPP1R3A, CIDEC | B/C | `<gene>_lof` (het or hom as inherited): `env.S_mult` x3, `env.FFA_add` +0.3 | lipodystrophy / peripheral resistance with lipid spill-over |
| ALMS1, BBS1 | C | `<gene>_lof` (hom): `env.S_mult` x3 | ciliopathy with severe insulin resistance |
| FOXP3, AIRE, LRBA, CTLA4, STAT3 (gain), STAT5B, ITCH | A-B | monogenic autoimmunity: `env.E_add` +0.4 | immune tolerance; act in immune cells |
| PTPN22, IL2RA | C | `<gene>_risk` (hom): `env.E_add` +0.05 | T-cell activation thresholds |

**Developmental genes (may only target `init.B0`; tagged `developmental`; never in mechanism claims)**

| Genes | `init.B0` (het ; hom) | Note |
|---|---|---|
| PTF1A, NEUROG3, ZNF808, MNX1 | x1 ; =0.02-0.1 | agenesis / loss of endocrine lineage (HPO, AR) |
| GATA6, GATA4, CNOT1 | x0.3, x0.8, x0.3 ; - | dosage-sensitive pancreas formation (de novo dominant) |
| NKX2-2, GLIS3, RFX6, PDX1, NEUROD1 (biallelic) | - ; x0.02-0.5 | also listed above for their adult handles |
| CEL, CFTR, KDM6A, KMT2D, MAFB, ARX | x0.8-0.9 | exocrine or epigenetic contribution to endocrine mass; mechanism not modelled |

**Excluded in v1 (no mechanistic handle), with the reason**

| Genes | Reason |
|---|---|
| GCKR, ALDOB, PGM1, PMM2 | act in liver / glycosylation; no hepatic module |
| SLC16A1 | needs a pyruvate / exercise input |
| ABCC9, GCGR, CASR, SSTR2 | not beta-cell intrinsic (smooth muscle, alpha cell, paracrine) |
| TRPM2, TRPM4, TRPM5 | no non-selective cation current in Tier R |
| KCNN2, KCNN3, KCNN4, ATP2B1-4, SLC8A1, STIM1, ORAI1, TRPC1, PFKM, PFKL, PFKP | handle exists only in Tier F (K(Ca), PMCA, store-operated current, PFK); they shape oscillations, which Tier R does not carry |
| SCN3A, SCN8A, SCN9A, SCN1B, GABRA2 and Cl- transporters | human-specific currents; need the Riz 2014 core (stage 7) |
| PLAGL1, HYMAI, ZFP57 | time-windowed neonatal expression defect; no developmental clock |
| MAFA S64F, HNF4A neonatal hyperinsulinism, AKT2 / INSR gain of function | sex-dimorphic or developmental or insulin-action phenotypes outside the model |
| KLF11, BLK, APPL1 | reported as refuted or doubtful monogenic diabetes genes `SNIPPET` (ClinGen digest); kept in the catalog file with `evidence_grade: D` and no effects |
| SLC29A3, DUT | cause of beta-cell loss unknown |
| HFE, SLC40A1, CP | no iron module |
| SIRT1 | direction debated |
| INS VNTR | acts through thymic expression (out of cell, mechanism not a pressure level) |

Dual genes (monogenic + common allele: GCK, KCNJ11, HNF1A, WFS1, GLIS3, SLC30A8, G6PC2, KCNK16) carry both alleles in
one entry so that polygenic-background x monogenic combinations can be enumerated.

### 6.7 Panels (`data/genes/panels.yaml`)
- `core`: the 79 dagger alleles above (77 genes). Fully penetrant monogenic states (`GCK_lof` hom, `KCNJ11_gof_strong`,
  `INS_misfold`, biallelic WFS1 ...) are in panel `anchors`: run as singles for calibration and as partners in
  *rescue* pairs only.
- `extended`: every allele with evidence grade A-C, `acts_in: beta_cell`, enabled module, not quarantined.
- `environment`: pseudo-loci `OB`, `IMM` levels, `PX50`.
- `controls`: 5 sham alleles (all multipliers 1) and 5 decoy alleles mapped to `num.decoy_1..5` (registered parameters
  that no equation reads).

---------------------------------------------------------------------------------------------------------------------

## 7. Combinatorial screen

### 7.1 Search space
Loci = screen alleles of a panel at their screen zygosity; alleles of one gene are mutually exclusive. `core`:
79 singles, 3078 pairs, about 79,000 triples `DERIVED`. A locus is `tolerated` in a member if its single run has no
`dx11` at `STD`; synergy searches use tolerated loci only. Environments are pseudo-loci scored with the same formulas.

### 7.2 One evaluation = `engine/evaluate.py: evaluate`
For one composed parameter row: (1) ladder `DEM` (12 trajectories; level `log2 S = 1` is scenario `STD`, level 0 is
`REF`); (2) 4 bisection rounds for each of `M7`, `M11` (8 trajectories); (3) for singles and for genotypes with an
immune-interface or apoptosis locus: ladder `IMM` (7 trajectories). 20-27 trajectories of 40 years. All rows of a
chunk are batched together per stage.

### 7.3 Stages
1. **Stage N (nominal)**: all singles and all pairs at median background and median effects; the parameter-space
   map (7.4).
2. **Stage E (ensemble)**: all singles; pairs with `|eps_M| > 0.1` on either margin in stage N, or synthetic at
   `STD`, or listed in `interactions.yaml`; plus a uniform random 10% of the remaining pairs (false-negative control,
   reported).
3. **Triples**: evaluated nominally if (a) a constituent pair is a robust interaction in stage E, or (b) the three
   loci lie in three modules whose module-pair mean `eps_M` exceeds the noise floor, or (c) in a 2% random sample.
   Flagged triples go to stage E. Exhaustive nominal triples of `core` are optional (cost in 7.5).
4. **Order 4 and above**: beam expansion from the 2000 non-failing triples with the lowest `M11`; add one locus,
   keep the 2000 lowest per order, stop at order 6. Report **minimal failing sets** at `STD` (no failing proper subset).
5. No monotonicity pruning anywhere (decision 16).

### 7.4 Parameter-space view (the more defensible deliverable)
Because genes act only through parameters, stage N also computes the pairwise interaction map on all gene-handle
parameters, each at x0.7 and x1.4 (`set` handles at their catalog values). Gene-pair results are then read as
"parameter-pair interaction + mapping", which separates the model's structural predictions from the weakest link
(gene -> parameter magnitudes).

### 7.5 Cost, parallelism, caching
Unit costs **measured** `RUN-V` on this 4-CPU machine with the numpy prototype (5-day steps, 40-year horizon):
17 ms (K = 1) and 33 ms (K = 3) per trajectory in batches of 4000 on an otherwise idle core. A complete nominal
screen of 68 core loci (1 + 68 singles + 2275 pairs = 2344 evaluations, each = 12-level ladder + 4 bisection rounds
for two events = 20 trajectories, no `IMM` ladder, chunks of 293 genotypes, 4 worker processes) took
**306 s wall at K = 1 and 668 s at K = 3**: 0.131 s and 0.285 s wall per evaluation on 4 processes, 0.52 s and 1.13 s
of summed worker time per evaluation. K = 3 costs 2.2x K = 1 per evaluation and changes no conclusion of the
nominal screen (B.5), so **nominal stages use K = 1**.

| Work | Evaluations | 4 processes, K = 1 | 4 processes, K = 3 | Worker time, K = 1 (upper bound for one process) |
|---|---|---|---|---|
| Stage N, `core` singles + pairs | 3,158 | 7 min | 15 min | 27 min |
| Parameter-space map (about 55 handles x 2 levels, pairs) | 6,100 | 13 min | 29 min | 53 min |
| Stage E: 64 members x (79 singles + about 760 pairs) | 53,700 | 2.0 h | 4.3 h | 7.8 h |
| Triples, nominal, exhaustive `core` | 79,079 | 2.9 h | 6.3 h | 11.4 h |
| Triples, nominal, pruned (about 10,000) | 10,000 | 22 min | 48 min | 87 min |

All `DERIVED` from the measured times per evaluation (0.131 s and 0.285 s wall on 4 processes; 0.52 s worker time);
add 35% for evaluations that also run the 7-level `IMM` ladder. The rows above were not themselves run at full
size (the measured run had 2344 evaluations); scaling in the number of evaluations is linear by construction
(independent chunks). A single-process run of the same screen was not timed.

- **Parallelism**: `concurrent.futures.ProcessPoolExecutor(max_workers=os.cpu_count())`; environment variables
  `OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = 1` set before numpy import in workers. Unit of work =
  chunk of up to `num.chunk_rows` = 2000 parameter rows. A chunk is a pure function of (config hash, stage, chunk
  index) and writes one part file atomically (write to `*.tmp`, then rename). Resume skips existing parts. The same
  function runs as `betacell screen run-chunk CONFIG --stage E --index i` for cluster arrays.
- **Deduplication**: rows are keyed by `sha256(MODEL_VERSION, profile, round(log parameter vector, 9 decimals),
  environment, numerics)`; identical keys are simulated once (KCNJ11 and ABCC8 heterozygous loss compose to the same
  vector).
- **Randomness**: one `numpy.random.SeedSequence(seed)` per run, spawned by name (`"background"`, `"effects"`,
  `"permutation"`, `"sample"`), never by worker index. Results do not depend on worker count or chunk order.
- **Storage**: Parquet via `pyarrow` if importable, else gzip CSV with the same schema, behind `screen/store.py`.

### 7.6 Epistasis
All scores are computed **within an ensemble member on paired draws**, then summarised over members. `wt` = reference
genotype of the same member.

| Name | Formula | Null | Use |
|---|---|---|---|
| `eps_M` (primary) | `M_ab - M_a - M_b + M_wt`, on `M11`; separately on `M7`, `M_imm` | independent multiplicative effects on tolerated demand | headline |
| `eps_F` | `ln F_ab - ln F_a - ln F_b + ln F_wt` at `STD`, each `F` = `max(F_end, 1e-3)`: the functional mass of that genotype at the horizon in absolute units (fraction of the reference adult cell number; `evals.F_end`), floored BEFORE the logarithm. `F_wt` is the wild type's own `F_end` (1.31 at `STD`, K = 1), so `ln F_wt` = 0.27, not 0. The floor is not applied to the ratio `F/F_wt` (8.4.1) | independent hazards (multiplicative survival) | secondary; environment-conditional |
| `eps_min` | `M_ab - min(M_a, M_b)` | same linear pathway | classification |
| `eps_scaled` | `eps_M / abs(M_x - (M_a + M_b - M_wt))`, `M_x = min(M_a, M_b)` if `eps_M > 0` else -1 (lower bracket) | normalised to [-1, 1] | comparison across pairs |
| trigenic `tau_abc` | `M_abc - M_ab - M_ac - M_bc + M_a + M_b + M_c - M_wt` | no third-order term | triples |
| order n | `eps_S = SUM over subsets T of S of (-1)^(size S - size T) M_T` | - | higher order |
| G x E | `eps_M` with the environment as locus b (`M11_ob - M11` shift compared between genotype and wild type) | - | conditionality |

Classes per member, with noise floor `tau`. Definitions: `M_min = min(M_a, M_b)` (the worse single); **sign
epistasis** = an allele whose effect alone (`M_a - M_wt`) and whose effect in the partner background
(`M_ab - M_b`) have opposite signs, both beyond `tau`, for either allele of the pair. Sign epistasis implies
`abs(eps_M) > 2 tau`, and with `eps_M < 0` the flipping allele is always protective alone and harmful in the
background (with `eps_M > 0` harmful alone, protective in the background). **The decision table is exclusive and
exhaustive** for a pair whose four margins are uncensored (8.4.1 records what it replaces):

| `eps_M` | sign epistasis | `M_ab` against the worse single | Class | Reading | Ranked table (7.9) |
|---|---|---|---|---|---|
| `< -tau` | yes | any | `sign_harmful` | a protective allele turns harmful in the partner background | 2 |
| `< -tau` | no | `M_ab < M_min - tau` | `synergistic` | the pair is worse than its worse single | 2 |
| `< -tau` | no | `M_ab >= M_min - tau` | `diminishing` | negative epistasis without added harm: two protective or set-point alleles under one ceiling, or one allele masking the other | none |
| `-tau <= eps_M <= tau` | (cannot occur) | any | `additive` | | none |
| `> tau` | yes | any | `sign_protective` | a harmful allele turns protective in the partner background | 3 |
| `> tau` | no | `M_ab > M_min + tau` | `suppressive` | the pair is better than its worse single | 3 |
| `> tau` | no | `M_ab <= M_min + tau` | `buffering` | positive epistasis without rescue (same pathway: the pair equals its worse single) | 3 |

Sign epistasis takes precedence in both directions because it is the qualitatively strongest statement the
screen can make about a pair and the one most relevant to the goal: an allele scored protective alone is not
protective in that background. Such a pair is never reported as `synergistic` or `diminishing`; the column
`sign_epistasis` repeats the flag, `eps_min` (`M_ab - M_min`) keeps the information whether the pair is also
below its worse single, and `summary.P_sign_harmful` gives the share of members in which the pair is
`sign_harmful` even where another class is the modal one. Sets of order 3 and more use the same table without
the two sign rows (`M_min` = the lowest margin among the proper subsets, `tau` scaled by `2^(n-2)`). Further
values of the `class` column are not interaction classes: `dose_response` (below), `censored` (a censored term
leaves the class undecided; it is kept where the inequality settles it: a pair censored at the lower bracket
with exact singles stays `synergistic` or `sign_harmful`, one censored at the upper bracket stays `suppressive`
or `sign_protective`; what the inequality settles is the table the pair belongs to - a censored `synergistic`
pair whose partner single lies within `tau` of the bracket could be `sign_harmful` in truth, and likewise at the
upper bracket), `incomplete` (a subset was not evaluated), `invalid`.
Table 2 of 7.9 ("mechanistic synergies") lists the classes `synergistic` and `sign_harmful`, never
`diminishing`. `CALIBRATED: screen run` - with the earlier rule (`eps_M < -tau` alone) 30 of the 38 nominal
core pairs below -0.25 were pairs of protective or set-point alleles (BIM-null x PUMA-null, TXNIP-null x BAX-null,
GCK het x BIM-null ...) whose pair margin simply equals the better single; only 8 were worse than the worse single
(`RUN-V`, pre-validation law; final counts in Appendix B.5). Separately, **synthetic failure at environment S**: both singles have no `dx11` at `STD`, the
pair has, regardless of `eps_M`.

Why `eps_F` is not the headline: in a threshold system two nearly additive margin losses can push a pair across the
tipping point at a fixed environment; on log mass this looked like interactions of -4.7 for pairs whose `eps_M` was
-0.13 `RUN-P`. That is an interaction with the chosen environment, not between the mechanisms. The report keeps
*mechanistic epistasis* (robust non-zero `eps_M`) and *synthetic failure at environment* apart.

Noise floor: the model is deterministic, so `tau` = numerical resolution: bisection 0.03 and step-size effect up to
0.02, times four terms -> `tau = 0.15`; plus a relevance floor `0.25` for calling anything robust `DERIVED`/`ASSUMED`.
A censored term makes `eps` an inequality: such members are counted and excluded from quantiles.

Same-parameter pairs (6.4) are scored against the parameter's own dose-response curve and labelled `dose_response`,
never as epistasis. Deviation from that curve beyond `tau` is a bug.

Illustration `RUN-S` (pre-validation defaults; the screen at the defaults of this document is in Appendix B.5)
(human, K = 1, nominal, 9 sub-clinical handle changes, 36 pairs, on `M11`): 23 pairs within
+-0.1; antioxidant x0.7 with mitophagy x0.5: -1.69 (two buffers of the redox-mitochondria loop); misfolding x2 with
folding x0.7 or SERCA x0.6: -0.34 (ER loop); CHOP null with misfolding x2: +0.22 (suppression). These show the
machinery, not biology.

### 7.7 Ensembles and robustness (`screen/ensemble.py`)
1. **Background ("virtual individuals")**: every registry parameter with `ensemble: true` (all `ASSUMED` / `CAL` /
   `RECALLED` physiological constants not pinned by a passing hard test) gets a lognormal prior with GSD by tag:
   `SRC-FILE` 1.15, `SNIPPET` 1.3, `RECALLED` 1.5, `ASSUMED` / `CAL` 1.5 (registry may override). Candidates from a
   scrambled Sobol design are passed through `calibrate_reference` and **accepted only if** the wild type passes the
   wild-type hard tests (F02 or F03, F11, F15 or F16, O01, O02, O03, S05, S10) and `1.5 < M11_wt < 4`. Target
   `N_bg = 64` accepted members.
2. **Effect sizes**: 6.5, drawn jointly.
3. **Per genotype / pair**: median and 5-95% of each margin and of `eps`; `P_fail` = fraction of members with `dx11`
   at `STD`; `P_syn = P(eps_M < -0.25)`; `P_res = P(eps_M > 0.25)`; class frequencies; number of censored members.
4. **Robust call**: `P_syn >= 0.8` (or `P_res >= 0.8`), same class by `eps_min` in at least 80% of members, censored
   in at most 20% of members.
5. **Sensitivity without extra runs**: partial rank correlation of each outcome with each sampled constant; every
   hit lists the three constants with the largest |PRCC| on `eps_M` and gets flag `single_assumption` if splitting the
   members at the median of one `ASSUMED` constant flips the call. Before the first screen: Morris screening
   (r = 20 trajectories) over all ensemble constants on `M11_wt` and three anchor genotypes, then
   `scipy.stats.sobol_indices` on the top 15.

Artefact guards (a combination must not "fail" for numerical or range reasons):
- flags `clipped`, `extrapolated` (6.4); state invariants every step (`0 <= Id <= 1`, `C >= 0`, `0 <= Mh <= 1`,
  `U`, `X` finite and below 1e3, `PF` in [0, 1], `G` in [0.3, 80] mM): a violated invariant marks the trajectory
  `invalid` and it is never scored;
- **counterfactual clamps** on hits: rerun with hazard clamped to `h0`, `Id` clamped to 1, `C` clamped to 1, `gamma`
  clamped to the wild-type path; the clamp that restores the margin names the mechanism;
- **numerical confirmation** on hits: half step, K = 7, two more bisection rounds; the call must not change;
- **controls** in every screen: sham alleles must give `eps = 0` exactly; decoys must never appear; **mapping
  permutation**: gene labels permuted across effect lists within module 200 times, the rate at which random pairs
  become robust synergies is printed as the empirical false-discovery baseline;
- **common-variant scale guard**: G30 / G31 (9.4); the screen refuses to run with a common allele that fails alone;
- **over-coupling banner**: if more than 5% of common-variant pairs have robust `eps_M`, the report says the model is
  probably over-coupled (human genetics finds T2D risk close to additive on the liability scale `RECALLED`).

### 7.8 Confirmation of hits
Top hits (default 50 per table): K = 7, half step, clamps, and a Tier F audit.

**Numerical confirmation is part of every screen run** (`screen/runner.py`, internal stage `C`; 8.4.1). After
the tables are written, the first `top_hits` rows of each of the three candidate tables (7.9) are evaluated
again in the nominal individual, each with all its subsets (wild type, singles, ...), at the confirmation
numerics: step `confirm_dt_factor` x the run's step (0.5 x 5 d = **2.5 d**), `K_confirm` = 7 classes,
`confirm_extra_rounds` = 2 more bisection rounds (6; margin resolution 0.008). The `confirmation` table (7.9)
holds, per hit, the screen's and the confirmation's `M_set`, `eps_M`, class, synthetic flag and the event times
`t_dx7`, `t_dx11` at `STD`, with `confirmed` = the hit is still what its table says (a synthetic failure; a
class of table 2; a class of table 3) and `same_class`. "The call must not change" (7.7) is `confirmed`; a hit
with `confirmed = False` must not be reported as a hit. Reading of an unconfirmed hit: if the screen's own
nominal columns (`class`, `synthetic`) do say what the table says, the hit is a numerical artefact of the
screen's step or class count; if they do not either, the call holds across the ensemble but not in the nominal
individual (the confirmation is run in the nominal individual only; a confirmation evaluation was measured at
3.0 times a K = 1 screen evaluation in a batch of four genotypes, 120 s against 40 s for the four). Event times
of a reported hit are quoted from the confirmation run (accuracy 0.08 y against the explicit run with the same
class count, 4.7), never from the 5-day screen run (0.15 y); they also differ from the screen's by years where
the class count matters (4.8), which is the reason `K` and `K_confirm` stand next to them. `top_hits = 0`
switches the stage off (the run then has no confirmed hits).
Not yet applied by the screen core: the clamps of 7.7 (available as `simulate(clamps=...)`) and the Tier F audit
(needs `fast/audit.py`, unit U9).

Tier F audit of a hit: the final slow state (`gamma`, `m_ox`,
`s_ER`, store via `r30` scale) is handed to Tier F (glucose staircase 3..13 mM, 80 min per step, last 30 min
averaged; Tier F has no steady state above 13 mM, 4.2); the report shows
Tier R vs Tier F for PF, mean Ca and ER Ca and marks the hit `surrogate_discordant` if a sign check fails.

### 7.9 Output schema (`runs/<run_id>/`)
```
manifest.json        config verbatim, config hash, MODEL_VERSION, git commit + dirty flag, package versions,
                     SHA-256 of registry, profiles, catalog, targets; seeds; acceptance scoreboard
                     (`scoreboard` = Scoreboard.to_dict()); `acceptance` = verdict of the screen gate of section 9
                     and the override the run was started under {applied, gate, required, override,
                     hard_failures, n_hard_unverified, n_hard_missing}; `confirmation` {hits, confirmed, dt_factor,
                     K, extra_rounds, top_hits, hash}; timings
members.parquet      member_id, accepted, {param: value...}, M7_wt, M11_wt
draws.parquet        member_id, allele_id, z, flipped
genotypes.parquet    genotype_id, order, loci (list), modules (list), param_key, min_evidence, min_mapping, flags,
                     labels, label_detail (list)
                     flags: comma-separated subset of clipped, extrapolated, dx11_rule=renal, dose_response,
                       developmental, control, quarantined, direction_only, calibrated_severity
                     labels: the quarantine and caveat labels of 9.6 that any locus of the set carries, or the
                       set as a combination (comma-separated subset of quarantined, direction_only,
                       calibrated_severity; the same three entries of `flags`)
                     label_detail: "<label>:<locus id>" per labelled locus, "quarantined:<quarantine id>" for a
                       combination-level quarantine (INS_misfold x DDIT3_null in the mouse profile)
evals.parquet        genotype_id, member_id, stage, profile, K, dt, M7, c7, M11, c11, M_imm, c_imm,
                     t_dx7, t_dx11, lnF, F_end, L_death_30/45/60, L_dediff_30/45/60, L_func_30/45/60, D_cum,
                     G_fast_1y, G_fast_end, I_fast_1y, A1c_end, hypo, class, clipped, extrapolated, nonmonotone,
                     n_fallback, invalid, wall_ms
                     lnF = ln(F/F_wt) at the STD horizon; F_end = F itself (fraction of the reference adult cell
                       number), the quantity eps_F floors at 1e-3 (7.6)
epistasis.parquet    set_id, order, phenotype, member_id, eps_M, eps_F, eps_min, eps_scaled, tau, class, censored,
                     sign_epistasis (and the supporting columns eps_add, M_set, M_additive, M_worst, synthetic,
                     definition_driven, complete)
                     class: additive | synergistic | diminishing | sign_harmful | buffering | suppressive |
                       sign_protective (decision table of 7.6) | dose_response | censored | incomplete | invalid
summary.parquet      set_id, phenotype, median, q05, q95, P_fail, P_syn, P_res, class_mode, n_censored, robust,
                     confidence (= min mapping_confidence), min_evidence, labels (= genotypes.labels),
                     top3_prcc, single_assumption (and the supporting columns order, basis, n_members, class_freq,
                     P_fail_single, P_synthetic, P_sign_harmful, nominal_eps, nominal_class, definition_driven,
                     kinds)
modules.parquet      module_a, module_b, mean_eps_M, frac_negative, n
controls.parquet     sham / decoy / permutation results
failing_sets.parquet set_id, order, loci (list), M11, t_dx11, n_subsets, n_evaluated, complete, labels
confirmation.parquet table, rank, set_id, order, phenotype, labels, dt, K, dt_confirm, K_confirm, rounds_confirm,
                     M_set, M_set_confirm, eps_M, eps_M_confirm, class, class_confirm, synthetic,
                     synthetic_confirm, t_dx7, t_dx7_confirm, t_dx11, t_dx11_confirm, same_class, confirmed  (7.8)
tables/*.csv, figures/*.png, report.html
```
**Event times in a run directory.** `evals.t_dx7`, `evals.t_dx11` and `failing_sets.t_dx11` are those of the
screen run (5-day steps: known to 0.15 y, 4.7); the event times to quote for a hit are `t_dx7_confirm` and
`t_dx11_confirm` of `confirmation` (2.5-day steps: 0.08 y). A minimal failing set is confirmed like any other hit
when it is among the first `top_hits` rows of table 1; `failing_sets` itself is the screen's list.

**Labels travel with every row.** `summary`, the candidate tables made from it, `failing_sets` and
`confirmation` carry the `labels` of their genotype, so that no ranked table can present a quarantined,
direction-only or calibrated-severity allele without saying so; a writer of a ranked table must print the column.
(Before 8.4.1 the labels existed only on the catalog `Locus`: the rows of `KCNJ11_lof` and `ABCC8_lof`, quarantined
and direction-only by G08, had empty `flags`.)

Three ranked tables per profile: (1) synthetic failures (`P_fail(single) < 0.1` for every locus, `P_fail(set) >= 0.5`);
(2) mechanistic synergies (robust `eps_M < 0`, classes `synergistic` and `sign_harmful`); (3) rescues and
suppressors (robust `eps_M > 0`, classes `buffering`, `suppressive`, `sign_protective`). A sign class that is
the modal class in at least 80% of the members qualifies for its table by itself. Each table is confirmed
numerically (7.8) and shows `confirmed` and the confirmation's event times.
Headline tables contain only sets whose loci all have `mapping_confidence >= medium`, are not quarantined, and carry
no `clipped` / `extrapolated` / `surrogate_discordant` flag; everything else goes to an "exploratory" appendix. Each
table starts with the acceptance scoreboard of the model version and lists, per row, profile, dominant loss
component, the `ASSUMED` / `RECALLED` magnitudes involved and the standing disclaimer.

---------------------------------------------------------------------------------------------------------------------

## 8. Software architecture

### 8.1 Package layout (src layout; every file has exactly one owning build unit, section 10)
```
pyproject.toml                 deps: numpy, scipy, pandas, matplotlib, pyyaml, pyarrow ; extras: sens=[SALib], dev=[pytest]
README.md
configs/                       default.toml  validation.toml  screen_smoke.toml  screen_core.toml
docs/                          MODEL.md  ASSUMPTIONS.md (generated from registry + catalog)  CALIBRATION.md
src/betacell/
  __init__.py                  __version__, MODEL_VERSION (hash of registry + EQUATIONS_VERSION string), public re-exports
  provenance.py                Tag enum, Provenance dataclass, default GSD per tag
  units.py                     constants and conversions (3.1)
  params.py                    ParamSpec, ParamRegistry, ParamSet
  types.py                     FastMods, FastOut, SlowState, Reference, Environment, Event, EnvNow, CellAlg, StepOut,
                               Trajectory, Margin, EvalResult  (the cross-unit contracts)
  config.py                    RunConfig, ScreenConfig, EnsembleConfig (frozen dataclasses), TOML loader, config hash
  rng.py                       named SeedSequence streams
  cache.py                     content-addressed .npz cache (Tier F trajectories, ensembles)
  data/params/                 registry.yaml  profile_human.yaml  profile_mouse.yaml  [calibrated_human.yaml  calibrated_mouse.yaml]
  data/genes/                  <module>.yaml (19 files, 6.1)  panels.yaml
  data/validation/             targets.yaml  interactions.yaml
  data/environments.toml       scenarios of 4.5
  fast/reduced.py              tier_r()                                                   (4.1)
  fast/exocytosis.py           kfus(), release_fraction()
  fast/iom17.py                iom17_rhs(), simulate_tier_f(), summarize()                 (4.2)
  fast/protocols.py            Protocol, staircase(), step(), drug clamps
  fast/audit.py                sign_concordance()
  slow/er.py                   er_balance(), upr_outputs(), bp_target()                    (S1-S5, S7)
  slow/redox_mito.py           serca_target(), txnip(), ros(), mito_target()               (S8-S11)
  slow/fate.py                 identity_rates(), priming(), hazard(), replication(), gamma_target()   (S12-S16)
  slow/cell.py                 cell_algebra(): all algebraic slow quantities of one step
  slow/hours.py                simulate_hours()                                            (4.3.6)
  organism/glucose.py          solve_glucose()                                             (O1-O2)
  organism/environment.py      load_scenario(), env_at(), ladders
  organism/readouts.py         homa(), a1c_inf(), loss_decomposition(), outcome_class()
  engine/reference.py          calibrate_reference()                                       (4.6)
  engine/kernel.py             init_state(), step()                                        (4.7)
  engine/simulate.py           simulate()
  engine/margins.py            critical_margins()                                          (5.3)
  engine/evaluate.py           evaluate()                                                  (7.2)
  engine/toy.py                toy_evaluate(): closed-form stand-in with planted epistasis
  genes/schema.py              Gene, Allele, Effect, Magnitude dataclasses, derive_dosage(), validation
  genes/catalog.py             load_catalog(), Catalog, Locus, lint()
  genes/genotype.py            Genotype, parse_genotype()
  genes/compose.py             compose(), ComposeReport
  genes/sampling.py            EffectDraws, sample_effect_draws()
  screen/space.py              enumerate_sets(), pruning rules, beam expansion
  screen/runner.py             run_screen(), run_chunk(), dedup, resume
  screen/store.py              parquet / CSV writer-reader, manifest
  screen/epistasis.py          compute_epistasis(), classify()
  screen/controls.py           sham, decoy, mapping permutation
  screen/ensemble.py           build_ensemble(), acceptance filter
  screen/sensitivity.py        prcc(), morris(), sobol()
  screen/rank.py               ranked tables, quarantine filter, confidence labels
  validation/registry.py       @protocol decorator, Target dataclass, targets loader
  validation/runner.py         run_validation() -> Scoreboard, quarantine()
  validation/protocols_fast.py protocols_slow.py  protocols_org.py  protocols_gene.py
  calibration/fit.py           staged least squares on calibration-split targets; writes calibrated overlays
  report/plots.py  report/tables.py  report/html.py
  cli.py                       `betacell` entry point (argparse)
tests/  unit/  numerics/  acceptance/
```
Import rules: `fast`, `slow`, `organism` import only `params`, `types`, `units`, numpy / scipy; they know nothing
about genes or about each other (the engine passes callables). `genes` knows parameter names, no equations.
`engine` is the only place the layers meet. `screen` sees `engine`, `genes`, tables. No module-level global state.

### 8.2 Parameter registry (`data/params/registry.yaml`)
```yaml
- name: slow.K_P
  default: 3.8                       # or {human: ..., mouse: ...}; profile overlays may also override
  unit: "1"
  bounds: [2.0, 8.0]                 # hard limits (clip + flag)
  domain: [2.5, 6.0]                 # calibrated domain (flag `extrapolated` outside); optional
  role: baseline                     # constant | baseline | gene_handle | environment | numeric | derived
  ensemble: true                     # sampled in the background ensemble
  gsd: 1.3                           # optional override of the tag default
  provenance: {tag: CAL, ref: "S12,S13,G09", note: "3.8 gives about 3x baseline hazard after decompensation (RUN-S)"}
  doc: "Priming at half-maximal stress hazard"
```
`ParamRegistry.load(profile)` merges registry, profile overlay and calibrated overlay; it raises on unknown keys,
missing provenance, defaults outside bounds, or a unit string that is not in the allowed list. All parameters of
sections 4.1-4.5 are registered under exactly the names used there. `role: gene_handle` parameters (the only legal
targets of catalog effects):

`fast.`: `v_GK, K_GK, phi_G6PC2, v_HK, V_glut, f_ATP, gbar_KATP, g_Kbg, g_Ca, g_Kv, serca, leak, exo, prime, ca_sens,
q_ins, proc, a_inc, gi_tone, amp_gain, mt`.
`slow.`: `f_ins, f_mis, m_frac, K_att, perk, fold, erad, aut, bip, export, xbp1, ire1, atf6, wfs1, chop, txnip, aox,
nrf2, q_mph, calp, bim, puma, mcl1, bcl2, bclxl, bax, exec, rep, id_frag, redif, cyt_sens, vis, iapp`.
Other: `org.G_ren`, `init.B0`, `env.S_mult`, `env.E_add`, `env.FFA_add`.

Numerical parameters (`num.`): `dt` 5 / 0.5 d; `K` 3; `horizon_y` 40 / 1; `bisect_rounds` 4; `ladder_lo` -1,
`ladder_hi` 4.5, `ladder_step` 0.5; `newton_iter` 4; `newton_tol` 1e-5; `bisect_iter` 45; `G_lo` 0.3, `G_hi` 80 mM;
`gamma_eps` 0.004; `C_floor` 1e-3; `chunk_rows` 2000; `record_every_d` 365; `glut_newton` 2, `glut_newton_extra` 4,
`glut_tol` 1e-8, `glut_bisect` 60 (the solve of (R1), 4.1); `decoy_1` ... `decoy_5` = 1 (read by no equation). All `ASSUMED`; step size and solver tolerances are justified by `RUN-S` and `RUN-V` (4.7, B.2, B.3).

### 8.3 Cross-unit contracts (`types.py`; all arrays float64)
```python
class FastMods(NamedTuple):   gamma; m_ox; s_ER; C                      # each (N, K)
class FastOut(NamedTuple):    J; J_raw; J_m; o; PF; c; c_er; GF; ISR; Tr; amp; eta     # each (2, N, K) or (N, K)
@dataclass
class SlowState:              gamma; C; Bp; s_ER; X; Mh; Id; B; D_cum; births; O   # (N, K);  A1c; age  # (N,)
@dataclass(frozen=True)
class Reference:              kappa_I; J_th; K_TJ; J_set; T_ref; GF_ref; c_ref; phiCa_ref; kap; att_ref; CHOP_ref;
                              R_ref; Jsyn_ref; TX_ref; ROS_ref; Sec11_ref; I_ref; G_fed_ref; O_ref   # (N, 1)
                              rho_norm; z; w                                # (N, K), (K,), (K,)
@dataclass(frozen=True)
class Event:                  t_years: float; kind: Literal["remove_cells", "set_param", "scale_param"]; name: str | None; value: float
@dataclass(frozen=True)
class Environment:            S_target: np.ndarray; ramp_y: float; ffa_mode: str; FFA: np.ndarray; E: np.ndarray;
                              E_schedule: tuple; events: tuple[Event, ...]; age0: float     # arrays (N,)
class EnvNow(NamedTuple):     S; FFA; E                                   # (N, 1)
class CellAlg(NamedTuple):    U; att; R; CHOP; Jsyn; Bp_inf; TX; s_inf; ROS; W; Prime; h; rho; S_id; gam_inf;
                              Mh_inf; tau_Mh; J_bar; J_raw_bar; c_bar      # (N, K)
class StepOut(NamedTuple):    G; I; fast; alg; Sec11                      # G, I: (2, N)
@dataclass
class Trajectory:             t_years; records: dict[str, np.ndarray]; t_dx7; t_dx11; final: SlowState; flags: dict
@dataclass
class Margin:                 M7; c7; M11; c11; nonmonotone               # (N,)
@dataclass
class EvalResult:             margin: Margin; M_imm; c_imm; std: dict[str, np.ndarray]; flags: dict
    def to_frame(self, ids) -> pandas.DataFrame: ...
```

### 8.4 Public API (signatures and semantics)
```python
# params
ParamRegistry.load(profile: str = "human", *, calibrated: bool = True) -> ParamRegistry
ParamRegistry.defaults() -> ParamSet                      # one row
ParamSet.__getitem__(name) -> np.ndarray                  # shape (N, 1); read-only
ParamSet.replace(values: Mapping[str, ArrayLike]) -> ParamSet     # new object; broadcasts to N rows
ParamSet.tile(n: int) -> ParamSet ;  ParamSet.take(idx) -> ParamSet ;  ParamSet.row_keys() -> np.ndarray[str]   # sha256 per row

# fast
tier_r(G, p: ParamSet, mods: FastMods, inc, ref: Reference) -> FastOut
    # G broadcastable to (N, K) or (2, N, K); inc scalar or (2, 1, 1). Pure, elementwise.
kfus(c_md, p) -> ndarray ;  release_fraction(r2, k_f, p) -> ndarray
simulate_tier_f(pF: ParamSet, protocol: Protocol, *, secretion: str = "published", mods: dict | None = None,
                rtol=1e-6, atol=1e-9, max_step_ms=200.0) -> TierFResult        # one cell; .t_ms, .y, .names
summarize(res: TierFResult, window_min: tuple[float, float]) -> dict[str, float]   # PF, mean c, c_er, c_md, ATP/ADP, ISR
sign_concordance(p, ref, *, glucose=(7.0, 11.0), rel_step=0.2) -> AuditReport

# slow
cell_algebra(fast: FastOut, st: SlowState, p: ParamSet, ref: Reference, env: EnvNow, w_fed) -> CellAlg
simulate_hours(p, ref, fast_fn, *, glucose_mM: float, hours: float, stimuli: Sequence[Event] = (),
               st0: SlowState | None = None) -> HoursTrajectory

# organism
solve_glucose(insulin_fn: Callable[[ndarray, ndarray], tuple[ndarray, Any]], p, S, R, G_init=None)
    -> GlucoseSolution                                    # .G (2, N), .I (2, N), .aux, .n_fallback (N,)
load_scenario(scenario_id: str, profile: str, n: int = 1) -> Environment ;  env_at(env, t_days, p) -> EnvNow

# engine
calibrate_reference(p: ParamSet, K: int = 3) -> Reference        # p must be wild type; one Reference row per p row
init_state(p, ref, K) -> SlowState
step(p, ref, st: SlowState, env_now: EnvNow, dt: float, G_prev=None) -> StepOut      # mutates st in place
simulate(p, env: Environment, *, ref: Reference, years: float | None = None, dt: float | None = None, K: int = 3,
         record: Sequence[str] = (), record_every_d: float = 365.0, clamps: Sequence[str] = ()) -> Trajectory
    # clamps: any of "hazard", "identity", "store", "gamma" (counterfactual clamps of 7.7)
critical_margins(p, ref, *, scenario: str = "DEM", rounds: int | None = None, K: int = 3) -> Margin
evaluate(p, ref, *, K: int = 3, immune: bool | np.ndarray = False) -> EvalResult
toy_evaluate(log_mult: np.ndarray, names: Sequence[str]) -> EvalResult   # M = M0 + a.x + x'Bx with planted B

# genes
load_catalog(paths: Sequence[Path] | None = None, registry: ParamRegistry | None = None) -> Catalog
Catalog.panel(name: str = "core") -> list[Locus] ;  Catalog.lint() -> list[str]
parse_genotype(text: str) -> Genotype ;  Genotype.id -> str
sample_effect_draws(catalog, n_members: int, seed: int, profile: str, *, decorrelate: bool = True) -> EffectDraws
    # decorrelate: each allele's Sobol column is re-paired with the members by its own permutation (6.5)
compose(base: ParamSet, genotypes: Sequence[Genotype], catalog: Catalog, *, draws: EffectDraws | None = None,
        member_index: np.ndarray | None = None) -> tuple[ParamSet, ComposeReport]
    # base has one row per output row (member backgrounds already tiled); never touches Reference

# screen
build_ensemble(profile: str, n: int = 64, seed: int = 0, K: int = 3) -> Ensemble       # .params, .ref, .accepted, .M_wt
enumerate_sets(loci: Sequence[Locus], order: int) -> Iterator[tuple[Locus, ...]]
run_screen(cfg: ScreenConfig, *, resume: bool = True, workers: int | None = None,
           scoreboard: Scoreboard | None = None) -> Path
    # refuses a screen of the model unless the acceptance gate of section 9 is "pass" or the config carries the
    # explicit override [screen] require_acceptance = "unverified" | "any" (recorded in the manifest); 8.4.1
run_chunk(cfg: ScreenConfig, stage: str, index: int) -> Path
compute_epistasis(run_dir: Path) -> pandas.DataFrame ;  rank_tables(run_dir: Path) -> dict[str, pandas.DataFrame]

# validation, calibration, report
run_validation(profile: str, *, tiers=("hard", "soft", "info"), split=("calibration", "holdout")) -> Scoreboard
Scoreboard.gate -> "pass" | "fail" | "unverified" ;  Scoreboard.passed -> bool      # gate == "pass" (section 9)
Scoreboard.hard_failures() ;  Scoreboard.hard_unverified() ;  Scoreboard.hard_missing()
quarantine(sb: Scoreboard) -> set[str]                    # modules whose hard-q test fails
calibrate(profile: str, stages: Sequence[int] = (1, 2, 3, 4)) -> Path      # reads calibration-split rows only
make_report(run_dir: Path) -> Path
```
CLI: `betacell params show|provenance`, `catalog lint|show GENE`, `fast dose-response [--tier R|F]`,
`simulate --genotype "..." --scenario STD [--plot]`, `margin --genotype "..."`, `validate [--profile] [--tier hard]`
(exit code 0: gate `pass`; 1: a hard failure; 2: no hard failure, but hard or hard-q rows were not judged),
`calibrate`, `ensemble build`, `screen run|resume|run-chunk|status`, `epistasis RUN`,
`audit RUN`, `report RUN`.

### 8.4.1 Integration notes (additions made when the layers were wired together; none changes an equation)
- **`Reference.wt`**: `calibrate_reference` stores the wild-type parameter rows it was given. Everything defined
  "against the same member's wild type" (5.1 losses, 5.4 classes, the `gamma` clamp of 7.7) takes the wild type from
  there: `evaluate` simulates it in the same batch, once per distinct row, in the row's own environment and numerics
  (`engine.reference.wild_type_rows` copies the parameters of role `environment` and `numeric` from the row).
- **`K`** defaults to the class count of the `Reference` in `simulate`, `critical_margins` and `evaluate` (a
  different explicit `K` raises); `calibrate_reference(p, K = 3)` keeps the API default of 4.8.
- **`step(..., clamps=())`** and `engine.kernel.StepPlan` (the per-run form of `step`); `simulate(record_every_d =
  None)` reads `num.record_every_d`. Records carry the END time of their step (first step, every interval, last
  step) and hold the state after the step with the glucose and environment of the step.
- **Environment of an evaluation**: the scenario table, except that an environment parameter of the row that
  differs from its registry default replaces the scenario's value (`env.E`, `env.FFA`, `env.S_target`,
  `env.ffa_mode`; `num.horizon_y` for the horizon). Environment pseudo-loci (6.7, 7.1) therefore are ordinary
  parameter rows: `OB` = `env.ffa_mode` 2 (the demand ladder becomes scenario `OB`, `M11_ob`), an `IMM` level =
  `env.E = 2^level` under the demand ladder. `PX50` is an event, not a parameter row, and is not served as a locus.
  `DEM`, `OB`, `IMM`, `STD` exist for the human profile only: `evaluate` raises for the mouse profile.
- **`M_imm`** is the midpoint of the first failing `IMM` ladder bracket (no bisection, 7.2): -4.5 for the wild type.
- **Bisection**: a midpoint asked for by both events is simulated once; jobs of up to 4096 tree points simulate
  the whole bisection tree as one batch. Both are bitwise neutral.
- **`solve_glucose(stack_fd=True)`** evaluates the two points of each finite-difference slope in one call (used
  by the kernel up to 4096 cells per batch); `ParamSet.columns` / `ParamSet.memo` serve hot paths (Tier R keeps
  its parameter-only stage terms per parameter set). Bitwise neutral.
- **N04**: the reference is a fixed point of the kernel to the last bit (not to 5.7e-13), so the explicit-gamma
  instability needs a seed; the test starts with `init.B0 = 1 + 1e-9`.
- **Registry additions**: `num.newton_slope_min` (1e-12), `num.tierF_G_basal` (3 mM), `num.tierF_burst_gap_s` (3 s).
- **5.4 order of rules** (the table is neither exclusive nor exhaustive; first match wins): `dx11` at `STD` ->
  `cell_loss` / `secretory_failure`; `L_death >= 0.5` at the horizon -> `cell_loss`; `hypo` -> `hyperinsulinism`;
  `set_point`; `dx7` without `dx11` -> `cell_loss` if `L_death >= 0.2` at the horizon else `secretory_failure`;
  then `reduced_margin`, `immune_only` (`M_imm < M_imm,wt - 0.25`), `normal`.
- **7.6 / B.5**: the class counts printed in B.5 correspond to a class threshold of 0.25 (the relevance floor);
  with `tau = 0.15` the same data give 2146 / 68 / 34 / 21. `screen/epistasis.py` uses `cfg.tau`.
- **4.1 / 6.6**: the `g_Kbg` x3.6 cap of the active fraction is 0.877 asymptotically (the "0.88" of 4.1) and 0.874
  at 20 mM (the "0.87" of 6.6).
- **7.6 / B.5** (continued): the class counts of B.5 are reproduced by the decision table of 7.6 except for one
  pair of the two-pass prototype data, see the last note of this list.

**Changes after the independent verification of units U0-U8** (`EQUATIONS_VERSION` `spec-1.0+B1+R1`; items 1-8
of that verification; each has tests named in brackets):
1. **`eps_F` floor (7.6, 7.9)**. The code floored `ln(F/F_wt)` at `ln 1e-3`; 7.6 floors `F` itself. The two
   differ by `ln F_wt` per floored term (0.27 at `STD`, `F_wt` = 1.31). `evaluate` and the toy kernel now return
   `F_end` (absolute functional mass at the `STD` horizon) next to `lnF`; `epistasis_table` computes `eps_F` from
   `ln max(F_end, f_floor)` and raises if `F_end` is missing. The toy kernel's own floor of `lnF` moved to
   `ln 1e-9` so that the 1e-3 floor binds on strongly failing toy sets. (`test_eps_f_floors_the_functional_mass_
   itself_not_its_ratio_to_the_wild_type`, `test_eps_f_floor_binds_on_the_toy_kernel_and_matches_spec_7_6`.)
2. **Epistasis classes (7.6)**. The prose rules overlapped (`suppressive` had no `eps_M` condition and overlapped
   `additive`, `diminishing` and `buffering`; `buffering` used `max(M_a, M_b)`; `sign` overlapped every class), and
   the code resolved the overlaps by giving `sign` and `suppressive` only for `eps_M > tau`. A pair with sign
   epistasis and negative `eps_M` - a protective allele that turns harmful in the partner background - was
   therefore filed as `synergistic` or, worse, as `diminishing`, which no ranked table lists. 7.6 now holds the
   exclusive and exhaustive decision table; the class `sign` is split into `sign_harmful` (table 2) and
   `sign_protective` (table 3) and takes precedence in both directions; `buffering` is `M_ab <= M_min + tau`.
   Effect on B.5 (K = 1, threshold 0.25, recomputed from the stored prototype table): additive / diminishing /
   synergistic / positive 2204 / 35 / 22 / 8 becomes 2204 / 34 / 22 / 8 plus 1 `sign_harmful` (`GCK_lof` het
   3.30 x `SLC2A2_lof` hom 2.86 -> 3.02: the SLC2A2 allele, +0.63 alone, costs 0.28 in the GCK background); of
   the 6 censored pairs 2 are `sign_harmful` (the partner of `HNF1A_lof` is protective on M11 alone) and 4
   `synergistic`. K = 3: unchanged (2204 / 36 / 23 / 6). With `tau = 0.15`: 2146 / 67 / 34 / 21 plus 1
   `sign_harmful`, and the 2 `sign` pairs are `sign_protective`. (`test_decision_table_of_spec_7_6_row_by_row`,
   `test_decision_table_is_exclusive_and_exhaustive_and_sign_is_never_hidden`,
   `test_appendix_b5_class_counts_of_the_nominal_screen`.)
3. **Effect-size sampling (6.5)**: `sample_effect_draws(..., decorrelate=True)` permutes each allele's Sobol column
   over the members; documented in 6.5 with the measured correlations (raw Sobol rows at 64 members: 2.9% of the
   allele pairs above 0.5, largest 0.88-0.94; default pairing: 0-2 pairs, largest 0.48-0.55, as for independent
   draws). (`test_default_pairing_gives_the_pair_statistics_of_independent_draws`.)
4. **Tier F table, 3 mM row (4.2)**: the printed `ISR_F` 50.3 and microdomain Ca 0.240 were the 30-60 min window
   of the equilibration run. With the stated protocol the row is 54.9 / 0.239 and stimulated / basal secretion is
   2.41, not 2.6; footnote and point 5 of 4.2 corrected. The regression test of the 3 mM row uses the stated
   protocol and the row is part of the regression table the slow test covers.
   (`test_n10_regression_row_3mM_with_the_stated_protocol`, `test_n10_regression_table_3_to_25mM`.)
5. **(R1) is solved to convergence (4.1)**: Newton steps on the inside occupancy with a bisection fall-back,
   elementwise and bitwise batch-independent (as in the organism solve of 4.7 step 1, the elements that need
   more work are processed as a subset chosen per element from the element's own residual - the one place in
   Tier R that departs from the letter of 3.3 "masks and np.where only"); Tier F's front end solves the same
   balance. The two passes ended
   above the root for every genotype; for `fast.V_glut` far below its default they were far off. Before -> after
   (implementation, human, S = 1; the validation prototype with the same change gives the same numbers):

   | Genotype | fasting glucose 1 y (mM) | M7 K1 / K3 | M11 K1 / K3 | at `STD` |
   |---|---|---|---|---|
   | `SLC2A2_lof` het (`V_glut` x0.5), also `SLC2A1_lof` het | 5.116 -> 5.117 | 2.27 / 2.23 -> same | 2.30 / 2.23 -> same | no event -> same |
   | `SLC2A2_lof` hom (`V_glut` x0.05) | 6.442 -> **7.668** | 1.58 / 1.58 -> **-1.00 / -1.00 (censored)** | 2.86 / 2.80 -> **3.48 / 3.48** | 6.68 mM at 40 y, no event -> 8.00 mM, `dx7` from t = 0, no `dx11`, cell number unchanged |
   | `HNF1A_lof` het (`V_glut` x0.7 among others) | 6.383 -> 6.383 | 1.55 -> same | 2.02 / 1.98 -> same | 6.664 -> 6.665 mM |

   `SLC2A2_lof` hom is now a strong regulated set-point lesion of the GCK kind (insulin 4.0 uU/ml, no cell loss,
   M11 above the wild type); 5.4 files it as `cell_loss` because the wild type expands under S = 2 and the mutant
   does not (relative deficit above 0.2 at the horizon, no death) - a weakness of the 5.4 rule order for
   set-point genotypes, not a model result. Regression values: the Tier R table of 4.1 (eleven last-digit
   changes, listed there) and `kappa_I` (4.6) were regenerated with the validation prototype after replacing its
   two passes by a bisection; every other reference constant of 4.6, the wild-type ladder, the whole
   single-genotype panel of B.4 (K = 1, all columns) and the organism roots of the prototype are unchanged to
   the printed digits or within the B.4 tolerances (largest change of a glucose root: 5e-5 relative human,
   2.6e-4 mouse). Of the 68 singles of the B.5 screen, rerun in that prototype, 67 have identical margins and
   only `SLC2A2_lof` hom changes; the consequences for its 67 pairs are in B.5. Registry: `num.glut_passes` and
   `num.glut_a_max` are gone, `num.glut_newton`,
   `num.glut_newton_extra`, `num.glut_tol`, `num.glut_bisect` are new. A.2 and the SLC2A2 rows of the B.5 data
   (M11 2.86) are two-pass numbers. (`test_r1_is_the_converged_root_for_any_transport_capacity`,
   `test_r1_converges_over_the_parameter_box_and_on_every_solver_path`,
   `test_r1_rows_on_different_solver_paths_are_bitwise_independent_of_their_batch`, `test_transport_front_end`;
   the `SLC2A2_lof` rows of the table above: `test_transport_lesion_with_the_converged_r1` and the two SLC2A2 rows
   of `test_evaluate_reproduces_the_appendix_b_panel`.)
6. **Quarantine and caveat labels in the run directory (7.9, 9.6)**: `ScreenLocus.labels` carries the catalog's
   caveat kinds; `ScreenBackend.set_labels(cfg, loci)` adds combination-level quarantines; `genotypes` gets
   `labels`, `label_detail` and the three label entries inside `flags`; `summary`, `failing_sets` and
   `confirmation` copy `labels`. (`test_labels_of_spec_9_6_reach_every_table_of_a_run_on_the_real_catalog`,
   `test_combination_quarantine_and_profile_specific_labels`.)
7. **Event-time accuracy and confirmation of hits (4.7, 7.8)**: genotypes failing at a fixed environment are
   within 0.15 y of the fully explicit 0.5-day run at 5-day steps and within 0.08 y at 2.5-day steps (table in
   4.7; largest measured errors 0.140 y and 0.071 y over K = 1, 3 and 7, each against the explicit run with the
   same class count), outside the N03 limits, which are stated for the wild-type ladder. The numerical
   confirmation of 7.7 / 7.8 (2.5-day steps, K = 7, 6 bisection rounds) was configured but applied nowhere; it is
   now the internal stage `C` of every screen run and its results are the `confirmation` table (7.9). It runs in
   the nominal individual; 7.8 says how to read an unconfirmed hit, and 7.9 that `evals` and `failing_sets` keep
   the event times of the screen run. On the first pair of B.5
   (`KCNJ11_gof_mild` x `NFE2L2_red`) the screen gives M11 1.02, `eps_M` -0.69, `dx7` at 21.05 y (K = 1, 5 d) and
   the confirmation M11 0.98, `eps_M` -0.63, `dx7` at 13.85 y, `dx11` at 37.9 y (K = 7, 2.5 d): confirmed, class
   unchanged. (`test_reported_hits_are_reevaluated_at_the_confirmation_numerics`,
   `test_a_hit_that_is_a_step_size_artefact_is_not_confirmed`,
   `test_n03_event_times_of_failing_genotypes_against_the_explicit_half_day_run`,
   `test_a_reported_hit_is_confirmed_at_half_step_and_seven_classes`.)
8. **The screen gate (section 9)**: `Scoreboard.passed` was True whenever no hard row had failed, also when no
   hard row had been judged. Now `Scoreboard.gate` is `pass` (every hard and hard-q row of the profile judged in
   the run, no hard row failed), `fail` (a hard row failed or raised) or `unverified` (none failed, some not
   judged: no protocol, slow protocol skipped, no value, or left out by the run's filters - `hard_unverified()`,
   `hard_missing()`); `passed` is `gate == "pass"`; `validate` exits 0 / 1 / 2. `run_screen` (and `run_chunk`
   when it creates the run directory) refuses a screen of the model unless the gate is `pass` or the config says
   `[screen] require_acceptance = "unverified"` (accepts unjudged hard rows; a hard failure still blocks) or
   `"any"`; the verdict, the override and the scoreboard are written to `manifest.json` (`acceptance`,
   `scoreboard`). Toy-kernel runs are not gated and say so. A scoreboard handed to `run_screen` must be of the
   run's profile, model version and calibration setting. Until unit U9 provides the protocols every hard row is
   "not implemented", so every screen of the real model needs the override and its manifest shows `gate:
   unverified`. (`test_gate_distinguishes_pass_fail_and_unverified`,
   `test_a_model_screen_is_refused_while_hard_rows_are_unjudged_unless_overridden`,
   `test_toy_runs_are_not_gated_and_say_so`.)

### 8.5 Reproducibility
One TOML config per run, parsed into frozen dataclasses; its SHA-256 prefixes the run id. `manifest.json` (7.9).
Results never depend on wall clock, worker count, chunk order or batch composition (tests N07, N08). Golden files
for regression are written by `betacell validate --write-golden` and reviewed like code.

---------------------------------------------------------------------------------------------------------------------

## 9. Acceptance tests

Targets are data: `data/validation/targets.yaml`, one row per test: `id, layer, profile, tier, split, protocol,
metric, lo, hi, provenance{tag, ref}`. Tiers: **hard** = must pass; failure blocks screens for that profile (CI
fails). The gate is explicit (8.4.1 item 8): a screen of the model needs `Scoreboard.gate == "pass"` - every
hard and hard-q row of the profile judged in the run and no hard row failing. A row that was not judged is not a
pass: the gate is then `unverified` and a screen runs only under the override `require_acceptance`, which the
run manifest records. **hard-q** = must pass for its module; failure quarantines the module (9.6) instead of blocking.
**soft** = quantitative window; report. **info** = report only. Split: `cal` (calibration may use it) or `hold`
(hold-out; the calibrator refuses to read it; a hold-out later used for tuning is moved to `cal` and loses its
status). Every range is an `ASSUMED` tolerance around a fact that is at best `SNIPPET`. "Status" in the tables of
9.1-9.5 is the result at the **pre-validation** defaults: `RUN-S` (spec author, human K = 1 or mouse K = 1), `RUN-P`
(a design prototype) or n/r, except where a cell says `RUN-V`. **The scoreboard at the defaults of this document is
Appendix B.3 (`RUN-V`); where the two differ, B.3 is the current status.**

### 9.1 Unit, numerical and control tests (all hard)
| ID | Test |
|---|---|
| N01 | Registry loads for both profiles; every parameter has unit, bounds, provenance; defaults inside bounds; AST check: no equation module reads an unregistered name |
| N02 | `calibrate_reference` makes the wild type a fixed point: every state within 1e-4 of reference after 40 y (human, 5-day steps) and 1 y (mouse, 0.5-day steps). Status: pass `RUN-S` |
| N03 | Step-size convergence: `M7`, `M11` at 2.5, 5-day steps differ by < 0.05; on the demand ladder `t_dx7` within 0.06 y and `t_dx11` within 0.10 y of the fully explicit 0.5-day run (explicit `gamma`, explicit store). Status `RUN-V`: 0.048 y and 0.084 y at 5-day steps; with the explicit store update at 5-day steps `t_dx11` is off by 2.14 y (this must fail the test). The two event-time limits are for the wild type on the demand ladder; genotypes that fail at a fixed environment (`WFS1_lof` hom, `EIF2AK3_lof` hom, `INS_misfold` het at `REF`) must be within 0.15 y at 5-day steps and 0.08 y at 2.5-day steps (largest measured over K = 1, 3, 7: 0.140 y and 0.071 y, table in 4.7) |
| N04 | Explicit-gamma instability is detected: with `implicit_gamma = False` and 5-day steps the fixed-point test fails (guards against silently removing step 3) |
| N05 | Hours-mode steady state (slow states frozen) equals days-mode closed forms to 1e-6 |
| N06 | Organism solver: Newton and bisection agree to 1e-8; residual monotone in G; fallbacks < 0.1% of solves on the standard panel; zero secretion gives the renal-limited glucose |
| N07 | Batch independence: a row's `EvalResult` is bitwise identical alone, in a batch of 7 and in a batch of 2000 |
| N08 | Screen determinism and resume: a 20-genotype screen run twice, with 1 and 4 workers and after an interrupted run, gives identical result hashes |
| N09 | Tier R algebra: `PF`, `o` in [0, 1]; `PF` and `GF` non-decreasing in G for the wild type; `gbar_KATP -> 0` gives glucose-independent `PF`; large `f_ATP` gives `PF -> 0`; `kfus(0.24) = 0.0165 /s, kfus(1.15) = 0.441 /s`; `kfus` equals the numerical steady state of the 4-state chain to 1e-8; `eta` equals the numerically integrated two-pool steady state |
| N10 | Tier F: K(ATP) open-fraction table (ADP 600/700/800/900/1000 uM with `gbar` 19700 pS -> 114/127/144/169/261 pS `RUN-P`); regression table of 4.2 with its tolerances; flux identity `<J_PDH> = 2 J_GK` within 2% at 4.5, 5, 9, 10, 11, 13 mM (not above 13 mM: no steady state); adenine conservation exact |
| N11 | ER module: quadratic root is the unique positive root; `Ubar = 1` at reference; finite as `perk -> 0`; bookkeeping `B(t) = B(0) + births - D_cum` closes to 1e-10 (measured 2e-15 with the update of 4.7 step 4 `RUN-V`) |
| N12 | Gene layer: schema rejects missing provenance, unknown parameters, non-handle targets; composition is order-independent; complex-min rule; clipping and extrapolation flags; compound heterozygotes; sign flips; reference genotype returns the base set unchanged; common random numbers shared across genotypes of a member |
| N13 | Epistasis formulas on `toy_evaluate` with planted interactions recover them exactly; purely additive toy gives 0; trigenic formula against hand-computed cases; censoring propagates as inequality |
| C01 | Sham alleles give `eps_M = 0` exactly | 
| C02 | Decoy loci never appear in any ranked table |
| C03 | Mapping-permutation baseline is computed and printed with table 2 |

### 9.2 Fast layer
| ID | Tier | Model | Profile | Protocol -> metric | Pass range | Split | Status |
|---|---|---|---|---|---|---|---|
| F01 | hard (Tier F) | F | mouse | 30 min at 1-3 mM -> mean V, spikes | -75..-62 mV, none | cal | n/r |
| F02 | hard | R, F | mouse | staircase -> lowest glucose above which PF > 0.05 at every higher level (4.2 point 4) | 5-8 mM | cal | pass `RUN-V`: R between 6 and 7 mM; F 6 mM (F also has an isolated window of activity at 4 mM, PF 0.08) |
| F03 | hard | R | human | same | 3-6 mM and at least 1.5 mM below mouse | cal | pass: between 3 and 4 mM `RUN-S` |
| F04 | hard (monotone), soft (values) | R, F | mouse | PF at 7, 9, 11, 15 mM | increasing; 0.1-0.4 at 7-8 mM; 0.3-0.7 at 11 mM | cal | pass: 0.18, 0.45, 0.58, 0.65 `RUN-S` |
| F05 | soft | R (F: info, expected fail) | mouse | 25 mM -> continuous activity | PF > 0.95 | cal (was hold; used to set `D_sat`, `g_Kbg`) | R: pass 0.989 (human 0.994) `RUN-V` after the change to (R5); F: **fail** 0.33, a property of the published model |
| F06 | soft | F | mouse | period at 11 mM | 10-60 s or 2-7 min, switchable by `g_KCa` | hold | slow mode pass: 238 s at 11 mM, 226-248 s from 6 to 16.7 mM `RUN-V`; fast mode and the `g_KCa` switch n/r |
| F07 | soft | F | mouse | spike threshold and peak | -60..-50 mV; -30..0 mV | hold | n/r |
| F08 | soft | R | mouse | K(ATP) conductance at 0 mM with `gbar` = 4 nS | 2-6 nS | cal | pass by construction (`o` 0.98) `RUN-P` |
| F09 | soft | R | mouse | K(ATP) at threshold / maximal | < 0.15 | cal | pass (0.11-0.14) `RUN-P` |
| F08F, F09F | info, expected fail | F | mouse | same on Tier F | same | - | fail by construction of the published model (0.21 nS; ratio 0.93) `RUN-P` |
| F11 | hard | R | both | mean Ca at 3 vs 11-15 mM | basal 0.04-0.12 uM; stimulated 1.5-5x; < 1 uM | cal | pass: 0.062 -> 0.188 uM `RUN-S` |
| F12 | soft | R | both | ER Ca | 100-800 uM at 11 mM, higher than at 3 mM | cal | pass: 135 -> 331 uM `RUN-S` |
| F13 | hard (Tier F) | F | both | step 3 -> 11 mM | ATP/ADP rises before Ca; rise persists with Ca channels blocked | hold | n/r |
| F15 | hard (sigmoid, EC50), soft (n) | R | mouse | GF(1..30 mM), Hill fit | EC50 8-14 mM; n 2.5-5; GF(16.7)/GF(3) >= 8 | cal | pass: 10.7 mM, 4.5, 48 `RUN-S` |
| F16 | soft | R | human | same | EC50 5-9 mM and >= 2 mM below mouse; n 2-5; maximal rate 0.2-0.6 of mouse | cal | pass: 7.7 mM, 4.3, 0.33 `RUN-S` |
| F17 | hard (Tier F) | F (`secretion="gsis"`) | mouse | step 3 -> 16.7 mM, 40 min | first-phase peak within 1-6 min; nadir by 6-12 min at 30-70% of peak; second phase >= 3x basal | hold | n/r; published set gives 2.5x `RUN-P` |
| F18 | soft | R | both | sustained 16.7 mM | 0.5-15 granules/min/cell | cal | by scale (1 / 3) |
| F20 | hard | R, F | both | 16.7 mM + diazoxide (`f_ATP` x10; F: `k_tt` x10) | secretion <= basal + 20% | cal (was hold; set the clamp size) | R pass `RUN-V`: 1.005x basal (mouse), 0.97x (human); with x5 the human profile failed (2.7x). F n/r |
| F21 | hard | R, F | both | 3 mM + tolbutamide (`gbar_KATP` x0.02) | PF > 0.3; secretion >= 2x basal and < the 16.7 mM response | cal (was hold; set the clamp size) | R pass `RUN-V`: PF 0.34 / 0.55, secretion 3.6x / 5.5x basal, 5% / 6% of the 16.7 mM response (mouse / human). F n/r |
| F22 | hard (Tier F) | F | both | 3 mM + KCl 30 mM (`K_o` = 30) | V -45..-25 mV; Ca up; decaying secretion | hold | n/r |
| F23 | soft | R | both | diazoxide + PF clamped to 0.7, 3 vs 16.7 mM | secretion ratio > 1.5 | hold | n/r |
| F24 | hard | R, F | both | 11 mM + thapsigargin (`serca` 0.02) | ER Ca < 20% of control; cytosolic Ca not lower | hold | R pass `RUN-V`: 2.1% of control, cytosolic Ca unchanged (both profiles). F n/r |
| F25 | hard | R, F | mouse | 16.7 mM + nifedipine (`g_Ca` x0.1) | secretion < 25% of control | hold | R pass `RUN-V`: 5.4% (mouse), 5.9% (human). F n/r |
| F27 | soft | R | both | incretin on at 3 and 11 mM | 1.3-3x at 11 mM; < 1.2x at 3 mM | cal | pass: 1.7x; 1.00-1.01x `RUN-S` |
| F28 | info | R | mouse | `f_ATP` x1.7 at 11 mM | threshold shift > 2 mM | hold | shift 0.18 in J (about +3 mM) `RUN-P` |
| AUD | hard | R vs F | mouse | sign concordance (4.2) | all signs equal | - | n/r |

### 9.3 Slow and organism layers
| ID | Tier | Mode | Profile | Protocol -> metric | Pass range | Split | Status |
|---|---|---|---|---|---|---|---|
| S01 | hard | hours | both | SERCA block 24 h -> order of half-times | eIF2a-P < XBP1s < ATF4 <= CHOP < BiP; hazard last | cal | by construction of the time constants; n/r |
| S02 | soft | hours | both | same -> clock | eIF2a-P t50 < 1 h; CHOP t50 3-10 h; hazard >= 3x by 24 h, < 1.5x at 2 h | cal (was hold; used to set `tau_U_h`) | pass `RUN-V` with `tau_U_h` 0.2: 0.86 h; 6.2 h; 37x; 1.00x (with 1 h: 2.9 h, 10.1 h: fail) |
| S03 | soft | hours | both | 2 h pulse then washout | markers within 20% of baseline by 24 h | hold | n/r |
| S05 | hard | days | both | 2x demand after adaptation | chaperone pool up; hazard < 2x; no collapse | cal | pass: Bp about 1.07, hazard 1.0x, fasting 5.18 mM at S = 2 `RUN-S` |
| S06 | soft | hours | both | 96 h at 5.5 vs 25-33 mM | dead fraction 0.2-1.5% at baseline; 1.5-4x at high glucose | cal (`lambda_vitro`) | n/r |
| S07 | soft | hours | both | `FFA = 1`, 48-96 h | apoptosis 2-9x | cal (`k_lipo`) | n/r |
| S09 | soft | hours | mouse | high glucose with `bim` = 0 or `puma` = 0 or `bax` x0.5 | apoptosis >= 50% lower | hold | n/r |
| S10 | hard | days | human | no stress, adult | `rho`, `h` in 0.5e-4-5e-4 /day; mass drift < 1%/y | cal | pass: 1.3e-4, drift 0 `RUN-S` |
| S11 | soft | days | mouse | no stress | `rho`, `h` 0.5-3 %/day | cal | by profile |
| S12 | soft | days | human | T2D-like run (`S_target` 5.7-8), 0-15 y after `dx7` | cell-number deficit vs the `S_target = 4` run 20-65%, still falling | hold | partial: number 1.12 at onset, 0.75 at +5 y, 0.31 at +10 y; too steep after 10 untreated years `RUN-S` |
| S13 | soft | days | human | same | hazard 2-10x baseline after onset | hold | pass: 2.8x at +1 y to 6.8x at +15 y `RUN-S` |
| S14 | soft | days | human | same | replication < 2x | hold | pass: 1.5-1.6x `RUN-S` |
| O01 | hard | days | human | reference steady state | fasting 4.3-5.6 mM; insulin 3-15 uU/ml; HOMA-IR 0.5-2.5; HOMA-B 60-200% | cal | pass: 5.00; 6.8; 1.5; 91% `RUN-S` |
| O02 | hard | days | human | `S_target` 1.4-4 at 40 y | fasting < 6.1 mM to S >= 2; d ln I / d ln S 0.7-1.3 | cal | pass: 5.09-5.38 mM; slope 0.94 `RUN-S` |
| O03 | hard | days | human | demand ladder | finite critical S for both events | cal | pass: M7 2.20, M11 2.27 (K = 1) `RUN-S` |
| O04 | soft | days | human | remove 50% at S = 1, follow 1 y | fasting +0.2..1.0 mM and < 7.0; regrowth < 10%; across the ensemble 15-55% IFG, < 15% diabetes | hold | reference passes: +0.21 (1 month), +0.31 (1 y); regrowth 2% `RUN-S`; ensemble part n/r |
| O05 | soft | days | mouse | remove 60% / 90% | normoglycaemia / hyperglycaemia within 3 weeks | hold | pass in kind: 6.2 mM; 10.5 mM at week 1 falling as mass regrows `RUN-S` |
| O06 | soft | days | human | graded removal -> fraction giving 7.0 mM at 1 y | 50-80% | hold | pass: between 70 and 80% `RUN-S` |
| O07 | info | days | human | immune ladder | onset time falls with E | hold | E 0.2 / 0.4 / 0.8: dx7 at 9.0 / 3.9 / 1.3 y `RUN-S` |
| O08 | soft | days | human | `S_target` 5.66, 10-y ramp | hyperinsulinaemia -> IFG -> diabetes over years; number deficit at onset 0-40% | hold | pass: insulin 2.5-3x; 5.6 / 6.3 / 9.6 mM at -3 / -1 / +1 y; no deficit at onset `RUN-S` |
| O09 | hard | any | both | reporting interface | all read-outs of 4.4 present | - | - |

### 9.4 Genotype -> phenotype anchors
| ID | Tier | Genotype (profile) | Mapping | Required outcome | Split | Status |
|---|---|---|---|---|---|---|
| G01 | hard | GCK het LoF (human) | `v_GK` x0.70 | fasting 5.5-8.3 mM, stable; cell number within 5% of reference at 30 y; class `set_point` | cal | pass: 6.83 mM, number 1.00, M7 0.70 vs M11 3.45 `RUN-S` |
| G02 | soft | Gck+/- (mouse) | same | fasting +10-40%; `M7` reduced | hold | fasting 8.1 vs 6.0 mM (+35%) `RUN-S` |
| G03 | hard | GCK hom LoF (human) | `v_GK` x0.05 | fasting > 7 mM from t = 0 with cell number and `Id` within 5% of reference at 1 y | hold | pass: 13.3 mM, number 1.03, `Id` 1.00 `RUN-S` |
| G04 | hard | GCK GoF (human) | `K_GK` x0.6 | fasting 2-4 mM, `hypo` | hold | pass: 3.16 mM, insulin 1.7x `RUN-S` |
| G05 | hard | K(ATP) GoF strong / mild (human) | `f_ATP` x3.2 / x1.7 | strong: fasting > 7 mM from t = 0; mild: graded, below strong | cal (`nK`) | pass: 10.6 / 5.74 mM `RUN-S` |
| G06 | soft | G05 strong + sulfonylurea | + `gbar_KATP` x0.02 | fasting insulin >= 50% of reference; fasting < 7 mM; incretin gain intact | hold | pass `RUN-V`: 4.76 mM, 7.2 uU/ml, incretin fold 1.66 at 8 mM, M11 2.23 (x0.03: 4.83 mM, 7.1 uU/ml) |
| G07 | info | G05 chronic, then clamp glucose | - | `Id` and `C` fall more than cell number; recover within weeks | hold | untreated strong allele: `Id` 0.48, then progressive cell loss over years `RUN-S`; recovery n/r |
| G08 | hard-q (katp_channels, human severity) | K(ATP) LoF hom (human) | `gbar_KATP` x0.05 | PF > 0.3 at 3 mM; fasting < 3.5 mM | hold | **fail**: 4.73 mM (mouse-like). Carrier (x0.5): 4.92 mM, normal `RUN-S` |
| G09 | hard-q (er_upr, insulin_gene) | Ins2 Akita het (mouse) | `m_frac` 0.25, mouse `k_mut` | `dx7` between day 14 and 42; CHOP >= 2x; cell number < 70% at 12 weeks | cal | with `k_mut` = 26: 9 mM crossed at about week 5, CHOP 10x, number 0.15 `RUN-S`; with 10: no diabetes |
| G10 | hard-q (er_upr) | G09 + Chop-/- | + `chop` 0 | onset delayed 4-14 weeks, not prevented | hold | **fail** in mouse profile: prevented for 1 y (over-rescue). Human analogue: `dx7` unchanged at 0.2 y, `dx11` delayed 0.33 -> 1.2 y `RUN-S` |
| G11 | soft | INS dominant misfolding (human) | `m_frac` 0.5 | diabetes within the first simulated year | hold | pass: 0.19 y; cell number -> 0 `RUN-S` |
| G12 | hard-q (er_upr: PERK arm) | EIF2AK3 hom LoF (mouse) | `perk` x0.02, `init.B0` x0.2 | diabetes within 2-6 weeks although PERK-CHOP is absent | cal | **fail** on timing, right sign `RUN-V`: with the catalog mapping 9 mM is crossed at 9.8 weeks (7.3 / 8.4 / 9.7 mM at weeks 4 / 8 / 12), cell number 0.12 at 12 weeks; without the `init.B0` term at 32.6 weeks, number 0.36 at 12 weeks. Human profile with the catalog mapping: fasting 6.5 mM at 1 y, `dx7` at 2.6 y, `dx11` at 7.0 y, number -> 0; carrier (`perk` x0.81) normal, M11 2.36 |
| G13 | soft | WFS1 hom LoF | `wfs1` 0, `leak` x5, `calp` x2 | human: `dx7` at `REF` within 2-15 y; mouse: no fasting diabetes without a second hit | cal (human size: `leak`) | pass `RUN-V` after raising the leak from x2.5 to x5: human `dx7` at 14.5 y, `dx11` at 14.8 y, cell number 0.82 at 5 y, 0.64 at 10 y, 0 by 20 y; mouse 6.2 mM at 1 y, number 0.78. With x2.5: M11 1.27, no diabetes at S = 1. Carrier (x1.4): normal, M11 2.08 |
| G14 | soft | HNF1A het (human, ensemble) | catalog | normoglycaemic early; onset 10-40 y in most members; sulfonylurea response preserved | cal | **fail** in kind at nominal: 6.4 mM from t = 0, stable `RUN-S` |
| G16 | soft | PDX1 het (human) | catalog | reduced margins; higher hazard under ER stress | hold | M7 1.98, M11 2.14; fasting 5.46 mM `RUN-S` |
| G17 | info | SLC30A8 LoF het | `q_ins` x1.1, sign uncertain | margin increased; confidence `unknown` | - | M11 +0.12 for x1.1 `RUN-S` |
| G18 | hard | G6PC2 null (mouse; human) | `phi_G6PC2` 0 | fasting -5..-20%; fasting insulin within 15% | cal | pass: -10% (mouse), -9% and +12% insulin (human) `RUN-S` |
| G19 | soft | TXNIP null + demand (human) | `txnip` 0 | `M11` above wild type; number higher than control under S >= 4 | hold | pass in direction: M11 3.23 vs 2.27 `RUN-S` |
| G20 | soft | Chop null + demand | `chop` 0 | `M11` above wild type; number >= 1.3x control at matched time under failing demand | hold | weak: M11 +0.18 `RUN-S` |
| G21 | soft | Bim null, Puma null, Bax x0.5 + demand | `bim` 0 etc. | `M11` above wild type | hold | pass: +0.75, +0.71, +0.71 `RUN-S` |
| G22 | hard | one capacity parameter on the same demand | `rep` x0.5 | compensation at S = 4 flips to failure | hold | pass: M11 1.17 vs 2.27; fails at S = 4 `RUN-S` |
| G30 | soft | every `risk_common` allele (ensemble) | catalog | shift of `M11` in units of SD(`M11`) within 0.01-0.25 and within a factor 2 of the liability shift of its odds ratio (1.10 -> 0.05 SD; 1.41 -> 0.16-0.20 SD `RUN-P` sibling calculation) | cal (the multipliers) | n/r |
| G31 | hard | every `risk_common` allele alone | catalog | no `dx7` in the reference individual at S <= 2 | - | n/r; nominal examples shift M11 by 0 to -0.13 `RUN-S` |

### 9.5 Known interactions (`interactions.yaml`; facts `SNIPPET` from the gene sweep unless noted)
| ID | Tier | Pair (profile) | Expected | Metric | Status |
|---|---|---|---|---|---|
| E01 | hard-q (er_upr) | Akita x Chop-/- (mouse) | suppression: delay, not cure | `t_dx7` shift 4-14 weeks; `eps_M > 0` | = G10 |
| E02 | soft | Chop null x demand | suppression | G x E `eps_M > 0` | weak positive `RUN-S` |
| E03 | soft | TXNIP null x demand | suppression; larger mass | `eps_F > 0` | direction ok `RUN-S` |
| E04 | soft | Bim / Puma null or BCL2 up x ER-stress input | lower hazard | hazard ratio | n/r |
| E05 | soft | Pdx1+/- x Bim or Puma null | rescue | `eps_M > 0` | n/r |
| E07 | soft | Irs2 loss x Pdx1 dosage | monotone in Pdx1 dose | sign of `eps` along dosage | n/r |
| E08 | info | Irs2-/- x Foxo1+/- | rescue | `eps_M > 0` | n/r (FOXO1 mapping has a 0.3 sign-flip prior) |
| E09 | hard-q (er_upr: PERK arm) | eIF2a S51A het x high-fat (`M-HFD`) | synergy | `eps_M < 0` | **fail** at one environment `RUN-V`: `K_att` x2 on `M-HFD` gives 6.41 mM at 1 y against 6.35 mM for the wild type (cell number 2.6 vs 2.7): no failure, no visible synergy; margins not computed (mouse) |
| E10 | soft | K(ATP) GoF x Gck+/- | sign epistasis: GCK het protects identity and mass in the GoF background | sign of the GCK effect on `Id`, cell number, `M11` in the GoF background | partial `RUN-S`: with `f_ATP` x2.2, GCK het raises number at 40 y 0.49 -> 0.68, `Id` 0.86 -> 0.96, M11 0.61 -> 0.86; fasting glucose is higher, not lower |
| E11 | soft | polygenic secretory background x HNF1A / HNF4A | earlier onset | shift of onset vs summed common-allele effect | n/r |
| E12 | info | GLIS3 risk x misfolding load | synergy | `eps_M < 0` | n/r |
| E13 | info | WFS1 loss x SERCA / leak partners | synergy inside the ER-Ca loop | `eps_M < 0` | n/r |
| E14 | info | HNF1A + HNF4A double het | worse than either; shared handles -> dose-response pair | `eps_min < 0` | n/r |
| E15 | info | PTPN2 x BACH2 under cytokines | synergy on `M_imm` | `eps` on `M_imm` | n/r |
| E16 | info | demand lesion x secretory lesion (`env.S_mult` x GCK het) | synthetic failure at environment | class | GCK het: `dx7` at S = 2 in 7 y while both singles are non-diabetic `RUN-S` |

Scoring: sign accuracy over the interactions whose loci are mapped and not quarantined, printed with the
mapping-permutation baseline.

### 9.6 Quarantine
If a `hard-q` test fails, every gene whose effects target the module's handles is excluded from headline tables and
shown in a separate "unvalidated mechanism" table with the reason. At the defaults of this document the quarantined
sets are: **PERK arm** (EIF2AK3, EIF2S1, EIF2B1, PPP1R15B: G12 timing, E09), **dominant INS misfolding x CHOP in the
mouse profile** (G10 / E01: complete loss of CHOP prevents instead of delaying; half dosage delays 5.6 -> 15.5
weeks `RUN-V`), **human severity of K(ATP) loss** (G08: direction only). Human results for INS misfolding timing and
HNF1A are labelled "direction only" until G14 passes; WFS1 passes G13 only through a calibrated magnitude
(leak x5) and is labelled "calibrated severity".
In a run directory these are the labels `quarantined`, `direction_only`, `calibrated_severity` of the
`genotypes`, `summary`, `failing_sets` and `confirmation` tables (7.9): a set carries the labels of all its loci
and `quarantined` for a combination-level quarantine it contains. For the human profile the labelled alleles of
the `core` and `anchors` panels are `KCNJ11_lof`, `ABCC8_lof` (quarantined, direction only), `EIF2AK3_lof`
(quarantined, calibrated severity), `PPP1R15B_lof` (quarantined), `WFS1_lof` (calibrated severity), `HNF1A_lof`
and `INS_misfold` (direction only).

### 9.7 Calibration procedure (`calibration/fit.py`; calibration-split rows only)
1. Tier R constants per profile on F02-F04, F08, F09, F11, F12, F15, F16, F18, F27 (bounded least squares on range
   mid-points, `scipy.optimize.least_squares` on log parameters, several Sobol starts).
2. Organism constants on O01-O03 and a reference HbA1c of 5.0-5.5%.
3. Slow constants on S05, S06, S07, S10 / S11 and the hazard target (about 3x baseline after decompensation).
4. Gene-magnitude anchors one at a time, each moving only numbers that list it in `calibrated_by`: G01, G05, G18, G09
   (mouse: `k_mut`, `K_c`, `K_x`, `w_C`), G12 (`p_rep`, `i_4`, `K_att`), G13 human, G14, then G30 for all common alleles.
5. Freeze; write `calibrated_<profile>.yaml` with every changed value tagged `CAL` + test ids + residual; run hold-outs once.
6. Profile likelihood per calibrated constant; non-identifiable constants keep wide priors in the ensemble.
Known identifiability problem: G09 / G10 / G12 / G13 pull on the same few constants (`K_att`, `K_c`, `K_x`, `w_J`, `k_mut`).

---------------------------------------------------------------------------------------------------------------------

## 10. Build units (disjoint file ownership)

Stage 0 is serial. Units in one stage can be built concurrently. `tests/...` files named below belong to the unit.
All `__init__.py` files are created by U0.

| Unit | Stage | Files owned | Depends on | Done when |
|---|---|---|---|---|
| **U0 core-contracts** | 0 | `pyproject.toml`, `README.md`, `src/betacell/__init__.py` and all subpackage `__init__.py`, `provenance.py`, `units.py`, `params.py`, `types.py`, `config.py`, `rng.py`, `cache.py`, `data/params/registry.yaml`, `data/params/profile_human.yaml`, `data/params/profile_mouse.yaml`, `data/environments.toml`, `engine/toy.py`, `tests/conftest.py`, `tests/unit/test_params.py`, `tests/unit/test_types.py` | - | N01 passes; every parameter of section 4 and 8.2 is registered with the defaults, bounds and tags given here; `toy_evaluate` returns an `EvalResult` |
| **U1 fast-reduced** | 1 | `fast/reduced.py`, `fast/exocytosis.py`, `tests/unit/test_reduced.py` | U0 | N09; the behaviour table of 4.1 reproduced to 2 significant figures |
| **U2 fast-ode** | 1 | `fast/iom17.py`, `fast/protocols.py`, `tests/unit/test_iom17.py` | U0 | N10; F01 runs |
| **U3 slow** | 1 | `slow/er.py`, `slow/redox_mito.py`, `slow/fate.py`, `slow/cell.py`, `slow/hours.py`, `tests/unit/test_slow.py` | U0 | N05, N11 (with a stub `FastOut`) |
| **U4 organism** | 1 | `organism/glucose.py`, `organism/environment.py`, `organism/readouts.py`, `tests/unit/test_organism.py` | U0 | N06 with a synthetic `insulin_fn` |
| **U5 genes** | 1 | `genes/schema.py`, `genes/catalog.py`, `genes/genotype.py`, `genes/compose.py`, `genes/sampling.py`, `data/genes/*.yaml`, `tests/unit/test_genes.py` | U0 | N12; `Catalog.lint()` clean; every row of 6.6 present with provenance |
| **U6 screen-core** | 1 | `screen/space.py`, `screen/runner.py`, `screen/store.py`, `screen/epistasis.py`, `screen/controls.py`, `tests/unit/test_screen.py` | U0 (develops against `engine/toy.py`; the evaluation function is injected) | N08, N13, C01, C02 on the toy kernel |
| **U7 validation-harness** | 1 | `validation/registry.py`, `validation/runner.py`, `data/validation/targets.yaml`, `data/validation/interactions.yaml`, `tests/unit/test_validation_harness.py` | U0 | all rows of section 9 entered; scoreboard prints with protocols "not implemented"; calibrator-split guard tested |
| **U8 engine** | 2 | `engine/reference.py`, `engine/kernel.py`, `engine/simulate.py`, `engine/margins.py`, `engine/evaluate.py`, `tests/numerics/test_engine.py` | U0, U1, U3, U4 | N02, N03, N04, N07; reproduces Appendix B.4 (human, K = 1 and K = 3) within 1% on glucose and 0.05 on margins |
| **U9 protocols-audit** | 3 | `validation/protocols_fast.py`, `validation/protocols_slow.py`, `validation/protocols_org.py`, `validation/protocols_gene.py`, `fast/audit.py`, `tests/acceptance/test_fast.py`, `tests/acceptance/test_slow_org.py`, `tests/acceptance/test_genes.py` | U2, U5, U7, U8 | every test of 9.2-9.5 executable; scoreboard meaningful; AUD runs |
| **U10 ensemble-rank** | 3 | `screen/ensemble.py`, `screen/sensitivity.py`, `screen/rank.py`, `tests/unit/test_ensemble.py` | U5, U6, U8 | 64 accepted members (human); PRCC, Morris, Sobol run; ranked tables with quarantine filter |
| **U11 report** | 3 | `report/plots.py`, `report/tables.py`, `report/html.py`, `tests/unit/test_report.py` | U0, U6 | report renders from a toy-kernel run directory |
| **U12 calibration** | 4 | `calibration/fit.py`, `data/params/calibrated_human.yaml`, `data/params/calibrated_mouse.yaml`, `docs/CALIBRATION.md`, `tests/acceptance/test_calibration.py` | U9 | calibration-split hard tests pass or their modules are quarantined with a written reason; hold-out scoreboard frozen |
| **U13 cli-campaign** | 5 | `cli.py`, `configs/*.toml`, `docs/MODEL.md`, `docs/ASSUMPTIONS.md`, `tests/acceptance/test_screen_smoke.py` | U10, U11, U12 | smoke screen (6 loci, 8 members) under 5 min in CI with controls; `core` stage N + E with report |

Optional stage 6 (new files only): Riz 2014 human core, IOM 2.0 mitochondria, closed-loop immune module, IAPP
acceptance tests, meal-resolved check, numba kernel.

Cross-unit rules: U1, U3, U4 never import each other; U8 wires them (`insulin_fn` closure over `tier_r`; `fast_fn`
passed to `simulate_hours`). Additions to the registry go through U0's files. The check prototype
(`spec_proto/kernel.py`) is a line-by-line reference for U1 (function `tierR`), U3 (`er_node`, `cell_alg`),
U4 (`solve_G`) and U8 (`calibrate`, `step`, `run`); it has K = 1 and redoes all rows on a solver fallback, which the
real kernel must not do (per-row selection, N07).

---------------------------------------------------------------------------------------------------------------------

## 11. Assumptions, limitations, risks

### 11.1 Assumptions that carry the results (all `ASSUMED` unless tagged in section 4)
1. The fast layer is summarised by an algebraic two-state (silent / active) average; oscillation pattern has no
   slow-layer consequence.
2. K(ATP) closure is a logistic function of metabolic signal; ATP sensitivity is a horizontal shift.
3. Steady secretion = Ca-gated, metabolically amplified granule supply x release probability from the Chen pools.
4. Glucose sensitivity adapts through one variable with limited authority that senses oxidative flux.
5. ER stress is one scalar burden set by load / capacity with PERK attenuation; adaptive and terminal outputs are
   static functions of it on the day scale.
6. Toxicity is flux-driven (TXNIP and identity: glycolytic flux; ROS: oxidative flux); lipids and cytokines are
   external knobs.
7. Death is a hazard, a Hill function of one priming ratio; cells of a class are exchangeable.
8. Dedifferentiation is reversible, capped, and removes secretion.
9. Adult human replication is low, at most doubles under demand, and its inducible part declines with age; baseline
   turnover 1.3e-4 /day is a modelling choice of the source model, not a measurement.
10. Daily life is two quasi-steady operating points; glucose and insulin are at quasi-steady state.
11. Gene effects are state-independent parameter multipliers or shifts; uncertainty is lognormal and independent.
12. The human profile is the mouse-derived structure with shifted thresholds, turnover and scales.

### 11.2 Limitations to print in every report
- Not a clinical predictor; margins have no validated relation to any measurable index.
- No literature number was checked against a full text; the strongest provenance is author model code.
- Only mechanisms that were put in can interact. IAPP amyloid (off), senescence, immune feedback, development,
  alpha / delta cells, islet coupling are absent.
- Common-variant effects are imposed by calibration to odds ratios; the model does not predict them.
- Mouse-calibrated mechanisms are transferred to the human profile with inflated uncertainty, not with evidence.
- Time-to-diabetes depends on the assumed demand trajectory and is reported only alongside margins.

### 11.3 Risks, in order
| # | Risk | Evidence | Mitigation |
|---|---|---|---|
| 1 | **Gene -> parameter magnitudes** are mostly assumed; at defaults four monogenic anchors fail (G08, G10 mouse, G12 mouse timing, G14) and two pass only through magnitudes calibrated on the anchor itself (G13: WFS1 leak x5; the human EIF2AK3 phenotype: start value `init.B0` x0.2) | `RUN-S`, `RUN-P`, `RUN-V` | two confidence fields, quarantine, effect-size ensemble, parameter-space map as primary deliverable, permutation baseline, calibration stage with its own unit |
| 2 | **Compensation capacity** (`gam_max`, `F_rho`, `c_inf`, store kinetics, `h0`) sets where the tipping point is and which pairs look synthetic; replication x0.5 costs 1.1 log2 units of M11, more than most stress alleles, and makes mass drift to 0.43 in 40 y at S = 1 | `RUN-S` | margins instead of fixed-environment outcomes; these constants are always in the ensemble and in each hit's sensitivity print-out |
| 3 | **Hazard scale** `K_P`: 5.5 gives almost no death under pure demand (BCL-2-family alleles then have no effect on margins); 3.8 gives 3-7x hazard but lets untreated strong K(ATP) gain of function lose all cells over decades, whereas such cells are reported rescuable `SNIPPET` | `RUN-S` (both values run) | `K_P` and `h_max` in the ensemble; calibrate on mass time-course (S12, S13) and on G07; report death and dedifferentiation separately |
| 4 | **Cliff behaviour**: M7 and M11 coincide for the wild type (2.23 / 2.23 at K = 1, 2.17 / 2.17 at K = 3); after `dx7` the untreated system collapses within years (cell number 1.08 at +1 y, 0.65 at +3 y, 0.29 at +5 y, 0.02 at +10 y; hazard up to 13x). **K = 3 does not soften the cliff** `RUN-V`: heterogeneity sits on the hazard half-point, but the tipping point is the secretory loop (adaptation saturated -> flux up -> store and identity down), which all classes share; K = 3 moves margins by at most 0.09 against K = 1 and costs 1.95x | `RUN-S`, `RUN-V` | run nominal stages with K = 1 and keep K = 3 / 7 for confirmation of hits; heterogeneity on a secretory constant (store or adaptation authority) is the candidate fix and is not specified here; S12 as a calibration target; treatment clamps available for hits |
| 5 | **Redox-mitochondria loop gain** is close to 1: antioxidant x0.7 costs 1.0 log2 units and antioxidant x mitophagy gives `eps_M` -1.7; with ROS driven by glycolytic flux the loop ran away | `RUN-S` | hybrid flux drivers (decision 5); `d_mito`, `delta_M`, `n_N` in the ensemble; over-coupling banner |
| 6 | **Tier R is not derived from Tier F at the K(ATP) stage**, and Tier F itself misses three targets (conductance scale, dynamic range, continuous spiking) | `RUN-P` | calibrate Tier R on data, audit signs, register Tier F misses as expected failures; a re-tuned electrical model is the most valuable follow-up |
| 7 | **PERK arm**: right sign only because of two assumed dependences (replication, part of adaptive induction); timing wrong in the mouse profile | `RUN-S` | quarantine until G12 passes; candidate next step: postprandial peak load |
| 8 | **Threshold artefacts in epistasis** on fixed-environment read-outs | `RUN-P` | `eps_M` headline, explicit "synthetic at environment" class, agreement across nulls |
| 9 | **Stiffness of the adaptation loop and of the store**: an explicit `gamma` update silently corrupts every result at steps of 2 days or more; an explicit store update corrupts every post-decompensation result at 5-day steps (`t_dx11` off by up to 2.1 y, protective alleles overstated) | `RUN-S`, `RUN-V` | both linearly implicit steps are part of the kernel contract; tests N03, N04 |
| 10 | **Identifiability**: about 110 constants, about 30 calibration targets | - | history-matching ensemble instead of a best fit; profile likelihoods; PRCC drivers; `single_assumption` flag |
| 11 | **Untested parts**: Tier F additions and the audit `AUD`, K = 7, mouse margins, the ensemble filter, the IAPP module and triples were not run. Run by the validation prototype: K = 3 (cost factor 1.95), hours mode, 4-process scaling of a nominal singles + pairs screen (Appendix B.2) | `RUN-V` | budget has head-room before the core campaign exceeds a day (7.5); chunked design scales to a cluster unchanged |
| 12 | **Catalog provenance**: mechanisms are digest-level or recalled; ClinGen and effector-gene tiers were not available | gene sweep | provenance and confidence mandatory in the schema; the catalog is data and can be corrected without code changes |

---------------------------------------------------------------------------------------------------------------------

## Appendix A. Check runs of the merged kernel (`RUN-S`) - HISTORICAL, pre-validation defaults

**Status of this appendix.** Everything below was produced by the spec author's prototype with the defaults that
preceded the validation run: plateau law `PF = 1 - exp(-D_+/3.5)`, `g_Kbg = 0.02`, `isr_scale` 1/382 (human) and
3/307 (mouse), explicit store update, WFS1 biallelic leak x2.5, no EIF2AK3 start-value term. The validation
prototype reproduced A.1 and A.2 with those defaults to the printed digits (so they document the earlier model
faithfully), then changed the model as listed in B.1. **Regression targets for the implementation are in
Appendix B, not here.** A.1-A.4 are kept because the design decisions of section 2 cite them.

Scripts: `/tmp/claude-0/-home-user/401f2697-cd68-55dc-88f9-2ec89f1f6e63/scratchpad/design/spec_proto/`
(`kernel.py` model; `t_ref.py`, `t_drift.py`, `t_drift2.py`, `t_diag.py`, `panel.py`, `t_handles.py`, `t_mouse.py`,
`t_pairs.py`, `t_final.py`). One class (K = 1), nominal constants of section 4, 5-day steps (human), 0.5-day steps
(mouse), linearly implicit `gamma`. Differences from the specification: K = 1; `exec`, IAPP and hours mode absent;
all rows redone on a solver fallback; capacity threshold relative to the reference constant as specified.

### A.1 Wild type on the demand ladder (human, 10-y ramp from age 20, 40-y horizon; final defaults)
| S_target | 1 | 1.41 | 2 | 2.83 | 4 |
|---|---|---|---|---|---|
| fasting glucose at 40 y (mM) | 5.00 | 5.09 | 5.18 | 5.26 | 5.38 |
| fasting insulin at 40 y (uU/ml) | 6.8 | 9.4 | 13.0 | 18.1 | 24.9 |
| cell number at 40 y | 1.00 | 1.10 | 1.30 | 1.58 | 1.86 |

Log-log slope of insulin against resistance 0.94. Margins by ladder + bisection: `M7 = 2.20`, `M11 = 2.27`.
At `S_target = 5.66`: `dx7` at 8.8 y, `dx11` at 13.0 y; around `dx7` (-3, -1, +1, +3, +5, +10, +15 y): glucose 5.6,
6.3, 9.6, 10.7, 11.5, 13.2, 14.1 mM; insulin 16.9, 20.6, 16.2, 12.3, 9.2, 3.6, 1.1 uU/ml; cell number 1.07, 1.12,
1.12, 0.95, 0.75, 0.31, 0.10; `Id` 1.00, 0.98, 0.66, 0.58, 0.55, 0.50, 0.49; store 0.37, 0.23, 0.16, 0.15, 0.14,
0.14, 0.14; hazard 1.0, 1.1, 2.8, 3.7, 4.4, 6.0, 6.8 x baseline; replication 1.5-1.6 x baseline.
At `S_target = 8`: `dx7` at 7.3 y, `dx11` at 9.2 y. With `K_P = 5.5` and all toxicity on oxidative flux (an earlier
variant) the same ladder gave `M7 = 2.33`, `M11 = 3.30`, hazard only 1.4-1.5x baseline after decompensation and no
loss of cell number: that is why `K_P` was lowered to 3.8.

### A.2 Single-lesion panel (human; G = fasting glucose at S = 1 after 1 y; B, Id at 40 y, S = 1)
| Lesion (handle change) | M7 | M11 | G (mM) | I (uU/ml) | B | Id | Comment |
|---|---|---|---|---|---|---|---|
| wild type | 2.20 | 2.27 | 5.00 | 6.8 | 1.00 | 1.00 | |
| `v_GK` x0.7 | 0.70 | 3.45 | 6.83 | 4.7 | 1.00 | 1.00 | regulated set-point, no loss |
| `v_GK` x0.5 | < -1 | 2.39 | 9.89 | 2.7 | 1.01 | 1.00 | too severe for GCK-MODY: the 0.70 is a calibrated number |
| `v_GK` x0.05 | < -1 | < -1 | 13.3 | 0.6 | 1.03 | 1.00 | diabetic from t = 0 without cell loss |
| `K_GK` x0.6 | 1.48 | 1.48 | 3.16 | 11.4 | 1.25 | 1.00 | hypoglycaemia; fails under demand |
| `f_ATP` 1.7 | 1.77 | 1.92 | 5.74 | 5.8 | 0.91 | 0.99 | mild |
| `f_ATP` 2.2 | -0.39 | 0.61 | 6.74 | 4.7 | 0.49 | 0.86 | `dx7` at 18 y, progressive |
| `f_ATP` 3.2 | < -1 | < -1 | 10.6 | 2.2 | 0.00 | 0.48 | diabetic from t = 0; `dx11` at 2.7 y |
| `f_ATP` 3.2 + `gbar_KATP` x0.03 | 2.02 | 2.11 | 4.86 | 7.0 | 1.00 | 1.00 | sulfonylurea rescue |
| `gbar_KATP` x0.05 / x0.5 | 2.23 / 2.23 | 2.30 / 2.27 | 4.73 / 4.92 | 7.3 / 6.9 | 1.02 / 1.01 | 1.00 | too mild for human hyperinsulinism; carrier normal |
| `phi_G6PC2` 0 | 2.05 | 2.05 | 4.54 | 7.6 | 1.03 | 1.00 | -9% fasting glucose |
| `m_frac` 0.5 | < -1 | < -1 | 14.5 | 0.0 | 0.00 | 0.45 | `dx7` at 0.19 y; CHOP 18x; hazard 105x |
| `m_frac` 0.5 + `chop` 0 | < -1 | < -1 | 10.9 | 2.0 | 0.00 | 0.46 | `dx7` unchanged, `dx11` 0.33 -> 1.21 y, hazard 16x |
| `m_frac` 0.25 | -0.42 | -0.39 | 5.17 | 6.5 | 0.00 | 0.46 | `dx7` at 16 y at S = 1 |
| `f_mis` x2 | 1.45 | 1.45 | 5.02 | 6.8 | 0.96 | 1.00 | store 0.63 |
| `chop` 0 | 2.23 | 2.45 | 5.00 | 6.8 | 1.03 | 1.00 | |
| `txnip` 0 | 2.39 | 3.23 | 5.00 | 6.8 | 1.00 | 1.00 | protective under demand |
| `bim` 0 / `puma` 0 / `bax` x0.5 | 2.23 | 3.02 / 2.98 / 2.98 | 5.00 | 6.8 | 1.00 | 1.00 | protective under demand |
| `bcl2` x0.7 / `mcl1` x0.7 / `bclxl` x0.7 | 2.17 | 2.20 | 5.00 | 6.8 | 1.00 | 1.00 | |
| `perk` x0.02 | 0.36 | 0.73 | 5.23 | 6.4 | 0.26 | 0.89 | slow loss of cell number; `dx7` only under demand |
| `perk` x0.5 / x0.81 | 2.23 / 2.27 | 2.30 / 2.36 | 5.07 / 5.02 | 6.7 / 6.8 | 0.72 / 0.96 | 1.00 | the catalog uses 0.81 for carriers |
| `wfs1` 0, `leak` x2.5, `calp` x2 | 1.17 | 1.20 | 5.02 | 6.8 | 0.84 | 1.00 | mouse-like |
| `serca` x0.6 / `leak` x1.3 / `fold` x0.6 / `bip` x0.7 | 2.02 / 2.14 / 1.89 / 1.92 | 2.05 / 2.17 / 1.89 / 1.92 | 5.01 | 6.8 | 0.98-0.99 | 1.00 | |
| `export` x0.3 | 0.23 | 0.30 | 5.69 | 5.8 | 0.97 | 1.00 | store 0.05 |
| `K_att` x0.3 / x3 | 1.45 / 2.45 | 1.48 / 2.48 | 5.07 / 5.11 | 6.7 / 6.6 | 1.02 / 0.98 | 1.00 | over-attenuation depletes the store |
| `aox` x0.7 / `nrf2` x0.5 | 1.23 / 1.92 | 1.27 / 1.92 | 5.74 / 5.26 | 5.8 / 6.4 | 0.89 / 0.99 | 0.96 / 1.00 | redox-mitochondria loop |
| `q_mph` x0.5 | 1.98 | 2.11 | 5.00 | 6.8 | 1.00 | 1.00 | |
| `mt` x0.8 / x0.76 | 1.80 / 1.33 | 2.27 / 2.27 | 6.13 / 6.45 | 5.3 / 5.0 | 0.99 / 0.98 | 1.00 | set-point-like |
| `rep` x0.5 / x0.9 | 0.98 / 2.11 | 1.17 / 2.14 | 5.01 / 5.00 | 6.8 | 0.43 / 0.85 | 1.00 | drift of number at baseline turnover |
| `proc` x0.3 | 0.61 | 0.64 | 5.99 | 5.5 | 1.85 | 1.00 | expansion compensates at S = 1 |
| `q_ins` x0.82 / x1.1 | 1.95 / 2.33 | 2.02 / 2.39 | 5.07 / 4.98 | 6.7 / 6.8 | 1.06 / 1.00 | 1.00 | |
| `v_HK` 0.15 | 1.73 | 1.73 | 3.24 | 11.1 | 1.22 | 1.00 | hypoglycaemia |
| `V_glut` x0.05 / x0.5 | 1.52 / 2.20 | 3.17 / 2.33 | 6.45 / 5.12 | 5.0 / 6.6 | 1.00 | 1.00 | heterozygote silent |
| `g_Kbg` x3.6 / x15 | 2.11 / 1.64 | 2.17 / 1.64 | 5.03 / 5.16 | 6.8 / 6.5 | 1.00 / 0.99 | 1.00 | weak at default |
| `g_Ca` x0.85 / x1.3 | 2.14 / 2.20 | 2.20 / 2.20 | 5.07 / 4.93 | 6.7 / 6.9 | 1.00 | 1.00 | |
| `exo` x0.8, `prime` x0.8, `amp_gain` x0.8, `a_inc` x0.85, `gi_tone` +0.05, `ca_sens` x0.7, `g_Kv` x0.85, `xbp1` x0.7, `ire1` x1.5, `atf6` x0.1, `erad` x0.6, `id_frag` x2, `f_ATP` 1.04 | 2.08-2.20 | 2.08-2.27 | 4.99-5.09 | 6.7-6.8 | 1.00-1.02 | 1.00 | small or no margin effect at these sizes |
| HNF1A het mapping (6.6) | 1.52 | 3.45 | 6.39 | 5.0 | 1.01 | 1.00 | GCK-like from t = 0 (G14 not reproduced) |
| PDX1 het mapping (6.6) | 1.98 | 2.14 | 5.46 | 6.1 | 1.01 | 1.00 | |
| `f_ATP` 2.2 + `v_GK` x0.7 | < -1 | 0.86 | 9.36 | 3.0 | 0.68 | 0.96 | vs 0.49 / 0.86 without the GCK allele (E10) |

### A.3 Mouse profile (defaults; `k_mut` = 26; fasting glucose in mM at weeks 1, 4, 8, 12, 26, 52)
These runs used the human event thresholds (7.0 / 11.1 mM, 90 d); statuses in section 9 are read off the glucose
trajectories against the mouse thresholds of 4.4.

| Genotype | Glucose | Cell number at 12 / 52 weeks | Note |
|---|---|---|---|
| wild type | 6.0 throughout | 1.00 / 1.00 | exact fixed point |
| `v_GK` x0.7 | 8.1 stable | 1.00 / 1.01 | +35% |
| `m_frac` 0.25 (Akita-like) | 6.1, 8.3, 11.2, 13.3, 14.3, 14.5 | 0.15 / 0.00 | CHOP 0.16 at week 4 (10x) |
| same + `chop` 0 | 6.1, 6.5, 6.7, 6.7, 6.6, 6.5 | 1.02 / 1.10 | over-rescue (G10 fails) |
| `perk` x0.02 | 6.0, 6.2, 6.5, 6.6, 7.4, 12.8 | 0.36 / 0.05 | too slow (G12) |
| `perk` x0.81 | 6.0 throughout | 0.97 / 0.94 | carrier |
| `wfs1` 0, `leak` x2.5, `calp` x2 | 6.0-6.1 | 0.92 / 0.88 | mild |
| `phi_G6PC2` 0 | 5.4 | 1.08 / 1.14 | -10% |
| remove 60% / 90% at t = 0 | 6.2 -> 6.0 / 10.5, 8.1, 6.7, 6.4, 6.1, 6.0 | 0.82 / 0.99 ; 0.65 / 0.98 | regeneration |
| `f_ATP` 3.2 | 8.2 -> 10.0 | 0.96 / 0.81 | |

### A.4 Other runs (human)
- Removal of cells at S = 1: 50% -> fasting 5.21 (1 month), 5.31 (1 y), 5.28 (5 y), number 0.50 -> 0.54 in 5 y;
  70% -> 5.5-6.0 mM; 80% -> 9.9 mM at 1 y; 85% -> 11.4 mM at 1 y.
- Immune pressure at S = 1: E 0.2 -> `dx7` at 9.0 y; 0.4 -> 3.9 y; 0.8 -> 1.3 y. Lipid load 0.3 / 0.6: fasting 5.12 /
  5.25 mM, no failure in 20 y.
- Pairs of 9 sub-clinical handle changes (misfolding x2, SERCA x0.6, antioxidant x0.7, mitophagy x0.5, replication
  x0.7, CHOP null, BCL2 x0.7, GCK x0.85, folding x0.7). Singles on M11: -0.81, -0.22, -1.00, -0.16, -0.53, +0.19,
  -0.06, +0.44, -0.25. `eps_M` on M11: 23 of 36 within +-0.1; below -0.25: antioxidant x mitophagy -1.69, misfolding
  x antioxidant -0.41, misfolding x folding -0.34, misfolding x SERCA -0.34; above +0.25: CHOP null x GCK x0.85 +0.34.
- Numerics (run on the earlier variant with `K_P = 5.5`; the scheme is unchanged since): explicit `gamma` update
  stable at 0.5 and 1-day steps, period-2 oscillation at 2 and 5-day steps.
  Linearly implicit update at 1, 2.5, 5-day steps: 40-year states identical to 3 significant figures, event times
  within 0.02 y of the 0.5-day run. Cost 4.5-4.9 us per trajectory-step at batch 4000.
- An intermediate variant with all toxicity driven by glycolytic flux gave wild-type margins of 2.08 and made
  antioxidant x0.7 diabetic at S = 1 within 16 y (runaway loop); it was rejected in favour of the hybrid drivers.

---------------------------------------------------------------------------------------------------------------------

## Appendix B. Prototype validation results (`RUN-V`)

### B.0 What was built and how to rerun it
Directory `/tmp/claude-0/-home-user/401f2697-cd68-55dc-88f9-2ec89f1f6e63/scratchpad/design/proto/` (scratch code, not
project code). Everything was written from the text of this document; `spec_proto/` was read only to settle
ambiguities (the one found is the `J_th` / `K_TJ` note in 4.1).

| File | Content |
|---|---|
| `model.py` | Tier R (4.1), organism solve (4.4), reference normalisation (4.6), slow algebra (4.3), kernel step with K classes (4.7), events, `dx7` / `dx11`, margins (5.3). Switches `pf_law="exp"` and `C_update="euler"` restore the pre-validation behaviour for comparison |
| `tierF.py`, `tf_tol.py` | 17-state Tier F model (4.2), staircase, tolerance and solver comparison |
| `t08_hours.py` | hours mode (4.3.6) |
| `genes.py` | 71 alleles of 6.6 (68 with a screen zygosity) and the composition rule for them |
| `t01`-`t13`, `t07_screen.py`, `t07_analyze.py` | checks; outputs in `out_t*.txt`, `panel_K*.txt`, `screen_K*_analysis.txt`, `tf_stair*.jsonl`, `tf_tol.jsonl`; results with the pre-validation plateau law in `old_law/` |

Not implemented in the prototype: the registry / catalog software, sampling, ensemble, IAPP module, Tier F additions,
the audit `AUD`, mouse margins, triples. "Not run" below always means one of these.

### B.1 Changes made to the specification by the validation run
Every change is marked `CALIBRATED: <reason>` where it occurs. Nothing here is literature-derived.

| # | Where | Before | After | Why (measured) |
|---|---|---|---|---|
| 1 | (R5) plateau law | `PF = 1 - exp(-D_+/D_s)`, `D_s` 3.5 | `x = D_+/D_sat`, `PF = clip(x - sp(x - 1, w_sat), 0, 1)`, `D_sat` 5.6, `w_sat` 0.05 | PF saturated at 0.67: no continuous activity at high glucose (F05). Now 0.989 (mouse) / 0.994 (human) at 25 mM with F02-F04, F11, F12, F15, F16, F27 still inside their windows |
| 2 | `fast.g_Kbg` | 0.02 | 0.002 | the background conductance capped `D` at `ln(1/g_Kbg)` = 3.9 < `D_sat` |
| 3 | `fast.isr_scale` | 1/382, 3/307 | 1/586.222, 3/451.632 | derived constant; recomputed so that GF(16.7 mM) = 1 / 3 |
| 4 | store update (4.7 step 4) | explicit Euler | linearly implicit in the loss terms | period-2 instability at 5-day steps after decompensation; `t_dx11` wrong by up to 2.1 y, BIM-null M11 4.17 instead of 3.11 |
| 5 | cell-number bookkeeping (4.7 step 4) | `D_cum += h B dt` | exact integral with `expm1`; new bookkeeping state `births` | N11 closed to 4.5e-7 only; now 2e-15 |
| 6 | `slow.tau_U_h` | 1 h | 0.2 h | S02: eIF2a-P half-time 2.9 h -> 0.86 h, CHOP 10.1 h -> 6.2 h |
| 7 | `WFS1_lof` hom, `fast.leak` | x2.5 | x5 | G13 human: no diabetes at S = 1 -> `dx7` at 14.5 y; mouse stays non-diabetic |
| 8 | `EIF2AK3_lof` hom | `perk` x0.02 | plus `init.B0` x0.2 (developmental) | human analogue of G12: slow decline without diabetes -> `dx7` at 2.6 y. Mouse timing still fails, and the diabetes is carried by the start value, not by the PERK lesion (B.7 item 2) |
| 9 | drug clamps (4.5) | sulfonylurea `gbar_KATP` x0.03, diazoxide `f_ATP` x5 | x0.02, x10 | F21 mouse (PF 0.27 -> 0.34), F20 human (2.7x basal -> 0.97x) |
| 10 | `IMM` ladder | `log2 E` -4..0 | -6..0 | the wild type already fails at 2^-4 |
| 11 | epistasis classes (7.6) | `synergistic` = `eps_M < -tau` | additionally pair worse than its worse single; new class `diminishing` | 35 of 57 strongly negative pairs are ceiling effects among protective or set-point alleles |
| 12 | Tier F protocol and tests (4.2, F02, N10, 7.8) | 20 min discard; threshold = lowest PF > 0.05; identities at all levels; audit staircase to 20 mM | 80 min per level, last 30 min; threshold = lowest level above which PF stays > 0.05; identities 4.5-13 mM; staircase to 13 mM | 4-min bursts and 20-min pool relaxation; activity window at 4 mM; `F6P` unbounded above 13 mM |
| 13 | N03 tolerances | `t_dx7` within 0.05 y | `t_dx7` 0.06 y, `t_dx11` 0.10 y, against the fully explicit 0.5-day run | measured 0.048 / 0.084 y at 5-day steps |
| 14 | test splits | F05, S02, F20, F21 hold-out | calibration | they were used to set constants; they are no longer evidence |
| 15 | clarifications | - | `J_th`, `K_TJ` are reference constants (4.1); hours-mode start state and per-point substitutions (4.3.6); renal cap of fasting glucose (4.4); range of the Ca-overload term (4.3.4); nominal stages use K = 1 (7.5, 4.8) | ambiguities met while implementing |

Later corrections that are not part of the validation run - the converged (R1), the 3 mM row of the Tier F
table, the `eps_F` floor, the class decision table, labels, the confirmation stage and the screen gate - are
listed in 8.4.1 with their before / after numbers.

Effect of changes 1-4 on the earlier reference numbers (human, K = 1; `RUN-S` -> `RUN-V`): wild-type M7 / M11
2.20 / 2.27 -> 2.23 / 2.23; GCK het 6.83 -> 6.82 mM, M11 3.45 -> 3.30; KCNJ11 strong 10.6 -> 10.75 mM; K(ATP) loss
hom 4.73 -> 4.69 mM; `INS_misfold` `dx7` 0.19 -> 0.32 y; BIM-null M11 3.02 -> 3.11; TXNIP-null 3.23 -> 3.17;
HNF1A het M11 3.45 (`RUN-S`, which did not apply the renal-threshold rule of 5.2) / 2.61 (validation prototype with
the pre-validation law and that rule) -> 2.02 (the largest shift; cause not analysed); demand ladder at 40 y 5.00 / 5.09 / 5.18 / 5.26 / 5.38 -> 5.00 / 5.09 / 5.17 / 5.24 / 5.34 mM.

### B.2 Runtime, solver and tolerance recommendations (4 CPUs, Python 3.13, numpy 2.5, scipy 1.18)

| Item | Measured |
|---|---|
| Tier R evaluation | 0.15-0.17 us per (row, operating point), batch 8000 (two-pass (R1); the implementation with the converged (R1): 0.18-0.20 us at batch 4000, +10-20%) |
| Kernel step, K = 1 / K = 3, per trajectory-step | batch 4000: 5.8 / 11.4 us; 1000: 7.3 / 14.6 us; 100: 33 / 40 us; 10: 270 / 280 us; 1: 2.0 / 2.5 ms |
| One slow simulation (40 y, 2920 steps of 5 d) | 17 ms (K = 1) / 33 ms (K = 3) per row in a batch of 4000; 6-7 s for a single row alone; mouse 1 y (730 steps of 0.5 d), single row: 1.7 s |
| One genotype evaluation (20 trajectories: ladder 12 + bisection 8) | 0.131 s wall on 4 processes at K = 1, 0.285 s at K = 3 (0.52 s / 1.13 s worker time); a batch of 33 genotypes alone: 1.5 s (K = 1) / 2.0 s (K = 3) per genotype |
| Nominal screen, 68 loci, 2344 evaluations | 306 s (K = 1), 668 s (K = 3) wall on 4 processes |
| Extrapolated full `core` pairwise screen (3,158 evaluations) | 7 min (K = 1), 15 min (K = 3) on 4 processes |
| Extrapolated exhaustive `core` triples (79,079 evaluations) | 2.9 h (K = 1), 6.3 h (K = 3) on 4 processes |
| Extrapolated ensemble stage (53,700 evaluations) | 2.0 h (K = 1), 4.3 h (K = 3) on 4 processes |
| One fast simulation, Tier F, LSODA 1e-6 / 1e-9, pure-Python right-hand side | silent: 3 s per 60-80 simulated min; bursting: 40-64 s per 80 simulated min (47 s per 60 min at 11 mM) |
| Tier F staircase, 16 levels x 80 min | about 11 CPU-minutes in total (run as 4 parallel processes) |
| Hours mode, one 96 h protocol | 0.05-0.2 s (300-720 right-hand-side calls) |
| Bridge fast -> slow | no table and no interpolation: Tier R is evaluated in closed form inside every organism solve (about 19 Tier R calls per kernel step: two 4-iteration Newton solves with finite-difference slopes plus the `Sec11` call). `PF`, `GF`, `c`, `c_er`, `Tr` are smooth and monotone in glucose (checked on a 0.5 mM grid, 1-30 mM, both profiles) |

Recommendations:
- **days mode**: fixed 5-day grid (human), 0.5-day (mouse), linearly implicit `gamma` and store updates, exact
  exponential relaxation elsewhere. Use 2.5-day steps for confirmation of hits (event times then within 0.021 /
  0.042 y of the reference on the wild-type ladder and within 0.08 y for genotypes failing at a fixed
  environment, 4.7; the screen runner does this in its stage `C`, 7.8). Never 10-day steps. Never an explicit `gamma` or store update at steps above 1 day.
- **organism solve**: Newton as specified is sufficient; all bisection fall-backs occurred in the first two steps of
  a trajectory (cold start; 96 fall-back rows in 400 steps of a 240-row batch, none after step 2; 0.003% of
  row-solves over whole runs). Start step 0 from `(G_fast_ref, G_fed_ref)`.
- **Tier F**: LSODA `rtol 1e-6, atol 1e-9`; `max_step` is unnecessary; `1e-4 / 1e-7` already gives PF to 4e-4 and is
  1.6x faster; BDF and RK45 give identical statistics 3x and 8x slower.
- **hours mode**: LSODA `1e-6 / 1e-9`.
- **batching**: keep batches at or above about 1000 rows; below 100 rows Python overhead dominates (5-50x slower per
  row). Bisection rounds should batch all genotypes of a chunk together (as specified).
- **K**: K = 1 for nominal stages; K = 3 for the ensemble stage and hits.

### B.3 Acceptance scoreboard at the defaults of this document
p = pass, f = fail, n/r = not run. Human profile unless stated; K = 1 unless stated.

| Test | Result | Measured |
|---|---|---|
| N02 | p | max deviation of any state from 1 after 40 y: 5.7e-13 (K = 1 and K = 3); mouse 1 y: 6.5e-12 |
| N03 | p | 5-day vs explicit 0.5-day: `t_dx7` 0.048 y, `t_dx11` 0.084 y; 40-year states equal to 4 figures; wild-type margins 2.23 (2.5-day) vs 2.23-2.25 (5-day, 4-6 bisection rounds). Failing genotypes at `REF` (implementation, K = 1, 3, 7): up to 0.140 y at 5-day steps, 0.071 y at 2.5-day steps (4.7) |
| N04 | p | explicit `gamma`, 5-day steps: reference oscillates 3.91-6.28 mM; 2-day steps 4.49-5.54 mM |
| N05 | p | max difference 9e-14 at 5.5 / 11 / 25 mM |
| N06 | partly | zero secretion gives 14.511 mM = analytic renal-limited value; fall-backs 0.003% of row-solves; Newton-bisection agreement to 1e-8 n/r |
| N07 | p (batch of 7) | bitwise identical alone and inside a batch of 7; batch of 2000 n/r |
| N09 | p | PF, GF monotone; `gbar_KATP -> 0`: PF 0.9947 at 1, 5 and 20 mM; `f_ATP` x100: PF 1e-4; `kfus` = chain steady state (0.016459, 0.440833); `eta` = two-pool steady state (0.849767, 0.856865) |
| N10 | p | open-fraction table 113.7 / 127.1 / 144.0 / 169.3 / 261.4 pS; identities within 0.3% at 4.5-5.5 and 9-13 mM, up to 2.3% at 6-8 mM (window effect); 3 mM row with the stated protocol: `ISR_F` 54.9 (4.2) |
| N11 | p | bookkeeping 2e-15; finite at `perk = 0` (U 1.51, 5.25 mM) |
| N01, N08, N12, N13, C01-C03 | n/r | software units not in the prototype |
| F01 (F) | p | 3 mM: mean V -64.0 mV, range -65.2..-61.6, no spikes |
| F02 | p | R: threshold 6.35 mM (mouse); F: 6 mM |
| F03 | p | human threshold 3.90 mM, 2.45 mM below mouse |
| F04 | p (R); F at the edge | R mouse 7 / 9 / 11 / 15 mM: 0.129 / 0.406 / 0.628 / 0.893 (8 mM: 0.271). F: 0.223 / 0.235 / 0.298 / 0.330 |
| F05 | p (R); f (F) | R 0.989 mouse, 0.994 human; F 0.333 |
| F06 (F) | p (slow mode) | 238 s at 11 mM |
| F07 (F) | partly | spike peak -20.9 mV (window -30..0); threshold n/r |
| F08, F09 (R, mouse) | p | 3.93 nS at 0 mM; ratio 0.113 (human profile: 3.33 nS, 0.162) |
| F11 | p | human 0.061 -> 0.242 (11 mM), 0.249 uM (16.7 mM): 4.0-4.1x; mouse 0.060 -> 0.179, 0.239 uM |
| F12 | p | human 134 -> 418 uM; mouse 132.5 -> 320 uM (Tier F: 134 -> 423 uM) |
| F15 | p | mouse EC50 12.16 mM, n 4.85, GF(16.7)/GF(3) 70.8 |
| F16 | p (n at the edge) | human EC50 8.48 mM (3.7 mM below mouse), n 4.96, maximal rate 0.33 of mouse |
| F20, F21 (R) | p after change 9 | see 9.2 |
| F24, F25 (R) | p | ER Ca 2.1% of control, cytosolic Ca unchanged; secretion 5.4% / 5.9% of control |
| F27 | p | 1.66x (mouse), 1.71x (human) at 11 mM; 1.000 / 1.004 at 3 mM |
| F28 | p | `f_ATP` x1.7: threshold 6.35 -> 9.90 mM (mouse), 3.90 -> 6.60 mM (human) |
| F13, F17, F22, F23, F08F, F09F, AUD, F20-F25 on Tier F | n/r | |
| S01 | p | half-times eIF2a-P 0.86 < XBP1s 2.1 < ATF4 3.7 < CHOP 6.2 < BiP 9.5 h < hazard about 14 h |
| S02 | p after change 6 | 0.86 h; 6.2 h; hazard 1.00x at 2 h, 37x at 24 h |
| S03 | p | all markers within 9% of baseline at 24 h |
| S05 | p | S = 2 at 40 y: `Bp` 1.04, hazard 1.001x, fasting 5.17 mM, cell number 1.31 |
| S06 | f at defaults | baseline 0.052% dead per 96 h (window 0.2-1.5%: needs `lambda_vitro` 4-30); 25 mM / 5.5 mM dead ratio 6.7 (window 1.5-4) |
| S07 | f at defaults | `FFA = 1`: hazard 1.5x at 24-48 h, 1.2x at 96 h (window 2-9x) |
| S10 | p | `rho = h = 1.3e-4` /day, drift 0 |
| S12 | partly | S = 5.66: number deficit against the S = 4 run 6% at +1 y, 46% at +3 y, 77% at +5 y, 98% at +10 y after `dx7` (window 20-65%, "still falling": too steep after about 4 y) |
| S13 | partly | hazard 4.6x at +1 y, 8.7x at +3 y, 11x at +5 y, 13x at +10..15 y (window 2-10x) |
| S14 | p | replication 1.34-1.62x |
| O01 | p | 5.00 mM; 6.79 uU/ml; HOMA-IR 1.51; HOMA-B 91%; fed 5.38 mM; HbA1c estimate 4.86% |
| O02 | p | S 1.41 / 2 / 2.83 / 4: 5.09 / 5.17 / 5.24 / 5.34 mM; insulin 9.4 / 13.1 / 18.2 / 25.1 uU/ml; slope 0.945 |
| O03 | p | M7 = M11 = 2.23 (K = 1), 2.17 (K = 3): the wild type compensates up to S = 4.7 and fails above |
| O04 | p (reference) | 50% removal: +0.19 mM at 1 month, +0.30 at 1 y, +0.26 at 5 y; number 0.50 -> 0.54 in 5 y; ensemble part n/r |
| O05 (mouse) | p | 60% removal: 6.8 mM at once, 6.2 at week 3, 6.0 at 1 y; 90%: 8.1 mM at once, 9.1 at week 3 (the sustained run above 9 mM starts at 0.9 weeks), 6.9 at week 7, 6.0 at 1 y as cell number regrows to 0.97 |
| O06 | p | fasting at 1 y: 5.90 (70% removed), 6.59 (75%), 9.54 (80%), 11.5 mM (85%): 7.0 mM between 75 and 80% |
| O07 | p | E 0.2 / 0.4 / 0.8: `dx7` at 9.5 / 4.1 / 1.4 y; ladder 2^-4 .. 2^0: `dx11` at 39.8 / 18.1 / 8.4 / 3.6 / 1.2 y; no failure at 2^-5 and below |
| O08 | p | S = 5.66: insulin 1.9 / 2.5 / 3.2x reference at -5 / -3 / -1 y; 5.55 / 6.19 / 9.25 / 11.7 mM at -3 / -1 / +1 / +3 y; number 1.14 at onset (no deficit) |
| G01 | p | 6.82 mM stable for 40 y, cell number 1.00, M7 0.70 vs M11 3.30 |
| G02 (mouse) | p | 7.6-7.7 vs 6.0 mM (+27%) |
| G03 | p | 13.0 mM from t = 0, number 1.03, `Id` 1.00 |
| G04 | p | 3.15 mM, insulin 1.7x |
| G05 | p | strong 10.75 mM from t = 0 (then number -> 0, `Id` 0.48, `dx11` at 2.2 y); mild 5.76 mM, M11 1.95 |
| G06 | p | 4.76 mM, 7.2 uU/ml, incretin fold 1.66 |
| G08 | f | 4.69 mM (target < 3.5); PF at 3 mM with `gbar_KATP` x0.05: n/r |
| G09 (mouse) | p | 9 mM crossed at 5.6 weeks (39 days); CHOP 10.6x at week 3; cell number 0.18 at week 11 |
| G10 / E01 (mouse) | f | `chop` 0: no diabetes for 1 y (6.6-6.75 mM); `chop` x0.5: onset delayed 5.6 -> 15.5 weeks |
| G11 | p | `dx7` at 0.32 y, `dx11` at 0.48 y, number -> 0 |
| G12 (mouse) | f | 9.8 weeks with the catalog mapping (window 2-6); 32.6 weeks without the start-value term |
| G13 | p after change 7 | human `dx7` 14.5 y; mouse 6.2 mM |
| G14 | f (nominal) | 6.38 mM from t = 0, stable |
| G16 | p | PDX1 het: M7 / M11 2.05 / 2.05 vs 2.23; 5.46 mM |
| G17 | info | SLC30A8 het: M11 2.36 (+0.13); hom 2.48 |
| G18 | p | human 4.54 mM (-9%), insulin +12%; mouse 5.4 mM (-10%) |
| G19 | p | TXNIP null M11 3.17 vs 2.23 |
| G20 | weak | CHOP null M11 2.39 (+0.16) |
| G21 | p | BIM null 3.11, BAX x0.5 3.08, PUMA null 2.64 |
| G22 | p | `rep` x0.5: M11 1.11; number 0.44 at 40 y at S = 1 |
| G31 | p (13 alleles) | no common allele fails alone at S <= 2; M11 shifts -0.25 .. +0.03 |
| E09 (mouse) | f | no synergy at `M-HFD` (6.41 vs 6.35 mM) |
| E10 | partly | KCNJ11 mild x GCK het: M11 1.95 -> 2.98 in the GCK background (`eps_M` -0.03), cell number at 40 y 0.91 -> 0.93, `Id` 0.99 -> 1.00; fasting glucose higher (5.8 -> 8.0 mM), M7 censored low |
| G30, E02-E08, E11-E16, mouse margins | n/r | |

### B.4 Reference values for regression tests
Tolerances for the real implementation against these numbers: glucose and insulin 1%; cell number, `Id`, store
0.02 absolute; margins 0.05; event times 0.1 y (human) or 0.5 week (mouse); Tier R table of 4.1 and reference
constants of 4.6 to the printed digits (last digit +-1); Tier F table of 4.2 as stated there. All values were
produced with 5-day steps (human) or 0.5-day steps (mouse), the linearly implicit `gamma` and store updates, and
4 bisection rounds for margins. The values below were produced with the two-pass (R1); the prototype with the
converged (R1) (8.4.1 item 5) reproduces every number of the wild-type ladder and of the single-genotype panel
(K = 1, all columns) to the printed digits, so they stand. `SLC2A2_lof` is not in the panel; its values are in
8.4.1.

**Wild type on the demand ladder** (human, 10-y ramp from age 20, 40-y horizon, 5-day steps):

| S_target | 1 | 1.41 | 2 | 2.83 | 4 | 5.66 | 8 | 11.3 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| fasting glucose at 40 y (mM), K = 1 | 5.000 | 5.090 | 5.167 | 5.239 | 5.343 | 14.51 | 14.51 | 14.51 | 14.51 |
| fasting insulin at 40 y (uU/ml) | 6.793 | 9.379 | 13.07 | 18.19 | 25.12 | 0 | 0 | 0 | 0 |
| cell number at 40 y | 1.000 | 1.106 | 1.307 | 1.593 | 1.898 | 0.00 | 0.00 | 0.00 | 0.00 |
| store `C` at 40 y | 1.000 | 0.878 | 0.756 | 0.639 | 0.491 | 0.063 | 0.063 | 0.063 | 0.063 |
| `Bp` at 40 y | 1.000 | 1.021 | 1.037 | 1.051 | 1.070 | 1.268 | 1.268 | 1.268 | 1.268 |
| `t_dx7` (y), K = 1 / K = 3 | - | - | - | - | - | 9.12 / 9.07 | 7.53 / 7.49 | 6.43 / 6.38 | 5.59 / 5.56 |
| `t_dx11` (y), K = 1 / K = 3 | - | - | - | - | - | 11.49 / 10.99 | 9.08 / 8.88 | 7.82 / 7.64 | 6.86 / 6.73 |

K = 3 at 40 y: glucose 5.000 / 5.090 / 5.167 / 5.240 / 5.354 / 14.41 mM; cell number 1.000 / 1.106 / 1.306 / 1.590 /
1.869 / 0.021. Margins: K = 1 `M7 = M11 = 2.23`; K = 3 `M7 = M11 = 2.17`.

**Course at S_target = 5.66** (K = 1; years relative to `dx7` at 9.12 y; `dx11` at 11.49 y):

| | -5 | -3 | -1 | 0 | +1 | +3 | +5 | +10 | +15 |
|---|---|---|---|---|---|---|---|---|---|
| fasting glucose (mM) | 5.29 | 5.55 | 6.19 | 6.98 | 9.25 | 11.68 | 13.18 | 14.40 | 14.50 |
| fasting insulin (uU/ml) | 12.9 | 17.3 | 21.4 | 21.9 | 17.4 | 8.5 | 3.5 | 0.3 | 0.0 |
| cell number | 1.03 | 1.07 | 1.13 | 1.14 | 1.08 | 0.65 | 0.29 | 0.02 | 0.00 |
| cell number in the S = 4 run | 1.02 | 1.05 | 1.10 | 1.13 | 1.15 | 1.20 | 1.26 | 1.39 | 1.53 |
| `Id` | 1.00 | 1.00 | 0.99 | 0.94 | 0.71 | 0.55 | 0.51 | 0.49 | 0.48 |
| store | 0.57 | 0.30 | 0.15 | 0.11 | 0.08 | 0.07 | 0.06 | 0.06 | 0.06 |
| hazard / baseline | 1.0 | 1.0 | 1.1 | 1.6 | 4.6 | 8.7 | 11.2 | 13.0 | 13.1 |
| replication / baseline | 1.34 | 1.53 | 1.61 | 1.62 | 1.62 | 1.60 | 1.57 | 1.53 | 1.49 |

**Single-genotype panel** (human; "1 y" and "40 y" at S = 1; a margin of -1.00 is censored at the lower bracket):

| Genotype (handle change) | M7 K1 / K3 | M11 K1 / K3 | G 1 y (mM) | I 1 y (uU/ml) | B 40 y | Id 40 y | C 40 y | t_dx7 at S = 1 (y) K1 / K3 | t_dx11 at S = 1 (y) K1 / K3 | at S = 2: G 40 y, B 40 y, t_dx7, t_dx11 (K1) |
|---|---|---|---|---|---|---|---|---|---|---|
| wild type | 2.23 / 2.17 | 2.23 / 2.17 | 5.00 | 6.79 | 1.00 | 1.00 | 1.00 | - / - | - / - | 5.17, 1.31, -, - |
| `GCK_lof` het (`v_GK` x0.7) | 0.70 / 0.70 | 3.30 / 3.23 | 6.82 | 4.66 | 1.00 | 1.00 | 1.11 | - / - | - / - | 7.08, 1.08, 7.07, - |
| `GCK_lof` hom (`v_GK` x0.05) | -1.00 / -1.00 | -1.00 / -1.00 | 13.00 | 0.72 | 1.03 | 1.00 | 0.22 | 0.00 / 0.00 | 0.00 / 0.00 | 13.70, 1.03, 0.00, 0.00 |
| `GCK_gof` het (`K_GK` x0.6) | 1.52 / 1.45 | 1.52 / 1.45 | 3.15 | 11.48 | 1.26 | 1.00 | 0.83 | - / - | - / - | 3.18, 1.86, -, - |
| `KCNJ11_gof_strong` het (`f_ATP` x3.2) | -1.00 / -1.00 | -1.00 / -1.00 | 10.75 | 2.12 | 0.00 | 0.48 | 0.46 | 0.00 / 0.00 | 2.18 / 1.78 | 14.51, 0.00, 0.00, 1.60 |
| `KCNJ11_gof_mild` het (`f_ATP` x1.7) | 1.77 / 1.73 | 1.95 / 1.89 | 5.76 | 5.74 | 0.91 | 0.99 | 1.56 | - / - | - / - | 6.11, 1.07, -, - |
| same strong allele + `gbar_KATP` x0.03 | 2.08 / 2.05 | 2.17 / 2.11 | 4.83 | 7.08 | 1.00 | 1.00 | 0.93 | - / - | - / - | 5.16, 1.27, -, - |
| `KCNJ11_lof` het (`gbar_KATP` x0.5) | 2.20 / 2.14 | 2.20 / 2.14 | 4.92 | 6.93 | 1.01 | 1.00 | 0.84 | - / - | - / - | 5.05, 1.33, -, - |
| `KCNJ11_lof` hom (`gbar_KATP` x0.05) | 2.11 / 2.02 | 2.11 / 2.02 | 4.69 | 7.32 | 1.03 | 1.00 | 0.43 | - / - | - / - | 4.85, 1.36, -, - |
| `INS_misfold` het (`m_frac` 0.5) | -1.00 / -1.00 | -1.00 / -1.00 | 14.26 | 0.11 | 0.00 | 0.45 | 0.01 | 0.32 / 0.30 | 0.48 / 0.47 | 14.51, 0.00, 0.30, 0.47 |
| `INS_misfold` het + `DDIT3_null` hom (`chop` 0) | -1.00 / -1.00 | -1.00 / -1.00 | 10.29 | 2.43 | 0.00 | 0.46 | 0.01 | 0.42 / 0.42 | 1.30 / 1.18 | 14.51, 0.00, 0.40, 1.11 |
| `m_frac` 0.25 | -0.30 / -0.39 | -0.30 / -0.39 | 5.17 | 6.53 | 0.00 | 0.47 | 0.02 | 22.10 / 17.48 | 22.71 / 18.23 | 14.51, 0.00, 5.56, 6.12 |
| `m_frac` 0.25 + `chop` 0 | 0.77 / 0.73 | 0.77 / 0.73 | 5.15 | 6.56 | 1.03 | 0.99 | 0.17 | - / - | - / - | 14.51, 0.00, 9.27, 11.60 |
| `EIF2AK3_lof` het (`perk` x0.81) | 2.33 / 2.30 | 2.36 / 2.30 | 5.02 | 6.76 | 0.96 | 1.00 | 1.12 | - / - | - / - | 5.20, 1.26, -, - |
| `EIF2AK3_lof` hom (`perk` x0.02, `B0` x0.2) | -1.00 / -1.00 | -1.00 / -1.00 | 6.46 | 4.98 | 0.00 | 0.45 | 0.13 | 2.63 / 2.40 | 7.00 / 6.18 | 14.51, 0.00, 1.21, 3.81 |
| `WFS1_lof` het (`wfs1` x0.5, `leak` x1.4) | 2.08 / 2.02 | 2.08 / 2.02 | 5.00 | 6.79 | 0.97 | 1.00 | 0.88 | - / - | - / - | 5.18, 1.27, -, - |
| `WFS1_lof` hom (`wfs1` 0, `leak` x5, `calp` x2) | -1.00 / -0.98 | -1.00 / -0.98 | 5.06 | 6.70 | 0.00 | 0.47 | 0.04 | 14.45 / 13.27 | 14.82 / 13.78 | 14.51, 0.00, 6.60, 6.96 |
| `SLC30A8_lof` het (`q_ins` x1.1) | 2.36 / 2.30 | 2.36 / 2.30 | 4.98 | 6.82 | 1.00 | 1.00 | 1.04 | - / - | - / - | 5.15, 1.24, -, - |
| `SLC30A8_lof` hom (`q_ins` x1.2) | 2.48 / 2.42 | 2.48 / 2.42 | 4.97 | 6.85 | 1.00 | 1.00 | 1.06 | - / - | - / - | 5.13, 1.18, -, - |
| `G6PC2_lof` hom (`phi_G6PC2` 0) | 2.05 / 1.98 | 2.05 / 1.98 | 4.54 | 7.60 | 1.03 | 1.00 | 0.96 | - / - | - / - | 4.67, 1.41, -, - |
| `DDIT3_null` hom (`chop` 0) | 2.33 / 2.30 | 2.39 / 2.33 | 5.00 | 6.79 | 1.03 | 1.00 | 1.02 | - / - | - / - | 5.15, 1.34, -, - |
| `TXNIP_null` hom (`txnip` 0) | 2.45 / 2.45 | 3.17 / 3.14 | 5.00 | 6.79 | 1.00 | 1.00 | 1.00 | - / - | - / - | 5.09, 1.33, -, - |
| `BCL2L11_null` hom (`bim` 0) | 2.30 / 2.30 | 3.11 / 3.08 | 5.00 | 6.79 | 1.00 | 1.00 | 1.00 | - / - | - / - | 5.17, 1.31, -, - |
| `rep` x0.5 | 1.02 / 0.95 | 1.11 / 1.05 | 5.01 | 6.78 | 0.44 | 1.00 | 0.42 | - / - | - / - | 6.86, 0.49, -, - |
| `HNF1A_lof` het (6.6 mapping) | 1.55 / 1.55 | 2.02 / 1.98 | 6.38 | 4.96 | 1.01 | 1.00 | 0.91 | - / - | - / - | 6.66, 1.10, -, - |
| `PDX1_lof` het (6.6 mapping) | 2.05 / 1.98 | 2.05 / 1.98 | 5.46 | 6.11 | 1.01 | 1.00 | 0.79 | - / - | - / - | 5.61, 1.24, -, - |
| `MTTL1_3243_h30` (`mt` x0.76) | 1.36 / 1.33 | 2.27 / 2.17 | 6.45 | 5.00 | 0.98 | 1.00 | 1.09 | - / - | - / - | 6.79, 1.06, -, - |
| `aox` x0.7 | 1.39 / 1.30 | 1.42 / 1.33 | 5.74 | 5.76 | 0.88 | 0.96 | 0.94 | - / - | - / - | 6.17, 0.99, -, - |
| `INS_null` het (`f_ins` x0.75) | 2.02 / 1.95 | 2.02 / 1.95 | 5.02 | 6.76 | 1.01 | 1.00 | 0.68 | - / - | - / - | 5.14, 1.32, -, - |
| `YIPF5_lof` hom (`export` x0.3) | 0.11 / 0.08 | 0.14 / 0.08 | 5.65 | 5.88 | 0.94 | 1.00 | 0.03 | - / - | - / - | 14.51, 0.00, 4.36, 7.41 |
| `PCSK1_lof` hom (`proc` x0.3) | 0.61 / 0.55 | 0.61 / 0.55 | 5.90 | 5.57 | 1.88 | 1.00 | 0.64 | - / - | - / - | 14.51, 0.00, 4.96, 7.93 |
| `ATP2A2_lof` het (`serca` x0.6) | 2.05 / 1.98 | 2.05 / 1.98 | 5.01 | 6.78 | 0.98 | 1.00 | 0.81 | - / - | - / - | 5.16, 1.29, -, - |
| `DNAJC3_lof` hom (`fold` x0.6, `erad` x0.8) | 1.83 / 1.77 | 1.83 / 1.77 | 5.01 | 6.78 | 0.98 | 1.00 | 0.77 | - / - | - / - | 5.17, 1.28, -, - |

No genotype of the panel is flagged `nonmonotone`.

**Mouse profile** (K = 1, 0.5-day steps, thresholds 9.0 / 13.9 mM sustained 14 d; fasting glucose in mM at day 0.5
and at weeks 3, 7, 11, 25, 51):

| Genotype | Glucose | Cell number at week 11 / 51 | `t_dx7` / `t_dx11` (weeks) |
|---|---|---|---|
| wild type | 6.00 throughout | 1.00 / 1.00 | - / - |
| `v_GK` x0.7 | 7.41, 7.68, 7.68, 7.67, 7.65, 7.60 | 1.00 / 1.02 | - / - |
| `m_frac` 0.25 (Akita-like) | 6.00, 6.61, 10.18, 12.83, 14.49, 14.51 | 0.18 / 0.00 | 5.6 / 14.1 |
| same + `chop` 0 | 6.00, 6.24, 6.74, 6.75, 6.71, 6.60 | 1.02 / 1.10 | - / - |
| same + `chop` x0.5 | 6.00, 6.30, 7.30, 7.84, 12.71, 14.50 | 0.80 / 0.00 | 15.5 / 30.6 |
| `perk` x0.02 | 6.00, 6.18, 6.45, 6.65, 7.29, 12.88 | 0.38 / 0.05 | 32.6 / - |
| `perk` x0.02 + `B0` x0.2 | 7.38, 6.94, 8.14, 9.37, 12.54, 14.20 | 0.12 / 0.01 | 9.8 / 41.5 |
| `perk` x0.81 | 6.00, 6.00, 6.02, 6.03, 6.05, 6.06 | 0.97 / 0.94 | - / - |
| WFS1 hom (`leak` x5) | 6.00, 6.10, 6.15, 6.18, 6.22, 6.24 | 0.85 / 0.78 | - / - |
| `phi_G6PC2` 0 | 5.49, 5.41, 5.41, 5.40, 5.38, 5.37 | 1.08 / 1.14 | - / - |
| `f_ATP` 3.2 | 7.75, 7.30, 7.31, 7.40, 7.76, 8.46 | 0.97 / 0.87 | - / - |
| `B0` 0.4 (60% removed) | 6.80, 6.22, 6.19, 6.15, 6.06, 6.01 | 0.80 / 0.99 | - / - |
| `B0` 0.1 (90% removed) | 8.09, 9.08, 6.87, 6.54, 6.13, 6.02 | 0.62 / 0.97 | 0.9 / - |
| S = 3 over 0.1 y + `FFA` 0.5 | 6.00, 6.28, 6.51, 6.50, 6.40, 6.35 | 2.03 / 2.69 | - / - |
| same + `K_att` x2 | 6.00, 6.29, 6.49, 6.52, 6.46, 6.41 | 2.01 / 2.61 | - / - |

**Other human runs** (K = 1): removal of cells at t = 0, S = 1 (50 / 60 / 70 / 75 / 80 / 85%): fasting at 1 month
5.19 / 5.27 / 5.40 / 5.53 / 5.78 / 6.45 mM, at 1 y 5.30 / 5.46 / 5.90 / 6.59 / 9.54 / 11.53 mM, cell number at 5 y
0.54 / 0.45 / 0.35 / 0.28 / 0.05 / 0.02. Lipid load 0.3 / 0.6 / 1.0 at S = 1 for 20 y: 5.12 / 5.26 / 5.66 mM,
number 0.99 / 0.95 / 0.68, no event. Scenario `OB` at S 1.41 / 2 / 2.83 / 4: 5.14 / 5.29 / 5.48 mM / failure (`dx7`
9.6 y, `dx11` 11.3 y). Immune margin ladder: wild type and PTPN2-risk first fail at 2^-4, TYK2-reduced and BIM-null
at 2^-3.

### B.5 Nominal singles + pairs screen (68 core loci, human, nominal effects)
Loci: the 68 dagger alleles in `genes.py` at their screen zygosity (the remaining 11 core alleles of 6.7 were not
encoded). 2275 pairs (same-gene pairs excluded). Environment `DEM`; `STD` is ladder level S = 2.

| | K = 1 | K = 3 |
|---|---|---|
| wild-type M7 / M11 | 2.23 / 2.23 | 2.17 / 2.17 |
| singles with no `dx11` at `STD` / no `dx7` at `STD` | 68 / 67 (GCK het: `dx7` at 7.1 y by its set-point) | 68 / 67 |
| pairs censored on M11 (all: HNF1A het with a second set-point allele, failing from t = 0 at every level) | 6 | 6 |
| uncensored pairs with abs(`eps_M`) <= 0.1 on M11 | 2099 of 2269 (92.5%) | 2097 (92.4%) |
| `eps_M` < -0.25 / > +0.25 | 57 / 8 | 59 / 6 |
| range of `eps_M` | -1.09 .. +0.59 | -1.09 .. +0.56 |
| classes: additive / `diminishing` / `synergistic` / positive | 2204 / 35 / 22 / 8 | 2204 / 36 / 23 / 6 |
| synthetic `dx11` at `STD` (both singles tolerated, pair fails) | 31 | 43 (all 31 included) |
| synthetic `dx7` at `STD` | 58 | 73 |
| `nonmonotone` flags | 0 | 0 |
| 13 common-variant loci, 78 pairs: largest abs(`eps_M`) | 0.03 (no over-coupling) | - |

`eps_M` at K = 3 against K = 1: correlation 0.982, largest difference 0.19, class agreement 99.6%.

Two later changes touch this table (8.4.1). (a) Classes: with the decision table of 7.6 the row "classes" reads
additive / `diminishing` / `synergistic` / `sign_harmful` / positive = 2204 / 34 / 22 / 1 / 8 at K = 1 (the one
`sign_harmful` pair, `GCK_lof` het x `SLC2A2_lof` hom, was counted as `diminishing`) and 2204 / 36 / 23 / 0 / 6
at K = 3; two of the six censored pairs are `sign_harmful`. (b) The screen was run with the two-pass (R1). The
prototype with the converged (R1) was rerun for the wild type, the 68 singles and the 67 pairs of `SLC2A2_lof`
hom (K = 1): the margins of 67 singles are identical to the stored ones, and only `SLC2A2_lof` changes (M7 1.58 ->
-1.00 censored, M11 2.86 -> 3.48; `dx7` at `STD` from t = 0). With those rows replaced the table reads: singles
with no `dx7` at `STD` 66 (GCK het and SLC2A2 hom have it); uncensored pairs within 0.1: 2097; `eps_M` < -0.25 /
> +0.25: 63 / 6; range -3.09 .. +0.59; classes additive / `diminishing` / `synergistic` / `sign_harmful` /
positive = 2200 / 39 / 22 / 2 / 6; censored 6; 65 of the 67 SLC2A2 pairs are censored low on M7. Pairs whose
class changes: `SLC2A2_lof` x `MTTL1_3243_h30` from `suppressive` (+0.28) to **`sign_harmful`** (`eps_M` -3.09:
M11 3.48 and 2.27 -> 0.42, two set-point lesions that fail together; synthetic `dx11` at `STD`, so that count
rises from 31 to 32, while synthetic `dx7` falls from 58 to 48 because SLC2A2 hom now has `dx7` alone);
x `KCNJ11_gof_mild`, `TXNIP_null`, `BBC3_null`, `BAX_null`, `HNF4A_lof` from additive to
`diminishing`; x `MEN1_lof` from `suppressive` to additive. The pairs without `SLC2A2_lof` were not rerun; their
singles are unchanged, and the single-genotype panel of B.4 is unchanged to the printed digits.

**Pairs of individually tolerated alleles that fail together under load** (the non-trivial epistasis the screen is
meant to find; M11 of the two singles -> pair; `STD` outcome over 40 y; K = 1, confirmed as stated):

| Pair (zygosity) | M11 singles -> pair | `eps_M` M11 / M7 | Singles at `STD` | Pair at `STD` | Confirmation |
|---|---|---|---|---|---|
| `KCNJ11_gof_mild` (het) x `NFE2L2_red` (het) | 1.95, 1.98 -> 1.02 (additive expectation 1.70) | -0.69 / -0.81 | 6.11 and 5.48 mM at 40 y, no event, cell number 1.07 and 1.24 | `dx7` at 21.1 y, 11.0 mM at 40 y, cell number 0.39, `Id` 0.53 | half step: -0.69; K = 3: -0.66 (`dx7` 13.8 y); K = 7: -0.66; clamps: hazard clamped to baseline -> 6.5 mM, no event (death-driven); identity clamp `dx7` 35 y; store clamp 28.8 y |
| `MTTL1_3243_h30` x `KCNJ11_gof_mild` (het) | 2.27, 1.95 -> 1.17 | -0.81 / -1.89 | 6.79 and 6.11 mM, no event | above 7 mM from t = 0, 10.1 mM at 40 y, cell number 0.47, `Id` 0.71 | half step -0.81; K = 3 -0.62; K = 7 -0.59 |
| `KCNJ11_gof_mild` (het) x `WFS1_lof` (het) | 1.95, 2.08 -> 1.30 | -0.50 / -0.47 | 6.11 and 5.18 mM | 6.63 mM, cell number 0.74, no event at S = 2; fails from S = 2.5 | half step -0.50; K = 3 -0.47; K = 7 -0.50 |
| `KCNJ11_gof_mild` (het) x `ATP2A2_lof` (het) | 1.95, 2.05 -> 1.36 | -0.41 / -0.34 | 6.11 and 5.16 mM | 6.44 mM, cell number 0.84 | - |
| `DYRK1A_het` x `HNF1A_lof` (het) | 1.14, 2.02 -> 0.23 | -0.69 / -0.16 | 6.30 and 6.66 mM, no event | `dx7` and `dx11` at 9.6 y, cell number 0.48 | - |
| `NFE2L2_red` (het) x `HNF1A_lof` (het) | 1.98, 2.02 -> 0.67 | -1.09 / -0.62 | 5.48 and 6.66 mM | `dx7` = `dx11` at 7.1 y, cell number 1.02 (secretory, not cell loss) | K = 3: -1.09 |
| `DYRK1A_het` x 22 partners | additive (`eps_M` -0.2 .. 0) | - | DYRK1A alone 6.30 mM, cell number 0.54 | `dx11` between 14 and 37 y, cell number -> 0 | synthetic at environment, not mechanistic epistasis (the distinction of 7.6) |

Reading of the screen, as far as a nominal run can carry it:
- Additivity is the rule (92.5%); common-variant pairs are additive to 0.03.
- Mechanistic synergy concentrates on a mild K(ATP) gain of function (chronic hyperglycaemic flux) combined with a
  weakened buffer of the redox-mitochondria or ER-Ca loop.
- **Caveat on HNF1A**: 14 of the 22 `synergistic` pairs and all 6 censored pairs contain `HNF1A_lof`. Its mapping
  changes `org.G_ren` by more than 5%, so its `dx11` uses the 7.0 mM glucose criterion (5.2); with fasting glucose
  already at 6.4-6.7 mM any partner that lowers `Sec11` below 0.40 triggers `dx11` without cell loss. These rows
  measure the event definition as much as biology and must carry a flag (`dx11_rule = renal`) in the ranked tables.
- `diminishing` pairs (35) nearly always contain a protective allele (TXNIP-null in 15, BAX-reduced 9, BIM-null 8,
  PUMA-null 4) or a set-point allele (GCK het 7, HNF1A het 4, G6PC2, SLC2A2, HK1): their margins do not add
  because the pair hits the same ceiling or one allele masks the other.
- Suppression: `MEN1_lof` and BH3-only nulls with secretory lesions (+0.3 .. +0.6).

### B.6 Numerical sanity
- **Units**: every flux of (O1)-(O3), (R1)-(R11), (S1)-(S17) and of Tier F was checked dimensionally while
  implementing; no inconsistency. Two cosmetic points: the HbA1c constants 2.5944 and 1.5944 correspond to
  46.7/18 and 28.7/18 (18.0 mg/dl per mM, not the 18.016 of 3.1; 0.1% effect); the factor 60 in (R10) has no
  independent meaning because `isr_scale` is derived.
- **Conservation**: adenine nucleotides in Tier F by construction; cell-number bookkeeping to 2e-15; the granule
  pools of Tier F are an open system (no conserved quantity); `<J_PDH> = 2 J_GK` holds where a steady state exists.
- **Negativity / ranges**: no negative concentration in any Tier F run (minimum 4e-6). Days mode, extremes over 231
  trajectories (77 genotypes including the fully penetrant anchors x S = 1, 2, 8; K = 3; 40 y; every step checked):
  no non-finite value; `gamma` within +-0.12 (its bound); `C` 0.010-1.96; `Bp` 0.49-2.36; `s_ER` 0.69-1.02;
  `X` 0.14-2.51; `Mh` 0.69-1; `Id` 0.32-1; `U` 0.21-3.0; `PF` 0.0003-0.995; ER Ca 30-408 uM; fasting glucose
  3.03-14.51 mM, fed 3.24-22.25 mM; hazard at most 0.018 /day; `Prime` at most 4.5. Cell number ranges from 8.9
  (`MEN1_lof` at S = 8: unbounded growth, B.7 item 6) down to 5e-117: extinct classes keep being integrated; the
  implementation should treat `B < 1e-9` as extinct for reporting (no effect on results).
- **Stiffness**: Tier F is stiff during spikes (LSODA switches methods; RK45 8x slower). Days mode has two stiff
  loops at 5-day steps: `gamma` against glucose and the store against workload; both are handled by linearly
  implicit steps (4.7). No other state showed step-size sensitivity between 1 and 5 days.
- **Tolerance sensitivity**: Tier F PF 0.3030 / 0.3034 / 0.3033 for three tolerance levels; days mode event times
  converge monotonically with step size (B.3 N03); bisection resolution of margins 0.03.
- **Batch independence**: bitwise.

### B.7 Unresolved problems and known artefacts (nothing here was papered over)
1. **Tier F cannot be made to fire continuously** (PF <= 0.33) and has no steady state above 13 mM; Tier R (0.99) and
   Tier F disagree in magnitude above about 11 mM. The audit `AUD` and all Tier F additions and pharmacology tests
   are still unrun. A re-tuned electrical reference model remains the most valuable follow-up (11.3 risk 6).
2. **PERK arm**: the intrinsic mechanism gives only a slow replicative decline; PERK-null cells in the model have
   lower CHOP and a higher insulin yield per cell. The human phenotype now comes from an assumed start value
   (`init.B0` x0.2), and the lesion even delays the hyperglycaemia that this start value alone would give (`dx7`
   2.6 y with the lesion, 0.2 y for 80% fewer wild-type cells) while preventing regrowth. The mouse timing (G12)
   and the high-fat interaction (E09) still fail. Quarantine stands; no result on EIF2AK3, EIF2S1, EIF2B1 or
   PPP1R15B should be read as mechanistic.
3. **CHOP x misfolding in the mouse profile** (G10 / E01): complete CHOP loss prevents diabetes instead of delaying
   it. In the human profile it delays (`dx11` 0.48 -> 1.30 y at `m_frac` 0.5; prevented at S = 1 for `m_frac` 0.25).
4. **K(ATP) loss of function** (G08): 4.69 mM, not hypoglycaemic. **HNF1A** (G14): set-point shift from t = 0, not
   progressive. **KCNK16 gain of function**: no fasting phenotype. All three are mapping or structure problems that
   a constant change of defensible size did not fix.
5. **Cliff and post-failure course**: M7 = M11 for the wild type; after `dx7` under pure demand the model loses all
   cells within about 10 years (S12 too steep, S13 above 10x). K classes do not soften this.
6. **Mass homeostasis is weak**: `slow.rep` alleles drift without bound at baseline workload (x0.8: cell number 0.72
   at 40 y at S = 1; x0.6 with `B0` x0.8: 0.45; x2: 6.8 with fasting 4.2 mM). Replication alleles therefore rank
   high among margin effects (DYRK1A het is the most damaging single of the panel, M11 1.14) and produce most
   synthetic failures (22 of 31). This follows from (S15) having no restoring term below workload 1.
7. **In-vitro calibration targets** S06 (ratio 6.7, window 1.5-4) and S07 (1.2-1.5x, window 2-9x) fail at defaults;
   `lambda_vitro`, `w_Ca` / `c_tox` and `k_lipo` are for the calibration stage.
8. **Calibrated severities**: WFS1 (leak x5), EIF2AK3 (start value), drug clamps, `tau_U_h`, `D_sat`, `g_Kbg` were set
   on the tests they now pass; those tests are no longer independent evidence (B.1 item 14).
9. **Mouse `dx11`** sits 0.6 mM below the renal cap of fasting glucose; mouse decompensation times are late for that
   reason. Mouse margins were not computed.
10. **Not run**: ensemble and acceptance filter, effect-size sampling, G30, triples and higher orders, IAPP module,
    K = 7 beyond 8 genotypes, N07 at batch 2000, N08, a single-process timing of the screen, the 11 core alleles
    not encoded in the prototype catalog.
