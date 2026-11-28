# Research sweep 4 of 4 - VALIDATION TARGETS and PRIOR ART
## What the beta-cell simulator must reproduce, how to score genetic combinations, and what others have already done

Purpose: a quantitative acceptance-test catalogue for the `betacell` package (fast, slow, organism and gene layers)
plus a survey of prior art for mechanistic genotype->phenotype simulation and combinatorial screening.
Theoretical, hypothesis-generating software; nothing here is clinical guidance.

---------------------------------------------------------------------------------------------------

## 0. Provenance: what was actually seen this session

### 0.1 Access situation
- WebFetch could NOT open any primary page: `pmc.ncbi.nlm.nih.gov` and `europepmc.org` both failed DNS (hosts outside the
  session's allowed network domains). After two failures no further hosts were tried. To open full texts these hosts
  have to be allowed in the session's network settings.
- WebSearch worked. It returns a machine-written digest of the result pages, not the pages. **Every literature number in
  this file therefore rests either on a search digest or on memory. Nothing in this file is tagged as fully sourced.**
- Package index is reachable: `SALib 1.6.0` and `cobra 0.32.1` are installable; `scipy.stats.qmc.Sobol/LatinHypercube/Halton`
  and `scipy.stats.sobol_indices` exist in the installed scipy `[RUN: pip index / import check this session]`.

### 0.2 Tags
| Tag | Meaning | Strength |
|---|---|---|
| `[SNIPPET: Sxx]` | Number/statement appeared in a web-search result digest this session; source list in section 9. The page was not opened; digests can truncate or mis-attribute. Same as `SEARCH` / `SOURCED-SNIPPET` in the sibling files. | weak-medium |
| `[XREF: file sec.]` | Taken from a sibling research file of this project (`research_secretion.md`, `research_stress.md`); their provenance applies. | as stated there |
| `[RUN: script]` | Computed this session; script in `design/py_checks/validation_numbers.py`. | arithmetic only |
| `[RECALLED: citation]` | From memory, NOT verified this session. Citation and value both need checking. | weak |
| `[ASSUMED]` | Modelling choice or recommendation of this document. | n/a |

**Every acceptance range ("pass if ...") is an `[ASSUMED]` tolerance chosen by me around a fact whose provenance is given
in the same row.** The tolerance is deliberately wide where the fact is only RECALLED.

### 0.3 Corrections to the task brief found while checking
1. Hemipancreatectomy: the "about a quarter" figure is **abnormal glucose tolerance at 1 year (7 of 28 donors)**, not
   diabetes `[SNIPPET: S27]`. Later follow-up is worse (sibling file: 4 of 8 overtly diabetic after 9-18 y `[XREF: research_stress.md 8.7]`).
2. Mouse islet secretion EC50 is not uniformly 8-10 mM: one direct perifusion comparison gives **13.7 mM mouse vs 7.9 mM human**
   `[SNIPPET: S9]`. Use a wide mouse range.
3. GCK-MODY HbA1c range in the diagnostic paper is 5.8-7.6% (5.6-7.6% in a later review) `[SNIPPET: S50]`.
4. T1D "80-95% loss at onset" is contested; the loss at onset falls with age (about 40% at age 20) `[SNIPPET: S25]`.
5. HNF1A penetrance: 63% by 25 y and 79% by 35 y appeared in a digest; the age attached to 96% was garbled (digest said 35, I recall 55) `[SNIPPET: S52]`.
6. Palmitate: 5- to 9-fold rise in beta-cell DNA fragmentation was in **rat** islets (0.5 mM, 4 days) `[SNIPPET: S29]`; in human islets palmitate killing did not depend on glucose `[SNIPPET: S29, S30]`.
7. FBA double-knockout screens are a methodological precedent but a poor accuracy precedent: FBA predicted a minority of measured yeast epistasis and 7 of 29 known synthetic lethals `[SNIPPET: S62]`.

---------------------------------------------------------------------------------------------------

## 1. How to use this catalogue `[ASSUMED]`

- **Tiers.** `MUST` = qualitative direction plus a broad numeric window; failing it means the model is wrong in kind.
  `SHOULD` = quantitative window; failing it means recalibrate. `INFO` = calibration aid or weakly supported; report, do not gate.
- **Species.** Every test names a species profile (`mouse` or `human`). A single parameter set cannot pass both
  (thresholds, turnover and K(ATP) density differ). Ship two baseline profiles and run the catalogue per profile.
- **Calibration vs validation split.** A fact used to tune a gene->parameter mapping cannot count as validation of it.
  Proposed split: *calibrate* on wild-type physiology, pharmacology and four monogenic anchors (GCK het, K(ATP) GoF, Ins2-Akita, G6PC2 KO);
  *hold out* GCK activating, CHOP x Akita, CHOP x db/db, TXNIP x ob/ob, Gck+/- x diet, K(ATP) GoF + sulfonylurea rescue, hemipancreatectomy, 90% pancreatectomy.
- **Test implementation.** Each row maps to one pytest: `protocol -> metric -> assert lo <= metric <= hi`. Keep the
  catalogue as data (`validation/targets.yaml`: id, layer, species, protocol, metric, lo, hi, tier, provenance tag, source id) so
  the report can print pass/fail next to provenance and so ranges can be tightened once full texts are opened.
- **Units.** Glucose 1 mM = 18.016 mg/dl. Insulin 1 uU/ml = 6.0 pmol/l (6.945 with older conversion) `[RECALLED]`.

---------------------------------------------------------------------------------------------------

## 2. FAST LAYER targets (ms to minutes)

### 2.1 Facts gathered
| # | Fact | Provenance |
|---|---|---|
| a | Mouse beta cell at 1 mM glucose is hyperpolarised (about -70 mV) and electrically silent | `[SNIPPET: S3]` |
| b | Islet cells above a threshold "usually 5-7 mM" glucose show cyclic membrane-potential changes; the fraction of each cycle spent in the plateau correlates with glucose and with insulin release; plateaus merge into continuous spiking at 20-25 mM | `[SNIPPET: S1]` |
| c | Mouse islet recording: bursting at 10 mM, continuous activity at 20 mM | `[SNIPPET: S2]` |
| d | Threshold for action-potential firing lies between -60 and -50 mV (also "-55 to -50 mV") | `[SNIPPET: S4, S6]` |
| e | Mouse insulin-secretion threshold: glucose above about 6 mM | `[SNIPPET: S6]` |
| f | Intact mouse islet: maximal resting whole-cell conductance without glucose about 4 nS, attributed to K(ATP); half-maximal inhibition at about 5 mM glucose; at stimulatory glucose input conductance about 1 nS, mostly gap-junction coupling. Isolated cells: 5.1 +/- 0.9 nS, blocked by 1 mM tolbutamide | `[SNIPPET: S3]` |
| g | "Spare channel" view: only a small fraction of K(ATP) channels is open in the oscillatory range | `[SNIPPET: S16]`; fraction < 10% at threshold `[RECALLED: Cook et al. 1988 Diabetes 37:495]` |
| h | Human K(ATP) activity is about 10% of mouse (EndoC-bH1/2 lines comparable to primary human cells) | `[SNIPPET: S5]` |
| i | Fast bursting period 10-60 s; compound bursting proposed to drive about 5 min insulin oscillations | `[SNIPPET: S7]` |
| j | Slow insulin/Ca component 2-7 min; fast Ca oscillations < 2 min; in vivo "slow" mice 3-5 min, "fast" mice 1-2 min, mirrored by their islets | `[SNIPPET: S8]` |
| k | Perifused islets, glucose dose-response: half-maximal 7.9 +/- 0.4 mM human vs 13.7 +/- 0.6 mM mouse; Hill slope 3.2 +/- 0.4 human, 3.4 +/- 0.4 mouse; maximal rate at 30 mM 8.3 +/- 2.3 (human) vs 23.9 +/- 5.1 (mouse) pg/min/islet | `[SNIPPET: S9]` |
| l | Human secretion threshold lower than mouse: about 54-72 mg/dl (3-4 mM) vs about 90 mg/dl (5 mM); general statement 3-5 mM | `[SNIPPET: S10]` |
| m | Glucose step: transient first phase peaking 5-10 min after the step (alternatively "first 3-10 min"), then sustained second phase; in perifused mouse islets the second phase is nearly flat (169 +/- 9% in the digest) while in conscious mice it rises; human islets: flat second phase, smaller first phase than mouse | `[SNIPPET: S9]` |
| n | About 10,000 granules per beta cell; about 8 fg (1.6 amol, ~1e6 molecules) insulin per granule; release rates about 15 and 5 granules/min/cell (which phase is which was not clear in the digest); another estimate 11 granules/cell/min | `[SNIPPET: S11]` |
| o | Derived: 10,000 x 8 fg = 80 pg insulin per cell; 5-15 granules/min = 0.05-0.15 % of content per min; fact k implies 3.0 (mouse) and 1.0 (human) granules/min/cell if an islet has 1000 beta cells | `[RUN: validation_numbers.py]`, assumption of 1000 cells `[ASSUMED]` |
| p | Readily releasable pool about 50-100 granules; immediately releasable about 10-20 | `[RECALLED: Rorsman & Renstrom 2003 Diabetologia 46:1029]`; not confirmed by the digest |
| q | Whole-islet ATP/ADP rises with glucose: 2.4 -> above 8 at 10 mM in cultured islets, 2 -> below 4 in fresh islets; the rise precedes the Ca rise and is not prevented by blocking Ca influx | `[SNIPPET: S12]` |
| r | Model ATP/ADP is an effective variable (1.2-2.1 in the IOM family) and is not on the assay scale | `[XREF: research_secretion.md 3.3, 4.4, 8.6]` |
| s | ER Ca: glucose fills the ER (half-maximal filling at about 6 mM glucose); ER and cytosolic Ca oscillate in synchrony; thapsigargin strongly lowers ER Ca | `[SNIPPET: S13]` |
| t | Absolute levels: cytosolic Ca 50-100 nM basal, 200-500 nM stimulated; ER free Ca about 200-500 uM | `[RECALLED: Rorsman & Ashcroft 2018 Physiol Rev 98:117; Tengholm et al.]`; the IOM models give 0.04-0.06 uM basal and 0.1-0.2 uM stimulated `[XREF: research_secretion.md 3.3, 4.4]` |
| u | Human beta cells: L-, P/Q- and T-type Ca channels, voltage-gated Na channels, Kv2.1/2.2 and BK; TTX reduces glucose-stimulated secretion at 6-20 mM; P/Q-type channels are the main route for exocytosis; BK block raises spike amplitude and secretion | `[SNIPPET: S14]` |
| v | GLP-1 / exendin-4 potentiate secretion in a glucose-dependent way (cAMP, PKA and Epac) | `[SNIPPET: S15]`; about 2-fold at stimulatory glucose, no effect at 3 mM `[RECALLED]` |
| w | Fridlyand-type model: a 70% increase of the K(ATP) ATP dissociation constant (mimicking the heterozygous E322K gain-of-function) abolishes firing; burst period depends steeply on ATP sensitivity | `[SNIPPET: S16]` |

### 2.2 Acceptance tests
| ID | Species | Protocol | Metric | Pass range | Tier | Basis |
|---|---|---|---|---|---|---|
| F01 | mouse | 30 min at 1-3 mM glucose | mean V | -75 to -62 mV, no spikes | MUST | a |
| F02 | mouse | glucose staircase 3..25 mM, 20 min per step | lowest glucose with sustained spiking | 5 to 8 mM | MUST | b, e |
| F03 | human | same | same | 3 to 6 mM, and at least 1.5 mM below the mouse profile | MUST | l (electrical threshold itself is RECALLED) |
| F04 | mouse | 7, 9, 11, 15 mM | plateau fraction (time with V above -50 mV) | strictly increasing; 0.1-0.4 at 7-8 mM, 0.3-0.7 at 11 mM | MUST (monotonic), SHOULD (values) | b; values `[RECALLED]` |
| F05 | mouse | 20-25 mM | continuous spiking, no silent phases longer than 10 s | true at 25 mM | SHOULD | b, c. Note: IOM 2.0 as transcribed goes continuous at 20 mM, IOM 1.7-S saturates at plateau fraction 0.33 `[XREF]` |
| F06 | mouse | 11 mM | oscillation period | either fast 10-60 s or slow 2-7 min; a parameter (e.g. g_K(Ca) or glycolytic gain) must switch between regimes | SHOULD | i, j |
| F07 | mouse | 1 mM vs 11 mM | spike threshold and peak | threshold -60 to -50 mV; peaks between -30 and 0 mV | SHOULD | d; peak `[RECALLED]` |
| F08 | mouse | 0-1 mM glucose | total K(ATP) conductance | 2 to 6 nS per cell | SHOULD | f |
| F09 | mouse | at electrical threshold | K(ATP) conductance / maximal | below 0.15 (and below 0.5 nS) | SHOULD | f, g |
| F10 | human | 1 mM glucose | K(ATP) conductance relative to mouse profile | 0.05 to 0.3 | INFO | h |
| F11 | both | 3 mM vs 11-15 mM | time-averaged cytosolic Ca | basal 0.04-0.12 uM; stimulated mean 1.5x to 5x basal; peaks below 1 uM | MUST | t |
| F12 | both | 3 mM vs 11 mM | ER Ca | 100-800 uM at 11 mM; higher at 11 than at 3 mM | SHOULD | s, t |
| F13 | both | 3 -> 11 mM step | ATP/ADP rises before Ca rises; rise persists with Ca channels blocked | true | MUST | q |
| F14 | both | 0, 3, 10, 20 mM | ATP/ADP fold change 0->10 mM | at least 1.3x in model units; report mapping to assay scale (2 -> 4-8) | INFO | q, r |
| F15 | mouse | steady secretion at 3..30 mM, Hill fit | EC50; Hill n; max/basal | EC50 8-14 mM; n 2.5-5; max/basal at least 8 | MUST (sigmoid, EC50 window), SHOULD (n) | k; ratio `[RECALLED]` |
| F16 | human | same | EC50; Hill n | EC50 5-9 mM and at least 2 mM below mouse; n 2-5; max rate 0.2-0.6 of mouse | SHOULD | k, l |
| F17 | mouse | 3 -> 16.7 mM square step, 40 min | biphasic shape | first-phase peak within 1-6 min of glucose arrival; nadir by 6-12 min at 30-70% of peak; second phase flat or rising, at least 3x basal | MUST | m; fast-perifusion timing `[RECALLED]` (the 5-10 min in the digest includes system delay) |
| F18 | both | sustained 16.7 mM | secretion per cell | 0.5-15 granules/min/cell = 0.005-0.15 % of content/min | SHOULD | n, o |
| F19 | both | resting | insulin content, granule number | 5,000-15,000 granules; 20-100 pg/cell | INFO | n, o. Human per-cell content may be lower `[RECALLED]` |
| F20 | both | 16.7 mM + diazoxide 250 uM | V and secretion | V within 5 mV of F01; secretion at or below basal | MUST | `[RECALLED: Henquin 2000 Diabetes 49:1751]` |
| F21 | both | 3 mM + tolbutamide 100-500 uM (or glibenclamide) | V, Ca, secretion | depolarisation with spiking, Ca above basal, secretion at least 2x basal but below the 16.7 mM response | MUST | f (tolbutamide blocks the resting conductance); magnitudes `[RECALLED]` |
| F22 | both | 3 mM + KCl 30 mM | V, Ca, secretion | sustained depolarisation to -45..-25 mV, Ca rise, monophasic decaying secretion | MUST | `[RECALLED]` |
| F23 | both | diazoxide + KCl 30 mM, glucose 3 vs 16.7 mM | secretion ratio at clamped Ca | above 1.5 (amplifying pathway present, K(ATP)-independent) | SHOULD | `[RECALLED: Gembal, Gilon, Henquin 1992 J Clin Invest 89:1288]` |
| F24 | both | 11 mM + thapsigargin 1 uM | ER Ca; cytosolic Ca; pattern | ER Ca falls below 20% within 15 min; mean cytosolic Ca does not fall; slow oscillations speed up or become continuous | MUST (ER emptying), INFO (pattern) | s; pattern `[RECALLED]` |
| F25 | mouse | 16.7 mM + nifedipine 10 uM | secretion | below 25% of control | MUST | `[RECALLED]` |
| F26 | human | 16.7 mM with L-type vs P/Q-type vs Na-channel block | secretion | each block reduces secretion; P/Q block reduces exocytosis most per unit Ca-current removed | INFO | u |
| F27 | both | GLP-1 (cAMP up) at 3 and 11 mM | secretion fold | 1.3x-3x at 11 mM; below 1.2x at 3 mM | SHOULD | v |
| F28 | mouse | scale the K(ATP) ATP-dissociation constant 1.0 -> 1.7 | electrical activity at 11 mM | activity lost (or threshold shifted above 15 mM) | SHOULD (also the first gene-layer check) | w |

Notes for the engineer `[ASSUMED]`:
- F15/F17 need the secretion module with a realistic dynamic range; the published IOM 1.7 secretion parameter set gives only about 2.5x `[XREF: research_secretion.md 4.4]`.
- F06: do not require one period; require that both regimes are reachable, since islet-to-islet variation is itself a fact (j).
- F05 and F08-F10 depend on which electrical core is used; record the core in the test report.

---------------------------------------------------------------------------------------------------

## 3. SLOW LAYER targets (hours to months)

### 3.1 Facts gathered
| # | Fact | Provenance |
|---|---|---|
| a | UPR ordering in islets/INS-1: XBP1 splicing is early (earlier with thapsigargin than with tunicamycin); BiP up-regulation is delayed; SERCA block gives PERK and eIF2a phosphorylation, CHOP, caspase-3, death; in INS-1 no death at the early time points | `[SNIPPET: S34]` |
| b | Typical clock: eIF2a-P within 15-60 min, XBP1s 1-4 h, ATF4 2-4 h, CHOP mRNA 4-8 h (protein peak 8-16 h), BiP 8-24 h, apoptosis from 16-24 h | `[RECALLED: generic UPR time courses, e.g. Rutkowski et al. 2006 PLoS Biol 4:e374; Lin et al. 2007 Science 318:944]`; the UPR models in `research_stress.md` sec. 2 give the same ordering `[XREF]` |
| c | Palmitate in INS-1E, primary beta cells and human islets: more apoptosis than oleate; activates IRE1, PERK and ATF6 with sustained ER Ca depletion; PERK->CHOP and IRE1->JNK both contribute to death; in primary beta cells high glucose did not modify the response | `[SNIPPET: S30]` |
| d | Rat islets, 0.5 mM palmitate, 4 days, at 5.5 / 11.1 / 33.3 mM glucose: 5- to 9-fold more beta-cell DNA fragmentation | `[SNIPPET: S29]` |
| e | Human islets, 4 days: palmitate and/or high glucose raise beta-cell DNA fragmentation and lower proliferation; oleate/palmitoleate do not | `[SNIPPET: S29]` |
| f | Human islets and MIN6: palmitate killing not increased by 25 mM glucose; INS-1E: it is; INS 832/13 and mouse cells: marked glucose x saturated-fat synergy | `[SNIPPET: S29]` |
| g | Baseline in vitro apoptosis 0.2-1% of beta cells; glucolipotoxic conditions 2-5x (human) | `[RECALLED: Maedler 2001/2003; Cnop reviews]` |
| h | High-glucose killing of mouse islets needs Bim, Puma and Bax; not Bid, Noxa, Bak, IL-1R or Fas; Bcl-2 over-expression protects. Bim and Puma mRNA are higher in islets of T2D donors | `[SNIPPET: S31]` |
| i | Ins2-Akita (C96Y) heterozygotes: hyperglycaemia, hypoinsulinaemia, polyuria by 3-4 weeks; worse and progressive in males; no insulitis; homozygotes rarely survive 12 weeks | `[SNIPPET: S21]` |
| j | Akita: CHOP induction and beta-cell apoptosis accompany progression; Chop deletion delays diabetes onset in heterozygous Akita by 8-10 weeks | `[SNIPPET: S20]` |
| k | Chop-null in several models incl. Lepr db/db: better glycaemia, larger beta-cell mass, more proliferating and fewer apoptotic islet cells, higher UPR and antioxidant gene expression | `[SNIPPET: S22]` |
| l | db/db on C57BLKS: early high proliferation and rising mass (larger islets), then gradual decline with low proliferation (5-34 weeks studied); hyperglycaemic by about 9 weeks. db/db on C57BL/6: mass keeps expanding, hyperinsulinaemic and normoglycaemic. Same lesion, opposite outcome, by genetic background | `[SNIPPET: S23]` |
| m | Human beta cells are long-lived; turnover limited to the first three decades; lipofuscin-positive fraction at least 90% before age 10 and at least 97% after 20 | `[SNIPPET: S24]`; adult per-capita turnover about 1e-4 /day `[XREF: research_stress.md 8.7]` |
| n | T2D autopsy (Butler): relative beta-cell volume -63% (obese T2D vs obese non-diabetic), -41% (lean T2D), -40% (obese with impaired fasting glucose); apoptosis frequency 3x (obese) and 10x (lean); replication low and unchanged | `[SNIPPET: S32]` |
| o | T2D autopsy (Rahier): beta-cell mass about -39% on average (-41% BMI below 25, -38% BMI 26-40); -24% with under 5 y and -54% with over 15 y of diabetes; mean mass in T2D 0.57 +/- 0.25 g | `[SNIPPET: S33]`; controls about 0.9 g `[RECALLED]` |
| p | Derived first-order net loss rates: 39% in 10 y = 1.4e-4 /day; 63% in 10 y = 2.7e-4 /day; for comparison 50% in 4 weeks (Akita-like) = 2.5e-2 /day | `[RUN]`; the 10 y and 4 week durations are `[ASSUMED]` illustrations |
| q | T1D: loss at onset falls with age; regression 85.5% - 2.15% per year of age (patients dying within 3 weeks of diagnosis) = 83% at 1 y, 64% at 10 y, 43% at 20 y; onset set by capacity vs body-weight-scaled demand | `[SNIPPET: S25]`, values `[RUN]` |
| r | Human 50% pancreatectomy: fasting glucose rises; fractional beta-cell area and proliferation unchanged (no regeneration, unlike rodents). Healthy donors: 7 of 28 with abnormal glucose tolerance at 1 y. A later cohort of 13: 2 IFG, 1 IGT, 3 both, 1 diabetes | `[SNIPPET: S27, S28]` |
| s | Rat 90% pancreatectomy: moderate fed hyperglycaemia for 6 weeks with normal weight and plasma insulin, selective loss of glucose-induced secretion; related study: fed hyperglycaemia at 3 weeks, fasting hyperglycaemia by 14 weeks. Rat 60% pancreatectomy: normoglycaemia, remaining beta cells unharmed | `[SNIPPET: S26]` |
| t | Perk-/- mice: pancreas develops normally; postnatal ER distension, IRE1 activation, cell death, progressive diabetes and exocrine insufficiency; beta cells lost before alpha cells | `[SNIPPET: S35]` |
| u | Beta-cell Wfs1 knock-out: progressive glucose intolerance and insulin deficiency by 12 weeks, reduced mass, more apoptosis, raised BiP, dilated ER. Whole-body Wfs1-/- mice have mild or no diabetes unless stressed (overt by 16 weeks on the A-y background). Human Wolfram: diabetes at median age 6 y | `[SNIPPET: S36]` |

### 3.2 Acceptance tests
| ID | Species | Protocol | Metric | Pass range | Tier | Basis |
|---|---|---|---|---|---|---|
| S01 | both | thapsigargin (SERCA block) step, 24 h | order of half-maximal times | eIF2a-P < XBP1s < ATF4 <= CHOP < BiP; apoptosis hazard rises last | MUST | a, b |
| S02 | both | same | clock | eIF2a-P t50 under 1 h; CHOP t50 3-10 h; hazard at least 3x baseline by 24 h and under 1.5x at 2 h | SHOULD | b |
| S03 | both | thapsigargin 2 h then washout | recovery | markers return to within 20% of baseline within 24 h; no commitment | SHOULD | adaptive UPR `[RECALLED]` |
| S04 | both | tunicamycin-like (misfolding load without Ca depletion) | XBP1s onset | later than with thapsigargin | INFO | a |
| S05 | both | chronic 2x secretory demand (e.g. organism glucose 8 mM) for 4 weeks | outcome | adaptive: chaperone capacity up, hazard under 2x baseline, no collapse | MUST | compensation is the normal response (l, B6 background) |
| S06 | both | in vitro 48-96 h, 5.5 vs 25-33 mM glucose | cumulative apoptotic fraction | baseline 0.2-1.5%; high glucose 1.5-4x baseline | SHOULD | e, g |
| S07 | both | palmitate-like lipotoxic input 0.5 mM, 48-96 h | apoptosis fold | 2-9x baseline; larger than equimolar oleate-like input (1-1.5x) | SHOULD | c, d, e |
| S08 | mouse-cell-line vs human profile | palmitate x glucose 2x2 | interaction | synergy allowed in rodent profile; not required (and reported) in human profile | INFO | f |
| S09 | mouse | high glucose 4-6 days with Bim or Puma or Bax removed | apoptosis | at least 50% lower than wild-type; removing extrinsic-pathway inputs changes nothing | SHOULD | h |
| S10 | human | no stress, adult | per-capita birth and death rates | each 0.5e-4 to 5e-4 /day; mass drift under 1% per year | MUST | m |
| S11 | mouse | no stress, young adult | per-capita birth and death rates | 0.5-3 %/day | SHOULD | `[XREF: research_stress.md 8.7]` |
| S12 | human | T2D-like run (see O-tests) at diagnosis and +10 y | fractional beta-cell mass deficit | 20-65% at 0-15 y after onset; continues to fall after onset | SHOULD | n, o |
| S13 | human | same | apoptosis rate relative to matched non-diabetic run | 2-10x | SHOULD | n |
| S14 | human | same | replication rate | not increased enough to compensate (under 2x) | SHOULD | n, r |

---------------------------------------------------------------------------------------------------

## 4. ORGANISM LAYER targets

### 4.1 Facts
| # | Fact | Provenance |
|---|---|---|
| a | Diagnostic thresholds: diabetes if fasting plasma glucose at least 7.0 mM (126 mg/dl) or HbA1c at least 6.5% (48 mmol/mol); impaired fasting glucose 100-125 mg/dl (5.6-6.9 mM); impaired glucose tolerance 2-h 140-199 mg/dl (7.8-11.0 mM) | `[SNIPPET: S41, S27]`; 2-h OGTT diabetes threshold 11.1 mM `[RECALLED: ADA Standards of Care]` |
| b | Estimated average glucose (mg/dl) = 28.7 x HbA1c(%) - 46.7 (R2 0.84); mmol/l form 1.5944 x HbA1c - 2.5944. HbA1c 6.5% = 7.8 mM mean; 7% = 8.6 mM | `[SNIPPET: S41]`, values `[RUN]` |
| c | HOMA-IR = glucose(mM) x insulin(uU/ml) / 22.5; HOMA-B(%) = 20 x insulin / (glucose - 3.5). Normalised so that 4.5 mM and 5 uU/ml give IR = 1 and B = 100% | `[SNIPPET: S41]`, normalisation `[RUN]` |
| d | Insulin sensitivity x beta-cell function is a hyperbola (product constant = disposition index) in 93 healthy subjects with normal fasting glucose; measurable deviation at very low sensitivity; OGTT-derived indices do not always give a hyperbola | `[SNIPPET: S40]` |
| e | Normal fasting glucose 4-5.5 mM; fasting insulin about 3-15 uU/ml (20-90 pM) in lean adults; fasting C-peptide 0.3-0.8 nM | `[RECALLED]` |
| f | Topp model fixed points: physiological 100 mg/dl, 10 uU/ml, 300 mg mass; saddle at 250 mg/dl; pathological 600 mg/dl with zero mass | `[XREF: research_stress.md 8.1]` |
| g | Glucose begins to rise at about 50% beta-cell loss in humans; rodents tolerate more | `[XREF: research_stress.md 8.7]`, r and s of section 3.1 |

### 4.2 Acceptance tests
| ID | Species | Protocol | Metric | Pass range | Tier | Basis |
|---|---|---|---|---|---|---|
| O01 | human | reference genotype, reference insulin sensitivity, steady state | fasting glucose; fasting insulin | 4.3-5.6 mM; 3-15 uU/ml; HOMA-IR 0.5-2.5; HOMA-B 60-200% | MUST | a, c, e |
| O02 | human | insulin sensitivity scanned 2x down to 4x down, steady state | fasting glucose; secretion x sensitivity | glucose stays below 6.1 mM down to at least 2x resistance; log(secretion) vs log(sensitivity) slope -0.7 to -1.3 over the compensated range | MUST | d |
| O03 | human | same, further | failure point | a finite critical insulin sensitivity exists below which fasting glucose passes 7.0 mM; report it as the genotype's **safety margin** | MUST | f; this is the central scalar for the screen (section 7) |
| O04 | human | acute removal of 50% of beta cells, 1 y | fasting glucose; 2-h OGTT | fasting rises 0.2-1.0 mM and stays below 7.0 in the reference individual; mass does not regrow by more than 10%; across a virtual population 15-55% reach IFG/IGT and under 15% reach diabetes at 1 y | SHOULD | r of section 3.1 |
| O05 | mouse | acute removal of 60% and of 90% | glycaemia | 60%: normoglycaemia; 90%: fed hyperglycaemia within 3 weeks, fasting hyperglycaemia later, secretory defect in the remnant | SHOULD | s of section 3.1 |
| O06 | human | graded acute removal | fraction removed that gives fasting 7.0 mM at 1 y | 50-80% in the reference individual; falls when insulin resistance is raised | SHOULD | g; q of section 3.1 |
| O07 | human | autoimmune-attack knob, onset at age 5 vs 20 | mass deficit at onset | larger at younger age (about 60-90% vs 30-60%) if demand scales with body weight | INFO | q of section 3.1 |
| O08 | human | T2D-like progression (resistance ramp over years) | sequence | hyperinsulinaemic compensation -> IFG -> diabetes; years, not days; mass deficit at onset 0-40% | SHOULD | n, o of section 3.1 |
| O09 | both | any run | reporting | fasting glucose, HbA1c estimate (via b with simulated mean glucose), HOMA pair, disposition index, mass fraction, time to first crossing of 7.0 mM | MUST (interface) | a-d |

---------------------------------------------------------------------------------------------------

## 5. GENE LAYER targets (genotype -> phenotype)

Each row gives what the simulator must show when the gene's mapped parameters are perturbed. "Model mapping" is the
`[ASSUMED]` first-pass mechanism to implement; the outcome column carries the provenance of the fact.

### 5.1 Monogenic anchors and knock-outs
| ID | Genotype | Model mapping `[ASSUMED]` | Required outcome | Pass range | Tier |
|---|---|---|---|---|---|
| G01 | GCK het LoF (human) | glucokinase Vmax x0.5 (beta cell; optionally liver) | regulated set-point shift, lifelong, non-progressive: fasting glucose 5.4-8.3 mM, HbA1c 5.8-7.6% `[SNIPPET: S50]`; small OGTT increment `[SNIPPET: S50]`; no extra beta-cell loss `[RECALLED]` | fasting 5.5-8.3 mM; mass loss over 30 y within 5% of reference; secretion threshold shifted up 1-3 mM | MUST |
| G02 | Gck+/- (mouse) | same | overnight fasting glucose about +25%; glucose intolerance; on high-fat diet fails to compensate `[SNIPPET: S58]` | fasting +10-40%; with insulin-resistance knob: margin (O03) reduced | SHOULD |
| G03 | GCK hom LoF | Vmax x0-0.05 | permanent neonatal diabetes `[SNIPPET: S58]` | fasting above 7 mM from t = 0 without any cell loss | MUST |
| G04 | GCK activating (e.g. V455M) | glucose S0.5 lowered and/or Vmax raised | hyperinsulinaemic hypoglycaemia; lower threshold for secretion; one case with fasting glucose 2.1-2.9 mM `[SNIPPET: S58]`; threshold about 2-3 mM `[RECALLED: Glaser et al. 1998 NEJM 338:226]` | fasting 2-4 mM; secretion threshold below 4 mM | MUST (hold-out) |
| G05 | KCNJ11 / ABCC8 GoF (PNDM) | K(ATP) ATP-sensitivity reduced (Ki up) or open probability up | beta cell stays hyperpolarised at high glucose; diabetes from birth; severity graded with ATP-insensitivity `[RECALLED: Ashcroft reviews]`; firing abolished at Ki x1.7 in one model `[SNIPPET: S16]` | F28 passes; fasting above 7 mM for strong alleles; graded for weak | MUST |
| G06 | G05 + sulfonylurea | add K(ATP) block | 44 of 49 patients (90%) stopped insulin; HbA1c 8.1% -> 6.4% at 12 weeks; secretion responds better to oral glucose/meal than to i.v. glucose `[SNIPPET: S51]` | secretion restored to at least 50% of reference; incretin (cAMP) amplification still works under drug | SHOULD (hold-out) |
| G07 | G05 chronic | hyperglycaemia feeding back on identity | loss of insulin content and beta-cell identity that reverses when glucose is normalised `[RECALLED: Wang et al. 2014 Cell Metab 19:872; Brereton et al. 2014 Nat Commun 5:4639]` | functional mass falls while cell number does not; recovers within weeks of normoglycaemia | INFO |
| G08 | KCNJ11 / ABCC8 LoF (congenital hyperinsulinism) | K(ATP) conductance x0-0.1 | depolarised and secreting at low glucose; diazoxide-unresponsive; hypoglycaemia `[RECALLED]`; mouse knock-outs are much milder than humans `[RECALLED: Seghers 2000; Miki 1998]` | spiking at 3 mM; F20 fails (as it should); fasting below 3.5 mM in human profile | MUST |
| G09 | Ins2 C96Y Akita het (mouse) | fraction of proinsulin that cannot fold (dominant-negative on wild-type folding) | hyperglycaemia by 3-4 weeks, progressive, worse in males; CHOP induction and beta-cell apoptosis; reduced mass `[SNIPPET: S20, S21]` | fasting crosses diabetic threshold between day 14 and day 42; CHOP at least 2x; mass below 70% by 12 weeks | MUST |
| G10 | G09 + Chop-/- | CHOP -> apoptosis link removed | onset delayed 8-10 weeks, not prevented `[SNIPPET: S20]` | delay 4-14 weeks; diabetes still occurs | MUST (hold-out; first digenic check) |
| G11 | INS misfolding mutations (human) | as G09 | permanent neonatal diabetes, typically diagnosed in first 6 months `[RECALLED: Stoy et al. 2007 PNAS 104:15040]` | diabetes within first year of simulated life | SHOULD |
| G12 | EIF2AK3 (PERK) hom LoF | PERK branch removed: no translational attenuation, no ATF4/CHOP via PERK | normal development then postnatal ER distension, death, progressive diabetes (mouse) `[SNIPPET: S35]`; human Wolcott-Rallison neonatal/infant diabetes `[SNIPPET: S35]` | diabetes within 2-6 weeks (mouse profile); death occurs although CHOP induction via PERK is absent (so the model needs a PERK-independent death route such as IRE1/JNK or load overflow) | MUST |
| G13 | WFS1 hom LoF | ER Ca handling and UPR set-point impaired | human: diabetes at median 6 y `[SNIPPET: S36]`; beta-cell-specific mouse knock-out: intolerance by 12 weeks, mass down, apoptosis up, BiP up; whole-body mouse mild `[SNIPPET: S36]` | human profile: onset 2-15 y; mouse profile: intolerance without overt fasting diabetes unless a second hit is added | SHOULD |
| G14 | HNF1A het | reduced expression of glycolytic/mitochondrial and transport genes; progressive | progressive secretory defect; 63% diabetic by 25 y, 79% by 35 y `[SNIPPET: S52]`; marked sulfonylurea sensitivity, low renal threshold `[RECALLED]` | normoglycaemic in childhood, onset 10-40 y across a virtual population; tolbutamide response preserved | SHOULD |
| G15 | HNF4A het | as G14 with early hypersecretion | birth weight +790 g, neonatal hypoglycaemia in about 15%, diabetes later `[SNIPPET: S52]` | biphasic course; only if the mapping has a developmental term | INFO |
| G16 | PDX1 het / hom | identity/insulin-transcription/survival | hom: pancreatic agenesis; het: mild, variable secretion defect (MODY4) `[SNIPPET: S57]`; Pdx1+/- mice: glucose intolerance with more islet apoptosis `[RECALLED: Johnson et al. 2003 J Clin Invest 111:1147]` | het: reduced margin, higher hazard under ER stress; hom: treat as mass = 0 (developmental, outside model scope) | SHOULD |
| G17 | SLC30A8 LoF het | zinc transport into granules; **direction of the mapping is uncertain** | 65% lower T2D risk in carriers of truncating variants `[SNIPPET: S53]`; mouse knock-outs do not show clear protection `[RECALLED]` | margin (O03) increased; flag confidence = low | INFO |
| G18 | G6PC2 LoF | glucose-6-phosphatase futile cycle removed, so net phosphorylation flux rises | knock-out mice: fasting glucose about -15%, fasting insulin unchanged, secretion curve shifted left `[SNIPPET: S54]`; human common allele lowers fasting glucose by about 0.06 mM per allele `[RECALLED: Bouatia-Naji et al. 2008 Science 320:1085]`; allele labelling in the literature is inconsistent `[SNIPPET: S54]` | fasting -5 to -20% (mouse, full knock-out); EC50 lower; fasting insulin within 15% | MUST |
| G19 | TXNIP deletion | lower TXNIP: less thioredoxin inhibition, more Akt/Bcl-xL survival signalling | ob/ob with Txnip nonsense mutation: more obese but protected from diabetes and beta-cell apoptosis, about 3-fold mass; beta-cell knock-out protected from multiple-low-dose streptozotocin with about 50-fold less TUNEL `[SNIPPET: S55]`; caveat: relative mass loss after streptozotocin was as large in mutants, protection came from the higher starting mass `[SNIPPET: S55]` | under severe resistance: mass higher (1.5-4x) and fasting glucose lower than control | SHOULD (hold-out) |
| G20 | Chop-/- on db/db and other models | as G10 | better glycaemia, larger mass, more proliferation, less apoptosis, more antioxidant/UPR expression `[SNIPPET: S22]` | mass at least 1.3x that of db/db-like control at matched time | SHOULD (hold-out) |
| G21 | Bim-/- (or Puma-/-, Bax-/-) | intrinsic-pathway trigger removed | marked protection from glucose toxicity in vitro `[SNIPPET: S31]` | S09 | SHOULD |
| G22 | Lepr db/db-like obesity on two "backgrounds" | same resistance input, different proliferative/adaptive capacity | compensation (B6) vs failure with hyperglycaemia by about 9 weeks (BKS) `[SNIPPET: S23]` | a single capacity parameter change flips the outcome | MUST (demonstrates that background decides penetrance) |

Further digenic and gene x environment checks worth encoding, all `[RECALLED]` and to be verified before use:
Irs1+/- x Insr+/- double heterozygotes (about 40% diabetic vs under 10% for singles; Bruning et al. 1997 Cell 88:561);
Gck+/- x Irs1-/- (overt diabetes; Terauchi et al. 1997 J Clin Invest 99:861);
eIF2a S51A heterozygotes (normal on chow, beta-cell failure on high-fat diet; Scheuner et al. 2005 Nat Med 11:757);
p58IPK-/- x Akita (aggravation; Oyadomari et al. 2006 Cell 126:727);
Irs2-/- (resistance plus failed compensation; Withers et al. 1998 Nature 391:900).
These are the natural positive controls for the epistasis machinery: one secretory or proteostatic lesion plus one demand lesion.

### 5.2 Common-variant effect sizes and what "small" means
| Fact | Provenance |
|---|---|
| TCF7L2 rs7903146: per-T-allele odds ratio 1.41 (1.37-1.46) in a 66-study meta-analysis; 1.46 (1.42-1.51) in another; single studies 1.29-1.40 | `[SNIPPET: S56]` |
| Large T2D meta-analysis: 403 distinct signals; 56 low-frequency and 24 rare index variants at 60 loci, 14 with odds ratio above 2; coding low-frequency variants mostly at or below 1.29 | `[SNIPPET: S56]` |
| Most common-variant signals have per-allele odds ratios of 1.05-1.15 (e.g. KCNJ11 E23K about 1.15, SLC30A8 R325W about 1.12) | `[RECALLED: Mahajan et al. 2018 Nat Genet 50:1505; Gloyn et al. 2003]` |
| Monogenic penetrance: GCK-MODY fasting hyperglycaemia essentially complete from birth `[RECALLED]`; HNF1A 63% by 25 y `[SNIPPET: S52]`; penetrance is lower in unselected cohorts than in clinically ascertained families `[RECALLED: Mirshahi et al. 2022 Am J Hum Genet 109:2018]`; birth weight modifies HNF4A penetrance `[SNIPPET: S52]` | as tagged |

Calibration recipe for small effects `[ASSUMED]`, numbers `[RUN: validation_numbers.py]`. Under a liability-threshold reading with
lifetime prevalence K, an odds ratio corresponds to a shift d of the liability distribution in SD units:

| Odds ratio | d at K = 5% | d at K = 10% | d at K = 20% |
|---|---|---|---|
| 0.35 (SLC30A8 truncating) | -0.45 | -0.50 | -0.56 |
| 1.05 | +0.023 | +0.025 | +0.028 |
| 1.10 | +0.044 | +0.049 | +0.055 |
| 1.15 | +0.065 | +0.072 | +0.081 |
| 1.41 (TCF7L2) | +0.16 | +0.18 | +0.20 |
| 2.0 | +0.34 | +0.37 | +0.41 |
| 5.0 | +0.83 | +0.92 | +0.98 |

Use: (1) build a virtual population (section 7.5) and compute each individual's safety margin M (O03, on a log scale);
(2) tune the spread of non-genetic and background factors so that the fraction with M below the realised demand equals K;
(3) set each common variant's parameter multiplier so that its shift of mean M, in units of SD(M), equals d. A typical GWAS
allele should therefore move the margin by about 0.02-0.08 SD and TCF7L2 by about 0.2 SD; a parameter change that makes a
single common allele diabetic on its own is mis-scaled by one to two orders of magnitude. Acceptance test **G30 (SHOULD)**:
all "common" catalogue variants give d between 0.01 and 0.25; **G31 (MUST)**: no common variant alone crosses the
diagnostic threshold in the reference individual.

---------------------------------------------------------------------------------------------------

## 6. PRIOR ART

### 6.1 Mechanistic genotype -> phenotype simulation
| Work | What it did | Lesson for us | Provenance |
|---|---|---|---|
| Karr et al. 2012 Cell 150:389 | Whole-cell model of *Mycoplasma genitalium*: 525 genes, 28 sub-models of different mathematical type integrated on a common state, more than 1,900 parameters from over 900 papers; simulated 192 wild-type cells and 3,011 single-gene deletants | Modular sub-models with a shared state and a fixed exchange step; every parameter carries a literature reference; single-gene screen as the validation set. Cost: no double mutants were feasible | `[SNIPPET: S60]` |
| Segre, DeLuna, Church, Kishony 2005 Nat Genet 37:77 | FBA growth for all single and double knock-outs of 890 yeast metabolic genes; scaled epistasis gives a trimodal distribution (buffering, aggravating, none) and "monochromatic" interactions between modules | Report epistasis at module level (which pairs of pathways interact), not only gene pairs | `[SNIPPET: S62]` |
| Suthers, Zomorrodi, Maranas 2009 Mol Syst Biol 5:301 | Bilevel optimisation ("SL Finder") enumerates all double and triple synthetic lethals in *E. coli* iAF1260 without brute force; mispredictions used for model curation | Search for *minimal* failing sets instead of enumerating all sets; use failures to curate the model | `[SNIPPET: S62]` |
| Alzoubi et al. 2019 Sci Rep | FBA predicted a minority of measured yeast epistasis; 7 of 29 known synthetic lethals | Predicted interactions are hypotheses; expect low precision | `[SNIPPET: S62]` |
| Beta-cell electrophysiology with mutant channels (Fridlyand-type model with K(ATP) E322K; 1000-cell islet model of neonatal-diabetes mutations with heterogeneity and coupling) | Mutation -> channel parameter -> firing/Ca; suppression of Ca matched clinical severity; reduced coupling predicted to rescue | Direct precedent for our fast-layer gene mapping; severity grading by ATP-sensitivity is a usable validation | `[SNIPPET: S16]` |
| Cardiac "population of models" and channelopathy simulation (long-QT mutations in myocyte models; ensembles of conductances calibrated to experimental ranges) | Closest mature analogue: channel variant -> conductance/gating parameter -> cell phenotype, across an ensemble rather than one parameter set | Adopt the ensemble habit: a genotype effect is a distribution over plausible cells | `[RECALLED: Clancy & Rudy 1999 Nature 400:566; Britton et al. 2013 PNAS 110:E2098; Sarkar & Sobie 2010 PLoS Comput Biol]` |
| Diabetes-progression models (Topp 2000; Ha, Satin, Sherman 2016; Ha & Sherman 2020; De Gaetano 2008; Karin et al. 2016 "dynamical compensation") | Mass/function feedback gives bistability, thresholds and compensation | Organism layer and the notion of a tipping point; see sibling file | `[XREF: research_stress.md sec. 8]` |
| Partitioned polygenic scores / T2D genetic clusters (beta-cell, proinsulin, obesity, lipodystrophy, liver) | Groups risk loci by physiological process | Sanity check for our gene -> module assignment | `[RECALLED: Udler et al. 2018 PLoS Med 15:e1002654]` |

### 6.2 Epistasis definitions
Notation: phenotype W scaled so wild type = 1 and larger = healthier; singles W_a, W_b; double W_ab.

| Name | Null (no interaction) | Score | Comment | Provenance |
|---|---|---|---|---|
| Product (multiplicative) | W_a W_b | eps = W_ab - W_a W_b | Standard in yeast screens; natural for survival fractions | `[SNIPPET: S61]` |
| Log | same null on the log scale | eps = ln W_ab - ln W_a - ln W_b | Equivalent null to Product; symmetric for gains and losses; undefined at W = 0 | `[SNIPPET: S61]` |
| Additive | W_a + W_b - 1 | eps = W_ab - W_a - W_b + 1 | Best supported for small-effect mutations in one comparison | `[SNIPPET: S61]` |
| Min | min(W_a, W_b) | eps = W_ab - min(W_a, W_b) | Null for genes in one linear pathway; equals "highest single agent" in pharmacology | `[SNIPPET: S61]` |
| Bliss independence | effects E = 1 - W combine as E_a + E_b - E_a E_b | identical to Product on W | Use this name when talking to pharmacologists | `[RECALLED: Bliss 1939]` |
| Loewe additivity | dose-equivalence along isoboles | combination index | Right null when two perturbations hit the *same* parameter (two alleles of one gene, or two genes mapped to one parameter) | `[RECALLED: Loewe 1953]` |
| Scaled epistasis | Product | eps / abs(Wref - W_a W_b), Wref = min(W_a, W_b) if eps > 0, else 0 | Normalises to [-1, 1]: -1 synthetic lethal, +1 full buffering | `[RECALLED formula; concept SNIPPET: S62]` |
| Trigenic | Product with digenic terms removed | tau_abc = W_abc - W_a W_b W_c - eps_ab W_c - eps_ac W_b - eps_bc W_a | Yeast cut-off tau below -0.08 at p below 0.05; trigenic network estimated about 100x larger than the digenic one | cut-off and size `[SNIPPET: S61]`; formula `[RECALLED: Kuzmin et al. 2018 Science 360:eaao1729]` |
| General order n | log-scale inclusion-exclusion (Walsh-Hadamard / cumulant expansion) | eps_S = sum over subsets T of S of (-1)^(size S - size T) ln W_T | One formula for all orders; reduces to Log for pairs | `[RECALLED: Weinreich et al. 2013 Curr Opin Genet Dev 23:700]` |
| Statistical epistasis | additive on liability (probit) or on log-odds | deviation from additivity on that scale | What human genetics tests; depends on the scale chosen | `[RECALLED: Phillips 2008 Nat Rev Genet 9:855]` |

A definition has two parts, a phenotype measure and a neutrality function `[SNIPPET: S61]`; the choice changes which
pairs are called interacting. Any monotone non-linear read-out manufactures "epistasis" on one scale that vanishes on another.

### 6.3 Recommendation for this project `[ASSUMED]`
1. **Primary phenotype for epistasis: the safety margin M** = ln(critical insulin resistance at which the physiological
   steady state is lost or fasting glucose reaches 7.0 mM), per genotype (test O03). It is continuous, uncensored (unlike
   time-to-diabetes, which is "never" for most genotypes), defined for protective alleles, and computable by root-finding
   or continuation rather than long time integration. Null: additive on M (i.e. multiplicative on the critical resistance).
   eps_M = M_ab - M_a - M_b + M_wt.
2. **Secondary phenotypes:** (i) fractional beta-cell mass at a fixed horizon under a standard demand scenario, W = B/B_wt,
   scored with the Log definition (independent hazards add in the exponent, so multiplicative survival is the mechanistic
   null); (ii) secretory capacity per cell (function without death); (iii) time to diabetes, reported as a rate 1/T with
   censoring at the horizon, never used alone.
3. **Always report three numbers per pair:** eps on the Log/additive-M scale, the Min-based score, and the scaled score.
   Classify: *synthetic* (both singles compensated, double fails), *aggravating*, *buffering/suppressive* (double no worse or
   better than the worse single, e.g. Chop-/- on Akita), *sign epistasis* (an allele protective alone, harmful in the pair).
4. **Scale-robust calls only.** Flag an interaction as robust if its class is the same under Log and Additive nulls and it
   survives the parameter ensemble (section 7.5): report P(eps below -threshold) across ensemble members, not a single eps.
   Threshold = numerical/stochastic noise floor estimated from replicate wild-type and single-mutant runs.
5. **Higher order:** use the general log-scale formula; report tau only for triples whose constituent pairs have been
   simulated; rank triples by tau and by "minimal failing set" status (no failing proper subset).
6. **Module-level summary:** aggregate eps by (module_a, module_b), where module = parameter group (glucose sensing, K(ATP),
   Ca/exocytosis, proinsulin folding, UPR signalling, redox, mitochondria, survival/BCL-2, proliferation/identity, demand).
   The expected headline, to be tested rather than assumed, is that lesions in *load* (demand, misfolding) interact
   negatively with lesions in *capacity* (UPR, chaperones, antioxidant, proliferation), while lesions inside one linear
   pathway follow the Min null.
7. Two alleles or genes that act on the same parameter are combined by the gene layer's dosage rule first
   (multiplicative on the parameter, capped), and their "interaction" is reported against the Loewe-type expectation
   computed from that parameter's dose-response curve, not as genetic epistasis.

---------------------------------------------------------------------------------------------------

## 7. Making the combinatorial screen tractable

### 7.1 Size of the problem `[RUN: validation_numbers.py]`
| Genes G | Allelic states A (non-reference) | Singles | Pairs | Triples | Quadruples |
|---|---|---|---|---|---|
| 20 | 2 | 40 | 760 | 9,120 | 77,520 |
| 40 | 2 | 80 | 3,120 | 79,040 | 1,462,240 |
| 60 | 2 | 120 | 7,080 | 273,760 | 7,802,160 |
| 60 | 3 | 180 | 15,930 | 923,940 | 39,498,435 |

Wall-clock on 4 cores: 79,040 runs take 0.3 h at 0.05 s per run, 5.5 h at 1 s, 55 h at 10 s, 329 h at 60 s; one million
runs take 3.5 h at 0.05 s and 69 h at 1 s. Multiply by ensemble size and by the number of environments. **Target cost of
one genotype evaluation: under 0.1 s for the screening tier**, which rules out integrating the millisecond electrical
model inside the screen.

### 7.2 Methods and what they cost
| Method | Cost | Use here | Provenance |
|---|---|---|---|
| Morris elementary effects | r (k + 1) runs; k = 50, r = 20 -> 1,020 | First pass over all parameters: mu-star ranks influence, sigma flags non-linearity/interaction. Then fix the unimportant ones | method and metrics `[SNIPPET: S63]`; cost formula `[RECALLED: Morris 1991; Campolongo et al. 2007]`; counts `[RUN]` |
| Sobol indices (Saltelli sampling) | N (k + 2) runs for first and total order, N (2k + 2) with second order; k = 50, N = 1024 -> 53,248 / 104,448 | Second pass on the 10-20 parameters that survive Morris; total-minus-first index measures how much of the variance is interaction; second-order indices are a parameter-space epistasis map | indices `[SNIPPET: S63]`; cost formula `[RECALLED: Saltelli 2002; Saltelli et al. 2010]`; counts `[RUN]` |
| Latin hypercube + partial rank correlation | about 500-2000 runs | Cheap monotone sensitivity and input for the ensemble | `[RECALLED: Marino et al. 2008 J Theor Biol 254:178]` |
| Tools | `SALib` 1.6.0 (Sobol, Morris with groups and optimal trajectories, FAST) installable; `scipy.stats.qmc`, `scipy.stats.sobol_indices` already present | Prefer scipy to avoid a dependency; add SALib only for Morris | `[RUN]`, `[SNIPPET: S63]` |

### 7.3 Recommended architecture for speed `[ASSUMED]`
1. **Time-scale separation with a fast-layer surrogate.** For a given slow state (K(ATP) density, GK activity, ER Ca
   leak, granule pool size, ...) the fast layer is summarised by its minute-averaged outputs: secretion rate, mean cytosolic
   and ER Ca, ATP demand, as functions of glucose. Precompute these maps (grid or low-order fit over glucose and the
   handful of slow variables that enter the fast layer), verify against the full electrical model at random points, and let
   the slow and organism layers call the map. Genes that act only through fast-layer parameters change the map, so the map is
   indexed by those parameters too; keep that set small (Morris tells which).
2. **Steady-state and continuation instead of time integration.** For each genotype solve the slow + organism system for
   its steady state as a function of the demand knob and locate the fold (saddle-node) or the 7.0 mM crossing by bisection
   or pseudo-arclength continuation. This yields the safety margin M directly. Time integration is reserved for hits
   (time-to-diabetes, trajectories) and for systems where the slow layer has no steady state (progressive monotone loss).
3. **Screen in parameter space, read out in genotype space.** Many genes map to few parameters. Build a surrogate of M over
   the P-dimensional vector of log parameter multipliers (quasi-random Sobol design, then Gaussian-process or sparse
   polynomial fit; sparse grids are reasonable up to roughly 10-15 active dimensions) and evaluate every genotype
   combination on the surrogate in microseconds. Re-simulate the top and the most uncertain combinations with the full
   model. Epistasis then has a geometric meaning: curvature of M along the mixed directions.
4. **Hierarchical pruning.** Singles and pairs exhaustively. Triples only if (a) at least one constituent pair has
   non-zero eps, or (b) the three genes hit three different modules that pairwise module-level analysis flags as
   interacting, or (c) random sample for calibration of the false-negative rate of rules a and b (keep a few percent random
   triples precisely to measure what pruning misses).
5. **Monotonicity and minimal failing sets.** If every allele in a set is deleterious-only and the read-out is monotone,
   any superset of a failing set fails; enumerate minimal failing sets (the idea behind SL Finder) and stop expanding them.
   Monotonicity is *not* guaranteed here (protective alleles, CHOP's dual role, K(ATP) LoF x GCK LoF compensation), so the
   rule must be checked on sampled supersets and switched off for genes with sign-variable effects.
6. **Adaptive sampling at the decision boundary.** The interesting set is the boundary between compensated and failing.
   Use active learning (sample where the surrogate's predicted M is near zero or its uncertainty is high) rather than
   uniform coverage.
7. **Engineering:** vectorise the slow layer over genotypes (one stacked ODE or batched Newton solves in numpy), terminate
   integrations with events (threshold crossing or steady state), cache by parameter-vector hash (different genotypes
   often give the same parameter vector), use `multiprocessing` with 4 workers, store results in a tidy table keyed by
   genotype, environment and ensemble member.

### 7.4 Environments are part of the genotype grid
Run every genotype under at least: reference demand; insulin resistance 2x and 4x; a lipotoxic input; an autoimmune-attack
level; and, for mouse validations, pancreatectomy. Gene x environment interaction is scored with the same formulas as
gene x gene, with the environment as a pseudo-locus. Most real examples in section 5 are of this type.

### 7.5 Uncertainty: ensembles and virtual populations
| Approach | Idea | Use here | Provenance |
|---|---|---|---|
| Plausible-patient / virtual-population generation | Sample parameters, keep sets whose outputs lie in observed ranges ("plausible patients"), then select a subset matching observed distributions by acceptance-rejection; later variants use genetic algorithms or Metropolis-Hastings to need fewer plausible patients | Build the wild-type virtual population by filtering on the MUST tests of sections 2-4; the screen runs on 50-200 accepted members | `[SNIPPET: S64]` |
| Populations of models | Same idea in cardiac electrophysiology | Shows it works for excitable-cell models | `[RECALLED: Britton et al. 2013]` |
| Sloppiness | Collective fits constrain few parameter combinations; predictions can still be tight | Do not expect identifiable parameters; propagate ensembles and trust only predictions that are stable across them | `[RECALLED: Gutenkunst et al. 2007 PLoS Comput Biol 3:e189]` |
| Approximate Bayesian computation / history matching | Iteratively discard implausible regions using an emulator | Optional refinement of the ensemble | `[RECALLED]` |
| Effect-size uncertainty | Each gene -> parameter magnitude is itself a distribution whose width encodes the confidence level in the catalogue | Sample magnitudes jointly with background parameters; a combination is reported with P(failure) and P(robust negative epistasis) | `[ASSUMED]` |

Minimum reporting standard per combination `[ASSUMED]`: median and 5-95% interval of M, of mass at horizon, of eps;
fraction of ensemble members in each interaction class; the lowest-confidence mapping involved; whether the result
depends on a single `[ASSUMED]` or `[RECALLED]` parameter (leave-one-assumption-out).

---------------------------------------------------------------------------------------------------

## 8. Known pitfalls

### 8.1 Mouse vs human
| Issue | Detail | Provenance |
|---|---|---|
| Glucose set-point and thresholds | Human secretion threshold and EC50 are lower (EC50 7.9 vs 13.7 mM in one direct comparison); human maximal secretion per islet about one third of mouse | `[SNIPPET: S9, S10]` |
| Ion channels | Human: Na, T-type and P/Q-type Ca channels, BK matter; K(ATP) activity about 10% of mouse; less coupling and more stochastic population response | `[SNIPPET: S5, S6, S14]`; `[XREF: research_secretion.md 7.4]` |
| Oscillations and second phase | Mouse islets burst regularly; isolated islets show a flat second phase while in vivo it rises | `[SNIPPET: S9]` |
| Turnover and regeneration | Rodent beta cells replicate at percent-per-day rates when young and regenerate after pancreatectomy; adult human cells essentially do not (turnover about 1e-4 /day; no regeneration after 50% resection) | `[SNIPPET: S24, S28]`; `[XREF]` |
| Tolerated loss | Rats normoglycaemic after 60% pancreatectomy and only mildly hyperglycaemic after 90%; human glucose rises at about 50% | `[SNIPPET: S26, S28]` |
| Gene phenotypes diverge | Wfs1-null mice: mild or no diabetes vs childhood diabetes in humans; K(ATP) knock-out mice mild vs severe human hyperinsulinism `[RECALLED]`; SLC30A8 loss protective in humans but not clearly in mice `[RECALLED]`; Gck+/- mice mild like humans | `[SNIPPET: S36, S58]` |
| Strain background | db/db compensates on C57BL/6 and fails on C57BLKS; Akita is worse in males; Wfs1 phenotype depends on background | `[SNIPPET: S21, S23, S36]` |
| Two insulin genes | Mouse has Ins1 and Ins2, so one Akita allele is a quarter of insulin alleles; humans have one INS gene | `[RECALLED]` |

Consequence `[ASSUMED]`: keep `mouse` and `human` as separate, named baseline profiles; validate mouse-derived gene facts on
the mouse profile, then ask the human profile the actual research question, and report which profile each claim comes from.

### 8.2 In vitro vs in vivo
- Islet isolation and culture change the response (flat second phase; ATP/ADP 2 -> under 4 in fresh islets but 2.4 -> over 8 after culture) `[SNIPPET: S9, S12]`.
- Lipotoxicity experiments use albumin-bound palmitate at free concentrations far above plasma, for 1-4 days; cell lines
  (INS-1E, INS 832/13) show glucose x palmitate synergy that human islets did not `[SNIPPET: S29]`. Apoptosis percentages from
  culture must not be used directly as in vivo hazard rates: 1% per day would erase a human beta-cell mass in months,
  whereas the T2D autopsy deficits correspond to about 1e-4 to 3e-4 /day net `[RUN]`.
- Autopsy mass estimates are cross-sectional, with large spread (0.57 +/- 0.25 g) and overlap between diabetic and
  non-diabetic subjects `[SNIPPET: S33]`; "deficit" may partly precede diabetes (lower starting mass) rather than be lost
  `[RECALLED]`, and insulin-negative dedifferentiated cells are counted as lost `[XREF: research_stress.md 6.2]`.
- TXNIP example: protection came from a higher starting mass, not from less relative loss `[SNIPPET: S55]`. The simulator should
  distinguish "more cells to begin with" from "lower hazard".

### 8.3 Identifiability
- The validation set is small relative to the number of parameters; several mechanisms can produce the same phenotype
  (reduced secretion per cell vs fewer cells; ER stress vs oxidative stress vs dedifferentiation as the cause of loss).
  Tests in sections 2-5 constrain outputs, not mechanisms.
- Model variables are not assay variables (ATP/ADP, "ER stress level", "ROS"); compare only fold changes or ordered events
  unless a calibration map is stated.
- The slow layer is calibrated largely on rodent time courses with extreme lesions (Akita, Perk-/-, db/db); extrapolating
  to small human effects is exactly where it is least constrained. Section 5.2's liability calibration is a consistency
  condition, not evidence.
- With dynamical compensation (integral feedback via mass or function), steady-state fasting glucose is insensitive to
  many single lesions `[RECALLED: Karin et al. 2016 Mol Syst Biol 12:886]`; fasting glucose alone will then show "no effect"
  for singles and apparent synergy for pairs simply because the pair exhausts the buffer. That is real synthetic behaviour
  of the model, but its location depends on the assumed compensation capacity, which is poorly known in humans. Report
  the margin M and the compensation-capacity parameters alongside every synergy call.

### 8.4 Over-interpretation
- Human genetics finds T2D risk to be close to additive on the liability scale, with few replicated gene-gene
  interactions `[RECALLED]`. A model that predicts widespread strong epistasis among common variants is more likely
  mis-scaled than insightful; strong predicted synergy is most credible among large-effect (monogenic-class) lesions and
  gene x demand combinations, which is also where the experimental examples are.
- Scale dependence: an interaction that disappears under a different null (Log vs Additive) is a property of the read-out.
- FBA precedent: confident-looking in silico interaction maps validated poorly `[SNIPPET: S62]`. Present outputs as ranked
  hypotheses with confidence labels inherited from the weakest mapping in the combination.
- Ascertainment: clinic-derived penetrance and effect sizes overstate population effects `[RECALLED]`.
- Gene -> parameter direction is sometimes unknown (SLC30A8; G6PC2 allele labelling conflicts between sources `[SNIPPET: S54]`;
  TCF7L2 mechanism). Encode such genes with both signs in the ensemble or exclude them from headline results.
- Developmental phenotypes (PDX1, HNF4A neonatal phase, PERK in development, pancreas agenesis) are outside a model of
  the adult cell; represent them only as altered initial mass and say so.
- The screen can only find combinations among genes and mechanisms that were put in; absence of a predicted interaction
  is not evidence of absence.

---------------------------------------------------------------------------------------------------

## 9. Source list for `[SNIPPET: Sxx]` tags
All entries: seen as web-search digests this session (November 2026); pages not opened.

| ID | What | URL(s) returned by the search |
|---|---|---|
| S1 | 1980 Nature paper on islet electrical activity vs glucose | https://www.nature.com/articles/286404a0 |
| S2 | Rorsman & Ashcroft 2018 Physiol Rev 98:117, figure page (mouse islet at 10 and 20 mM) | https://pmc.ncbi.nlm.nih.gov/articles/mid/EMS76872/figure/F5 ; https://pubmed.ncbi.nlm.nih.gov/29212789/ |
| S3 | Rorsman-group patch-clamp in intact mouse islets (resting conductance, -70 mV at 1 mM) | https://pmc.ncbi.nlm.nih.gov/articles/PMC2269694 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC2290696 (digest did not say which statement came from which) |
| S4 | Review statements on firing threshold and K(ATP) at 5 vs 10 mM | https://pmc.ncbi.nlm.nih.gov/articles/PMC5890885 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC7689873 |
| S5 | Hastoy et al. 2018 Sci Rep (EndoC-bH1/2 electrophysiology) | https://www.nature.com/articles/s41598-018-34743-7 |
| S6 | Review of mouse vs human islet electrophysiology | https://pmc.ncbi.nlm.nih.gov/articles/PMC3334273 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC3662377 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC5426601 |
| S7 | Bertram, Satin, Zhang, Smolen, Sherman 2004 Biophys J | https://pmc.ncbi.nlm.nih.gov/articles/PMC1304779 |
| S8 | Reviews on islet oscillations and pulsatile insulin | https://pmc.ncbi.nlm.nih.gov/articles/PMC1796835 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC4331037 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC3120131 |
| S9 | Alcazar & Buchwald 2019 Front Endocrinol 10:680 (perifusion, human vs mouse) | https://pmc.ncbi.nlm.nih.gov/articles/PMC6783504 |
| S10 | Henquin-derived thresholds quoted in secondary sources; Henquin, Dufrane, Nenquin 2006 Diabetes 55:3470 | https://pmc.ncbi.nlm.nih.gov/articles/PMC9312818 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC5849575 |
| S11 | Rorsman & Renstrom 2003 Diabetologia 46:1029 as quoted in later Rorsman-group papers | https://doi.org/10.1007/s00125-003-1153-1 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC2538808 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC169062 |
| S12 | Detimary et al. 1995 J Clin Invest and related (ATP/ADP vs glucose) | https://pmc.ncbi.nlm.nih.gov/articles/PMC185810 ; https://research.dial.uclouvain.be/entities/publication/814d5f46-8dbc-444c-9442-f59c459bcb48 |
| S13 | Varadi/Ravier et al. 2011 Diabetes, D4ER ER-Ca imaging; furaptra ER-Ca filling | https://pmc.ncbi.nlm.nih.gov/articles/PMC3178295 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC2278424 |
| S14 | Braun et al. 2008 Diabetes 57:1618 (human beta-cell channels) | https://pmc.ncbi.nlm.nih.gov/articles/PMC2980734 ; researchgate PDF of the paper |
| S15 | GLP-1 / exendin-4 potentiation of GSIS | https://pmc.ncbi.nlm.nih.gov/articles/PMC3248276 ; https://jci.org/articles/view/42497 |
| S16 | Fridlyand-type beta-cell model with K(ATP) mutation; 1000-cell NDM islet model | https://pmc.ncbi.nlm.nih.gov/articles/PMC2770618 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC5040430 |
| S20 | Oyadomari et al. 2002 J Clin Invest 109:525 (Chop deletion delays Akita) | https://www.jci.org/articles/view/14550 |
| S21 | Jackson Laboratory C57BL/6-Ins2Akita/J strain 003548; MGI genotype record | https://www.jax.org/ (metabolic models page) ; https://www.informatics.jax.org/allele/genoview/MGI:3583907 |
| S22 | Song et al. 2008 J Clin Invest 118:3378 (Chop deletion across models) | https://www.jci.org/articles/view/34587 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC2528909 |
| S23 | db/db time-course and background studies | https://pmc.ncbi.nlm.nih.gov/articles/PMC3855780 ; https://www.jax.org/news-and-insights/jax-blog/2015/july/choosing-among-type-ii-diabetes-mouse-models |
| S24 | Perl 2010 JCEM; Cnop 2010 Diabetologia (lipofuscin); Meier 2008 Diabetes | https://pmc.ncbi.nlm.nih.gov/articles/PMC3697779 ; https://www.dpag.ox.ac.uk/publications/102240/modal |
| S25 | Klinke 2008 PLoS ONE 3:e1374 | https://pmc.ncbi.nlm.nih.gov/articles/PMC2147725 |
| S26 | Bonner-Weir 1983 JCI; Leahy/Bonner-Weir/Weir 1988 (60% px) | https://www.jci.org/articles/view/110910 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC370360 |
| S27 | Kendall et al. 1990 NEJM (hemipancreatectomy donors) | https://experts.umn.edu/en/publications/effects-of-hemipancreatectomy-on-insulin-secretion-and-glucose-to/ ; https://pmc.ncbi.nlm.nih.gov/articles/PMC2494634 |
| S28 | Menge et al. 2008 Diabetes 57:142 (no regeneration after 50% px) | https://link.springer.com/content/pdf/10.1007/s00125-008-1219-1.pdf ; https://www.ncbi.nlm.nih.gov/pubmed/22079939 |
| S29 | Maedler 2001 Diabetes 50:69 (rat); 2003 Diabetes 52:726 (human); Sargsyan & Bergsten 2011 | https://www.jci.org/references/scholar/22741/B12 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC3141549 |
| S30 | Cunha et al. 2008 J Cell Sci 121:2308 (lipotoxic ER stress) | https://pmc.ncbi.nlm.nih.gov/articles/PMC3675788 ; https://cob.silverchair.com/jcs/article-pdf/1372501/2308.pdf |
| S31 | McKenzie et al. 2010 Diabetes 59:644 (Bim/Puma/Bax) | https://pmc.ncbi.nlm.nih.gov/articles/PMC2828664 ; https://www.pubmed.gov/24625983/ |
| S32 | Butler et al. 2003 Diabetes 52:102 | https://pubmed.ncbi.nlm.nih.gov/12502499/ ; https://pmc.ncbi.nlm.nih.gov/articles/PMC2811441 |
| S33 | Rahier et al. 2008 Diabetes Obes Metab; Henquin & Rahier alpha-cell follow-up | https://serval.unil.ch/notice/serval:BIB_B150046B7E0C ; https://pmc.ncbi.nlm.nih.gov/articles/PMC4008010 |
| S34 | Islet/INS-1 UPR time-course studies (XBP1 splicing, eIF2a, CHOP) | https://pmc.ncbi.nlm.nih.gov/articles/PMC2628616 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC2528859 |
| S35 | Harding et al. 2001 Mol Cell (Perk-/-); EIF2AK3 / Wolcott-Rallison reviews | https://pubmed.ncbi.nlm.nih.gov/11430819/ ; https://pmc.ncbi.nlm.nih.gov/articles/PMC133833 |
| S36 | Riggs 2005 Diabetologia (beta-cell Wfs1 KO); whole-body Wfs1 KO; Barrett 1995 Lancet (Wolfram natural history) | https://link.springer.com/doi/10.1007/s00125-005-1947-4 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC1051091 |
| S40 | Kahn et al. 1993 Diabetes 42:1663 (hyperbolic DI); reviews | https://en.wikipedia.org/wiki/Disposition_index ; https://pmc.ncbi.nlm.nih.gov/articles/PMC10836807/ |
| S41 | HOMA (Matthews 1985); ADAG eAG (Nathan 2008); ADA diagnostic criteria | https://en.wikipedia.org/wiki/Homeostatic_model_assessment ; https://pubmed.ncbi.nlm.nih.gov/18540046/ ; https://professional.diabetes.org/eag |
| S50 | Chakera et al. 2015 Diabetes Care (GCK-MODY management) | https://ore.exeter.ac.uk/repository/handle/10871/18083 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC4186945 |
| S51 | Pearson et al. 2006 NEJM 355:467 (Kir6.2 sulfonylurea switch) | https://discovery.dundee.ac.uk/en/publications/switching-from-insulin-to-oral-sulfonylureas-in-patients-with-dia/ ; https://clinicaltrials.gov/study/NCT00334711 |
| S52 | HNF1A/HNF4A penetrance and phenotype reviews; Pearson 2007 (HNF4A macrosomia) | https://www.ncbi.nlm.nih.gov/books/NBK532900/ ; https://pubmed.ncbi.nlm.nih.gov/17407387/ |
| S53 | Flannick et al. 2014 Nat Genet 46:357 (SLC30A8 LoF protective) | https://pubmed.ncbi.nlm.nih.gov/24584071/ ; https://www.nature.com/articles/ng.2934.pdf |
| S54 | G6pc2 knockout / rs560887 studies | https://pmc.ncbi.nlm.nih.gov/articles/PMC5380368 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC7331801 |
| S55 | Chen et al. 2008 FASEB J 22:3581 (TXNIP deficiency); Masson 2009 caveat | https://pmc.ncbi.nlm.nih.gov/articles/PMC2537437 ; https://hal.archives-ouvertes.fr/hal-01187491/ |
| S56 | TCF7L2 meta-analyses; Mahajan et al. 2018 Nat Genet 50:1505 (403 signals) | https://snpedia.com/index.php/Rs7903146 ; https://www.gwern.net/doc/genetics/heritable/2018-mahajan.pdf |
| S57 | PDX1 homozygous agenesis / heterozygous MODY4 (OMIM, PhenoDis) | https://iegext02.helmholtz-munich.de/phenodis/disease/show/10975 ; OMIM *600733 |
| S58 | GCK activating mutations (hyperinsulinism); homozygous inactivating PNDM; Gck+/- mice | https://pmc.ncbi.nlm.nih.gov/articles/PMC6825936 ; https://www.informatics.jax.org/allele/allgenoviews/MGI:2176806 ; https://www.mousephenotype.org/data/genes/MGI:1270854 |
| S60 | Karr et al. 2012 Cell 150:389 (whole-cell model) | https://pubmed.ncbi.nlm.nih.gov/22817898/ ; https://pmc.ncbi.nlm.nih.gov/articles/3413483 |
| S61 | Mani et al. 2008 PNAS (four definitions); Kuzmin et al. 2018 Science (trigenic) | https://pmc.ncbi.nlm.nih.gov/articles/PMC2265146 ; https://boonelab.ccbr.utoronto.ca/supplement/kuzmin2018/ |
| S62 | Segre et al. 2005 Nat Genet; Suthers et al. 2009 Mol Syst Biol (SL Finder); Alzoubi 2019 Sci Rep | https://www.nature.com/articles/ng1489 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC2736653 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC6694147 |
| S63 | SALib / Morris / Sobol methods | https://pypi.org/project/SALib/ ; https://www.jstatsoft.org/article/download/v102i05/4275 |
| S64 | Allen, Rieger, Musante 2016 CPT:PSP; Rieger et al. 2018 Prog Biophys Mol Biol (virtual populations) | https://www.biorxiv.org/content/early/2015/10/06/028548.full.pdf+html ; https://pubmed.ncbi.nlm.nih.gov/29902482/ |

---
End of research sweep 4 of 4.
