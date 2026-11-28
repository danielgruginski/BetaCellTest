# Research sweep 2 of 4 — SLOW LAYER + ORGANISM LAYER
## Beta-cell stress, death, identity loss, mass dynamics, and how loss becomes diabetes

Scope: published mathematical models and quantitative biology needed for the slow cell layer (hours-months) and the population/organism layer (days-years) of the `betacell` package. This is hypothesis-generating research software, not a clinical predictor.

---

## 0. How to read this file: provenance tags and what was actually opened

Every number, equation and gene claim carries one of these tags.

| Tag | Meaning |
|---|---|
| `[SOURCED-FILE: ...]` | I downloaded the machine-readable model file this session and read the equations/values directly from it. Strongest tag. |
| `[SOURCED-SNIPPET: ...]` | Seen this session in a web-search result summary (text returned by the search tool, usually from an abstract or a secondary review). The full text was NOT opened. Treat as "probably right, verify before publication". |
| `[DERIVED]` | Arithmetic I did this session from SOURCED values (script or hand calculation shown). |
| `[RECALLED: citation]` | From memory, unverified this session. Citation is my best recollection; details (volume, year, exact values) may be wrong. |
| `[ASSUMED]` | A modelling choice proposed here; no literature claim. |

### Access conditions this session
- `WebFetch` FAILED for every host tried (arxiv.org, pmc.ncbi.nlm.nih.gov, models.physiomeproject.org: DNS not resolvable from the session). No journal full text was opened.
- `WebSearch` WORKED (returns summaries + URLs only). One query was rejected by the search tool itself (unrelated tool-side error), not retried.
- `curl` to `raw.githubusercontent.com` WORKED. This gave three high-value primary artifacts:
  1. BioModels curated SBML mirror `sys-bio/temp-biomodels` (path pattern `https://raw.githubusercontent.com/sys-bio/temp-biomodels/main/final/BIOMD0000000NNN/BIOMD0000000NNN_url.xml`). The mirror contains IDs 1-706 only (IDs 707-1100 all returned 404).
  2. Arthur Sherman lab model files `artielbm/artielbm.github.io` (`Models/Pathogenesis/human.ode`, `ZDF.ode`; `Models/Pathways/pathway_xpp/pathway.ode`).
  3. PySB `pysb/examples/earm_1_0.py` (Albeck 2008 EARM 1.0).
- Local copies (untrusted downloads, kept out of the repo): `/tmp/claude-0/-home-user/401f2697-cd68-55dc-88f9-2ec89f1f6e63/scratchpad/dl/` (`biomodels/*.xml`, `artie/*.ode`, `earm/earm_1_0.py`, `names.txt` = index of the 697 model names found in the mirror). SBML dump helper: `/tmp/claude-0/-home-user/401f2697-cd68-55dc-88f9-2ec89f1f6e63/scratchpad/scripts/sbmldump.py` (needs `python-libsbml`, installed to `scratchpad/pylib`, NOT into the project).

### Models obtained as files (fully SOURCED equations + parameters)
| Model | File | Role in our simulator |
|---|---|---|
| Topp 2000 betaIG | BIOMD0000000341 | organism layer baseline |
| Ha, Satin, Sherman 2016 | `human.ode`, `ZDF.ode` | organism layer, primary template |
| Ha & Sherman 2020 | `pathway.ode` | organism layer with meals / exocytosis / HGP |
| Palmer 2014 (IL-1beta in T2DM; De Gaetano-type glucose/insulin/beta core) | BIOMD0000000620 | cytokine-dependent apoptosis/replication, HbA1c readout |
| Maree 2006 (T1D onset, Copenhagen model) | BIOMD0000000381 | optional immune module |
| Erguler 2013 UPR | BIOMD0000000446 | slow layer UPR template (3 branches -> CHOP -> BCL2/BH3/BAX) |
| Diedrichs 2018 UPR (data-entrained, MEF) | BIOMD0000000703 | slow layer UPR with real time units (min) |
| Legewie 2006 intrinsic apoptosis | BIOMD0000000102 | bistable/irreversible caspase switch |
| Albeck 2008 EARM 1.0 | `earm_1_0.py` (BIOMD0000000220) | snap-action, variable-delay death switch |
| Clarke 2000 one-hit | BIOMD0000000538 | constant-hazard death kinetics |

NOT obtained (equations below are RECALLED or absent): Trusina 2008/2010, Eissing 2004, Fussenegger 2000, Bagci 2006, De Gaetano 2008 original, Karin 2016, Ribbing 2010, Khadra 2009/2011, Mahaffy & Edelstein-Keshet 2007, Jaberi-Douraki 2014/2015, Nevo 2004. To verify later: allow `pmc.ncbi.nlm.nih.gov`, `www.ebi.ac.uk`, `arxiv.org` in the session network settings.

---

## 1. Insulin biosynthesis load (the "client protein" flux into the ER)

### 1.1 Quantities
| Quantity | Value | Provenance |
|---|---|---|
| Max preproinsulin synthesis | up to ~6,000 molecules/s per beta cell (= 3.6e5 /min) | `[SOURCED-SNIPPET: Frontiers Cell Dev Biol 2025 review 10.3389/fcell.2025.1502469, citing Schuit 1991 and Liu 2018; also Arunagiri/Arvan Ann NY Acad Sci]` |
| "~1 million proinsulin molecules/min" | 1e6 /min (= 1.7e4 /s) | `[RECALLED: Scheuner & Kaufman 2008 Endocr Rev 29:317]`. NOT confirmed this session; it is ~3x the 6,000/s figure. Use 3.6e5-1e6 /min as the uncertainty range for max stimulated synthesis. |
| Proinsulin share of protein synthesis | up to ~50% of total under stimulation | `[SOURCED-SNIPPET: search summary of beta-cell ER stress reviews]`; `[RECALLED: 30-50%, Schuit 1988/1991]` |
| Glucose effect on biosynthesis | 25-fold rise in insulin-immunoreactive synthesis over 60 min in purified rat beta cells; sigmoidal dose-response produced by recruitment of cells, not graded per-cell activity | `[SOURCED-SNIPPET: Schuit, In't Veld, Pipeleers 1988 PNAS 85:3865, abstract]` |
| Recruitment in human beta cells | fraction of cells in active protein synthesis 15% at 0 mM, 60% at 5 mM, 82% at 10 mM glucose | `[SOURCED-SNIPPET: PMC507747]` |
| Glucose threshold for biosynthesis | lower than for secretion (~2-4 mM vs ~5-6 mM); half-max ~5-7 mM; acute control is translational (first ~2 h), then transcriptional/mRNA stability | `[RECALLED: Ashcroft 1978; Alarcon/Rhodes; Welsh 1985]` |
| Fraction of new proinsulin misfolded (healthy) | "up to 20%" | `[RECALLED: Sun, Arvan et al. 2015 Mol Aspects Med; Liu et al. 2018 Diabetes Obes Metab]`. A search summary gave "about 5-15% ... in a 10-min labelling period in human islets and beta-cell lines" but the snippet was truncated: `[SOURCED-SNIPPET, ambiguous]`. Modest misfolding (disulfide mispairing, intermolecular disulfide complexes) is "a natural by-product of proinsulin biosynthesis" `[SOURCED-SNIPPET: same search]`. |
| Granules per beta cell | ~10,000 | `[SOURCED-SNIPPET: Rorsman & Renstrom 2003 Diabetologia 46:1029]` |
| Insulin per granule | ~1.6 amol = 8 fg = ~1e6 molecules | `[SOURCED-SNIPPET: secondary citation of Rorsman & Renstrom 2003 by Eliasson/Rorsman review]` |
| Docked granules | ~600 docked; further ~1,500 within 0.2 um of membrane | `[SOURCED-SNIPPET: Rorsman-group review]` |
| Insulin content per cell | ~1e10 molecules = ~16 fmol = ~80 pg (10,000 x 8 fg) | `[DERIVED]`; literature range ~20-80 pg/cell `[RECALLED]` |
| Whole-body insulin secretion | ~0.5 U/kg/day, ~35 U/day, 1 U ~ 6 nmol; ~1e9 beta cells (~1 g) | `[RECALLED]` |
| Mean per-cell secretion | 35 U/day x 6 nmol/U / 1e9 cells = 0.21 fmol/day = 1.3e8 molecules/day = ~1,500 molecules/s = ~130 granules/day = ~1.3% of store/day | `[DERIVED from RECALLED inputs]`. Consistent with a max synthesis rate of 6,000/s (mean demand ~25% of max). |
| Proinsulin ER exit / conversion | ER exit t1/2 ~10-20 min; proinsulin->insulin conversion t1/2 ~30-60 min; total ~2-3 h to mature granule | `[RECALLED: Steiner; Rhodes & Halban 1987]` |
| Granule lifetime if not secreted | half-life ~3-5 days, then crinophagy/autophagy | `[RECALLED: Halban & Wollheim 1980]` |
| Insulin mRNA half-life | ~29 h at low glucose, ~77 h at high glucose | `[RECALLED: Welsh et al. 1985]` |

### 1.2 Proposed load sub-model `[ASSUMED, structure follows Trusina/Erguler/Diedrichs]`
```
J_syn(G, mRNA, eIF2a_free) = k_tl * mRNA_ins * T(G) * a(eIF2aP)          # molecules/min/cell
T(G)       = T_min + (1-T_min) * G^nT / (K_T^nT + G^nT)                  # translational drive
a(eIF2aP)  = 1 / (1 + eIF2aP/K_E)                                        # PERK attenuation (Diedrichs form, KE=3)
dP_u/dt    = J_syn - k_fold*phi*P_u - k_erad*P_u - k_agg*P_u^2           # unfolded/misfolded proinsulin in ER
dP_f/dt    = k_fold*phi*P_u - k_exit*P_f                                 # folded proinsulin awaiting export
dGran/dt   = k_exit*P_f/N_per_gran - k_sec(G,...)*Gran - k_crino*Gran    # granule store
phi        = folding capacity = f(BiP_free, PDI/ERO1 redox, Ca_ER, ATP)  # see sections 2-3
```
Suggested defaults: `k_tl*mRNA*T(max)` = 3.6e5 /min (range to 1e6) ; `K_T` = 5.5 mM, `nT` = 3-4, `T_min` = 0.04 (25-fold span `[SOURCED-SNIPPET Schuit 1988]`); baseline misfold fraction `k_erad/(k_fold*phi+k_erad)` = 0.1-0.2; `k_exit` = ln2/15 min; `k_crino` = ln2/4 d; `N_per_gran` = 1e6. All `[ASSUMED]` values chosen to match the table above.

Gene hooks: INS (dominant misfolding mutations, Akita-like C96Y = raises misfold fraction and poisons WT folding), WFS1, EIF2AK3, DNAJC3, PDIA6, ERO1B, SEL1L/HRD1 (ERAD), SLC30A8/PCSK1 (granule maturation), CPE.

---

## 2. ER stress and the UPR

### 2.1 Erguler, Pieri, Deltas 2013 (BMC Syst Biol 7:16) — FULL MODEL `[SOURCED-FILE: BIOMD0000000446]`
Three sensors (IRE1, PERK, ATF6) held inactive by BiP; unfolded protein (UFP) titrates BiP away. Units are ARBITRARY concentration (acu) and time (atu) units (the SBML time unit is labelled "atu"); a search summary of the paper states "most of its parameter values have not been measured experimentally" `[SOURCED-SNIPPET: PMC3695880]`. Use for topology and qualitative regimes, not absolute kinetics.

Conservation / algebraic rules:
```
UFP   = UFPT - BiUFP
BiP   = BiPT - BiRE1 - BiATF - BiPER - BiUFP
IRE1  = IRE1T - BiRE1 - n*IRE1A          (n = 4, oligomer)
PERK  = PERKT - BiPER - n*PERKA
ATF6  = ATF6T - BiATF
spliceRate = EMM(mXbp1u, 0.5*n*IRE1A, krcSplice, ksplice)
eIF2a (unphosphorylated) = eIF2aT * fGK(kphos*0.5*n*PERKA, kdephos*(GADD34 + CReP), J/eIF2aT, K/eIF2aT)
BCL2 = BCL2T - BH3BCL2 - BAXmBCL2 ;  BH3 = BH3T - BH3BCL2 ;  BAXm = BAXmT - BAXmBCL2
mUFPT = 13   (client mRNA level = the "load" input)
EMM(S,E,Km,kcat) = 0.5*kcat*(S+E+Km - sqrt((S+E+Km)^2 - 4*S*E))        (tight-binding Michaelis-Menten)
fGK(v,u,J,K)     = 2uK / (G + sqrt(G^2 - 4(v-u)uK)),  G = (v-u) + vJ + uK   (Goldbeter-Koshland)
```
Rates (v), exactly as in the file:
```
UFPT:    + ktrUFP*mUFPT*[eIF2a/eIF2aT if extATT==1 else 1]  - kdUFP*UFPT - kbu*BiUFP*UFPT
BiUFP:   + tmr*kf*BiP*UFP  - tmr*kr*BiUFP
BiRE1:   + tmr*kf*BiP*IRE1 - tmr*kr*BiRE1
BiATF:   + tmr*kf*BiP*ATF6 - tmr*kr*BiATF
BiPER:   + tmr*kf*BiP*PERK - tmr*kr*BiPER
IRE1A:   + tmr*kff*IRE1^n  - tmr*kr*IRE1A
PERKA:   + tmr*kff*[UFP if switch==1 else 1]*PERK^n - tmr*kr*PERKA/(1+extPERK*UFP)
ATF6T:   + ktrATF6*mATF6T - kdATF6*ATF6T - ktrans*ATF6 - kdeAW*WFS1*ATF6T      (WFS1 promotes ATF6 degradation)
ATF6GB:  + ktrans*ATF6 - kdATF6GB*ATF6GB - kcleave*ATF6GB
ATF6p50: + kcleave*ATF6GB - kdATF6p50*ATF6p50
mWFS1:   + trcWFS*ATF6p50/(krcWFS+ATF6p50) - kdmWFS*mWFS1 ;  WFS1: + ktrWFS*mWFS1 - kdWFS*WFS1
mXbp1u:  + trcXU*(basalXBP+kmAtfsXBP*ATF6p50)/(krcXU+basalXBP+kmAtfsXBP*ATF6p50) - kdmXU*mXbp1u - spliceRate
mXbp1s:  + spliceRate - kdmXS*mXbp1s ;  Xbp1s: + ktrXS*mXbp1s - kdXS*Xbp1s
mBiPT:   + trcBiP*(basalBiP+kmXbp*Xbp1s+kmAtfsBiP*ATF6p50)/(krcBiP+basalBiP+kmXbp*Xbp1s+kmAtfsBiP*ATF6p50) - kdmBiP*mBiPT
BiPT:    + ktrBiP*mBiPT - kdBiP*BiPT
ATF4:    + ktrATF4*mATF4/(1+(eIF2a/kATF4)^nh) - kdATF4*ATF4               (translated when free eIF2a is LOW)
mCHOP:   + trcCHOP*(kmAtff*ATF4+kmAtfs*ATF6p50)/(krcCHOP+kmAtff*ATF4+kmAtfs*ATF6p50) - kdmCHOP*mCHOP
CHOP:    + ktrCHOP*mCHOP - kdCHOP*CHOP
mGADD34: + trcGADD34*kmChop*CHOP/(krcGADD34+kmChop*CHOP) - kdmGADD34*mGADD34 ; GADD34: + ktrGADD34*mGADD34 - kdGADD34*GADD34
BCL2T:   + kfbc/(1+kmbc*CHOP) - kdbc*BCL2T                                 (CHOP represses BCL2)
BH3T:    + ks3 + ks3p*kstr*CHOP - kd3*BH3T                                 (CHOP induces BH3-only)
BAXmT:   + (kfx + kfxp*BH3)*(BAXT - BAXmT) - kbx*BAXmT                     (file writes this as 5 separate terms)
BAXmBCL2:+ kasx*BAXm*BCL2 - (kdsx+kbx)*BAXmBCL2
BH3BCL2: + kas3*BH3*BCL2 - (kds3+kd3)*BH3BCL2
```
Parameter values (all `[SOURCED-FILE]`, arbitrary units):
`tmr=10, IRE1T=PERKT=eIF2aT=1, CReP=0.1, kf=10, kr=1, n=4, nh=2, extATT=0, extPERK=0, switch=0, basalXBP=basalBiP=1, krcXU=krcBiP=5, krcWFS=krcCHOP=krcGADD34=1, kmXbp=10, kmAtfsXBP=10, kmAtfsBiP=1, kmAtff=0.05, kmChop=0.05, kmAtfs=0.1, ksplice=10, krcSplice=1, trc*=1 (XU,BiP,WFS,CHOP,GADD34), ktr*=1 (UFP,XS,BiP,ATF6,WFS,ATF4,CHOP,GADD34), kdm*=1 (XU,XS,BiP,WFS,CHOP,GADD34), kdUFP=0.1, kdXS=0.1, kdBiP=0.01, kdATF6=kdATF6GB=kdATF6p50=0.1, kdWFS=kdATF4=kdCHOP=kdGADD34=0.1, mATF6T=5, mATF4=1, ktrans=1, kcleave=10, kphos=5, kdephos=0.5, kdeAW=1, kbu=0, kATF4=0.1, J=K=0.001, kfbc=10, kdbc=0.1, kmbc=0.03, kstr=0.2, BAXT=100, kfx=1, kfxp=3, kbx=2, kasx=90, kdsx=0.05, ks3=0.1, ks3p=0.6, kd3=0.01, kas3=10, kds3=0.01, kff=10`. All species start at 0 in the file.

Design-relevant features: (i) BiP protein is 10x more stable than everything else (kdBiP=0.01 vs 0.1) = adaptation memory; (ii) GADD34 negative feedback on eIF2a-P gives the oscillatory/intermediate regime; (iii) WFS1 is an explicit node (ATF6 -> WFS1 -| ATF6); (iv) the death read-out is membrane BAX (BAXm) through a CHOP-controlled BCL2/BH3 rheostat. Paper-level interpretation "low / intermediate (oscillating, adaptation) / high (apoptosis) activity states" `[RECALLED from abstract; title SOURCED]`.

### 2.2 Diedrichs, Gomez, Huang, Rutkowski, Curtu 2018 (Mol Biol Cell 29:1502) — FULL MODEL `[SOURCED-FILE: BIOMD0000000703]`
Data-entrained on mouse embryonic fibroblasts (validated on genetically modified MEFs) `[SOURCED-SNIPPET: PubMed 29668363]`. All species NORMALISED to unstressed steady state = 1 ("*_star = 1"). SBML time unit = 60 s, so rate constants are per MINUTE `[SOURCED-FILE]`. This is the best source of real UPR time constants.

Variables: U unfolded protein; Btot total BiP protein, b BiP mRNA; A6 cleaved ATF6; A4 ATF4; c/C Chop mRNA/protein; g/G Gadd34 mRNA/protein; Ep eIF2a-P; x spliced Xbp1.
```
B (free BiP) = Btot / (1 + U/KBU)
Pp (active PERK) = KOperk*(1/f) * U / (KUP + (KUP/KBP)*B + U),   KUP = (1/f - 1) * U*/(1 + (Btot*/KBP)/(1 + U*/KBU))
Ip (active IRE1) = KOire1*(1/fi)* U / (KUI + (KUI/KBI)*B + U),   KUI = (1/fi - 1)* U*/(1 + (Btot*/KBI)/(1 + U*/KBU))
dU/dt   = (ksU/(1 + KUI_loc*(Ip-Ip*)) + Stress) / (1 + Ep/KE + (U/KUU)^n)  -  delta*U*B/(1 + KII*(Ip-Ip*))
dEp/dt  = kph*(Etot-Ep)*Pp/(Kph + Etot - Ep)  -  (kdeph1 + kdeph2*(G-G*))*Ep/(Kdeph+Ep)
dA4/dt  = kdA4*A4* + gamma*(U-U*)*Ep - kdA4*A4
dA6/dt  = kdA6*A6* + kcl*(U-U*)*(A6tot-A6)/(1 + B/KBA6) - kdA6*A6
dx/dt   = ksp*Ip*(xtot-x)/(Kx + xtot - x) - kdx*x
rho     = (1 + alphaI*(Ip-Ip*))/(1 + betaI*(Ip-Ip*))            (IRE1-dependent modulation of BiP mRNA turnover)
db/dt   = kdb*rho*b* + alphaA6*(1+Kb6*A4)*(A6-A6*)^nA6/((A6-A6*)^nA6 + KA6^nA6*(1+Kth6*A4^nA))
                     + alphaA4*(1+Kb4*A6)*(A4-A4*)^nA4/((A4-A4*)^nA4 + KA4^nA4*(1+Kth4*A6)^nA4)
                     + alphaX*(x-x*)/((x-x*)+KX)  - kdb*rho*b
dBtot/dt= (kdB*Btot*/b*)*b - kdB*Btot
dc/dt   = kdc*c* + muA4*(1+Kc4*A6)*(A4-A4*)^n/((A4-A4*)^n + KA4c^n*(1+Kth4c*A6)^n) - kdc*c
dC/dt   = (kdC*C*/c* + ktC*(Ep-Ep*))*c - kdC*C
dg/dt   = kdg*g* + etaC*[(A4-A4*) + KA4g*(A4-A4*)*(C-C*)]/[(A4-A4*) + Kth4g*(A4-A4*)*(C-C*) + KC] - kdg*g
dG/dt   = (kdG*G*/g* + ktG*(Ep-Ep*))*g - kdG*G
```
Parameters `[SOURCED-FILE]` (per min where a rate):
| Group | Values |
|---|---|
| Binding / sensors | KBU=0.8, KBP=0.01, KBI=0.01, KBA6=1.6e-5, f=0.02 (basal active PERK fraction), fi=0.01, KOperk=KOire1=1 (set 0 for knockouts) |
| Totals (normalised) | A6tot=15, Etot=20, xtot=16 |
| U | ksU=0.89, Stress=2.0 (input), KE=3, KUU=6, n=4, KUI_loc=0.01, delta=1.5, KII=0.01 |
| eIF2a | kph=0.00651, Kph=14, kdeph1=0.03, kdeph2=0.08, Kdeph=7 |
| ATF4 / ATF6 / XBP1s | gamma=0.001, kdA4=0.00384 ; kcl=4.0, kdA6=0.00384 ; ksp=0.00785, Kx=3, kdx=0.006546 |
| BiP mRNA | kdb=0.001284, alphaA6=0.012, alphaA4=0.007, alphaX=0.002, KA6=3, KA4=3, KX=8, Kb6=0.56, Kb4=0.5, Kth6=1e-5, Kth4=0.167, nA=7, nA6=2, nA4=2, alphaI=0.2, betaI=0.1 |
| BiP protein | kdB=0.0002514 |
| Chop | kdc=0.00393, muA4=0.1, KA4c=2, Kc4=0.56, Kth4c=0.25, n=2 ; kdC=0.005478, ktC=0.0001 |
| Gadd34 | kdg=0.003468, etaC=0.012, KA4g=0.75, Kth4g=0.1, KC=5 ; kdG=0.003852, ktG=0.0015 |

Half-lives implied `[DERIVED: ln2/k]`: BiP protein 46 h; BiP mRNA 9.0 h; CHOP protein 2.1 h; Chop mRNA 2.9 h; GADD34 protein 3.0 h; ATF4, ATF6(N) 3.0 h; Xbp1s 1.8 h. This is the quantitative basis of the "adaptive vs terminal" asymmetry: the pro-survival chaperone is long-lived and integrates past stress, the pro-death arm is short-lived and tracks current stress `[RECALLED interpretation: Rutkowski et al. 2006 PLoS Biol]`. The paper reports "a previously unreported differential role for GADD34 in exacerbating severe stress" `[SOURCED-SNIPPET: PubMed 29668363]`.

### 2.3 Trusina, Papa, Tang 2008 PNAS 105:20280 and Trusina & Tang 2010 — NOT opened
- What was confirmed: the 2008 model compares a UPR with and without translation attenuation (TA), monitoring "the maximal increase in ER unfolded proteins and the accumulation of chaperones between pulses"; U equations differ between variants while Hac1/Xbp1 (H) and chaperone (C) equations are the same; Hac1 splicing + translation are lumped into one ODE; PERK phosphorylates eIF2a `[SOURCED-SNIPPET: PMC2603256 figure caption/text]`. The 2010 follow-up concludes "TA is more desirable in dealing with the translation stress, for example, prolonged stimulation of proinsulin biosynthesis, than the chemical stress" `[SOURCED-SNIPPET: abstract]` — directly relevant to beta cells.
- Minimal 3-variable form consistent with that description `[RECALLED structure, ASSUMED functional forms — do NOT cite as Trusina's equations]`:
```
dU/dt = S(t) * a(U_free) - k_f * [U:C]          a = 1 (no TA)  or  1/(1 + (U_free/K_P)^h) (with TA)
dH/dt = beta_H * U_free^m/(K_I^m + U_free^m) - H/tau_H
dC/dt = beta_C * H/(K_H + H) + C_basal/tau_C - C/tau_C         (tau_C >> tau_H: chaperone is the slow memory)
U_free from fast binding equilibrium U + C <-> U:C with Kd
```
- Take-home `[RECALLED]`: TA cuts the peak of unfolded protein and avoids overproduction of long-lived chaperone during pulsatile load — beta cells experience pulsatile (meal-driven) translation stress, which is why PERK loss is beta-cell-lethal.

### 2.4 Other UPR modelling `[RECALLED unless stated]`
- Pincus et al. 2010 PLoS Biol (yeast): BiP binding to Ire1 acts as a buffer/timer, not the primary switch.
- Beta-cell-specific: Jaberi-Douraki, Schnell, Pietropaolo, Khadra, "Unraveling the contribution of pancreatic beta-cell suicide in autoimmune type 1 diabetes", J Theor Biol — multi-state population model combining T-cell killing ("homicide") with ER-stress apoptosis ("suicide"); ER-stress/UPR parameters named {ae, ke, au, ku}; scaled model Eqs (9)-(11); notes that attrition raises ER stress in surviving cells that must make more insulin; concludes UPR may not be a good T1D target `[SOURCED-SNIPPET: PMC4232492]`. Equations not seen.
- A "molecular model" of beta-cell dysfunction under hyperglycaemic stress simulating ER overload -> proinsulin misfolding, delayed packaging, reduced conversion exists (Univ. Kentucky record; Karger Cell Physiol Biochem 23:233) `[SOURCED-SNIPPET, title/abstract only]`.
- MIN6 experiment: beta cells tolerate episodic ER stress, but identity is gradually lost once the number of episodes exceeds a threshold `[SOURCED-SNIPPET: PMC9360004]` — supports a cumulative "damage integrator" for dedifferentiation.

### 2.5 Branch-specific biology to encode
| Mechanism | Statement | Provenance |
|---|---|---|
| RIDD of insulin mRNA | Chronic high glucose or IRE1a overexpression hyperactivates IRE1a and degrades insulin mRNA; dominant-negative IRE1a blocks it; Ire1a+/- islets retain more insulin mRNA after chronic high glucose | `[SOURCED-SNIPPET: Lipson, Ghosh, Urano 2008 PLoS ONE, PMC2241665]` |
| RIDD modulation | Without PDIA6, RIDD activity toward insulin transcripts is enhanced up to 4-fold; at low glucose RIDD is active without XBP1 splicing | `[SOURCED-SNIPPET: FASEB J 2015 study, PMC4714551]` |
| IRE1 output switching | adaptive XBP1 splicing at low activation vs RIDD/apoptosis at hyperactivation | `[RECALLED: Han et al. 2009 Cell 138:562]` |
| TXNIP | Hyperactivated IRE1a lowers miR-17, stabilising TXNIP mRNA; TXNIP activates NLRP3 inflammasome -> caspase-1 -> IL-1b; Txnip deletion reduces ER-stress beta-cell death and suppresses diabetes in the Akita mouse | `[SOURCED-SNIPPET: Lerner et al. 2012 Cell Metab]` |
| TXNIP (2) | TXNIP induced by ER stress via PERK and IRE1; induces IL-1b transcription; mediates ER-stress beta-cell death | `[SOURCED-SNIPPET: Oslowski et al. 2012 Cell Metab, PubMed 22883234]` |
| TXNIP (3) | Glucose induces TXNIP via ChREBP/MondoA; TXNIP inhibits thioredoxin (links glucose flux to redox and ASK1) | `[RECALLED: Minn 2005; Chen 2008; Cha-Molstad 2009]` |
| PERK axis | PERK-/- mice and EIF2AK3 (Wolcott-Rallison) lose beta cells; eIF2a-S51A; CHOP deletion protects Akita and db/db | `[RECALLED: Harding 2001; Delepine 2000; Scheuner 2001/2005; Oyadomari 2002; Song 2008]` |
| CHOP -> ERO1a -> IP3R | CHOP induces ERO1a, which hyperoxidises ER and activates IP3R1 Ca release -> CaMKII -> death | `[RECALLED: Li, Tabas et al. 2009 J Cell Biol]` |

Slow-layer mapping `[ASSUMED]`: implement a reduced Diedrichs-type module (U, Btot, Ep, A4, A6, x, C, G; mRNAs at QSS) with real minutes, feed `Stress` from section 1 (`J_syn * misfold fraction / phi`), and add three beta-cell outputs: RIDD (`k_deg_mRNA_ins = k0 + k_RIDD*Ip^h/(K^h+Ip^h)`), TXNIP (`dTXNIP/dt = a_G*ChREBP(G) + a_UPR*(Ip + Pp) - k_d*TXNIP`), and CHOP -> BH3/BCL2 as in Erguler.

---

## 3. ER Ca2+ <-> misfolding coupling, SOCE

Evidence:
- ER stress, oxidative stress, palmitate and chronic high glucose all lower ER Ca2+ and SERCA2b, leading to beta-cell death with calpain-2 hyperactivation; SERCA2b overexpression, pioglitazone or rapamycin prevent ER Ca efflux and reduce death `[SOURCED-SNIPPET: "Calcium efflux from the endoplasmic reticulum leads to beta-cell death" (JCI-indexed; `[RECALLED attribution: Hara et al. 2014 Endocrinology]`)]`.
- Beta-cell SERCA2 knockout (betaS2KO): reduced ER Ca2+, age-dependent glucose intolerance, increased plasma/pancreatic proinsulin; proposed that chronic ER Ca depletion impairs prohormone trafficking/processing/maturation `[SOURCED-SNIPPET: Diabetologia 2023, doi 10.1007/s00125-023-05979-4]`.
- WFS1 loss -> ER Ca depletion, raised cytosolic Ca, CHOP, death; WFS1-KO cells have decreased IP3R-dependent ER Ca release; WFS1 promotes insulin biosynthesis and negatively regulates ER stress `[SOURCED-SNIPPET: PMC reviews/studies returned by search]`. In Erguler's model WFS1 destabilises ATF6 `[SOURCED-FILE]`.
- RyR2 leak (CPVT mutations; oxidised/nitrosylated RyR2 under ER stress) -> ER Ca depletion, mitochondrial dysfunction, impaired GSIS `[RECALLED: Santulli et al. 2015 JCI; Yamamoto et al. 2019 JBC]`.
- SOCE: STIM1/Orai1(/TRPC1) refills ER; STIM1 reduced in T1D/T2D islets; SOCE loss worsens ER stress `[RECALLED: Kono et al. 2018 Diabetes; Sabourin 2015]`. Beta-cell CRAC/SOC electrophysiology models exist in BioModels: "Bertram1995_PancreaticBetaCell_CRAC" (BIOMD0000000374), "Mears1997_CRAC_PancreaticBetaCells" (375) `[SOURCED-FILE: mirror index names only; equations not dumped — belongs to fast-layer sweep]`.
- Numbers `[RECALLED]`: free ER Ca ~200-500 uM, cytosol ~0.1 uM; SERCA2b K0.5 ~0.2-0.4 uM; Bertram & Sherman 2004 ER compartment: `dCa_er/dt = f_er*(Vc/Ver)*(J_serca - J_leak)`, `J_serca = k_serca*Ca_c`, `J_leak = p_leak*(Ca_er - Ca_c)`, k_serca=0.4 /ms, p_leak=2e-4 /ms, f_er=0.01, Vc/Ver=31 (ER equilibration ~ minutes).

Proposed coupling `[ASSUMED]`:
```
phi_Ca(Ca_er) = Ca_er^h / (K_fold^h + Ca_er^h)            K_fold ~ 150 uM, h ~ 2-3    (Ca-dependent chaperones: BiP, calnexin/calreticulin, PDI)
V_serca_eff   = V_serca * s_SERCA,   ds_SERCA/dt = (s_inf(CHOP, ROS, NO, FFA) - s_SERCA)/tau_s   (tau_s ~ 12-24 h)
p_leak_eff    = p_leak * (1 + l_RyR*ox(ROS) + l_IP3R*ERO1(CHOP) + l_WFS1*(1 - WFS1_dosage))
J_soc         = g_soc * STIM1_dosage * K_s^m/(K_s^m + Ca_er^m) * (V - V_Ca)
```
This closes a positive loop: misfolding -> UPR/CHOP -> SERCA down + leak up -> Ca_er down -> phi down -> more misfolding. The slow layer only needs time-averaged Ca_er from the fast layer (section 10). Cytosolic Ca overload links to calpain and mitochondrial Ca (permeability transition) `[RECALLED]`.

Gene hooks: ATP2A2 (SERCA2b), WFS1, CISD2, RYR2, ITPR1-3, STIM1, ORAI1, TMEM33?, SLC30A8 (indirect) — magnitudes `[ASSUMED]`.

---

## 4. Oxidative stress, glucotoxicity, lipotoxicity, IAPP

### 4.1 Antioxidant capacity (the reason beta cells are fragile)
| Fact | Provenance |
|---|---|
| Mouse islets vs liver (Northern blot): Cu/Zn-SOD and Mn-SOD mRNA 30-40% of liver; glutathione peroxidase 15%; catalase not detectable. Other tissues were within +/-50% of liver. | `[SOURCED-SNIPPET: Lenzen, Drinkgern, Tiedge 1996 Free Radic Biol Med 20:463]` |
| Rat islets: SOD ~30% of liver; catalase and GPx ~5% of liver. | `[SOURCED-SNIPPET: Tiedge, Lortz, Drinkgern, Lenzen 1997 Diabetes 46:1733]` |
| H2O2 is also a GSIS coupling signal; NRF2 activation blunts both ROS and GSIS | `[RECALLED: Pi et al. 2007 Diabetes]` |

### 4.2 Published ROS models `[RECALLED, not opened]`
- Fridlyand & Philipson 2004 Diabetes 53:1942, "Does the glucose-dependent insulin secretion mechanism itself cause oxidative stress in pancreatic beta-cells?": ROS production rises steeply (near-exponentially) with mitochondrial membrane potential and NADH reduction; uncoupling (UCP2) lowers ROS at the cost of ATP.
- Heuett & Periwal 2010 Biophys J, autoregulation of free radicals via UCP control in beta-cell mitochondria.
- In the BioModels mirror (names only, `[SOURCED-FILE index]`): Kowald2006_SOD (108), Reed2008_Glutathione_Metabolism (268), Smith2013 "Regulation of Insulin Signalling by Oxidative Stress" (474), DallePezze2014 "Cellular senescence-induced mitochondrial dysfunction" (582), Smith2010 FOXO post-translational regulation (705/706).

### 4.3 Proposed ROS/antioxidant module `[ASSUMED]`
```
J_ROS   = k_leak * J_ox(G, FFA) * exp((Psi_m - Psi_0)/s_Psi) * (1 + d_mito*D)  +  J_NOX(G, cytokines)  +  J_ERO1(folding flux)
dROS/dt = J_ROS - (k_SOD_GPx_CAT * AOX + k_ns) * ROS         # fast (seconds-minutes): use QSS  ROS* = J_ROS/(k*AOX + k_ns)
dAOX/dt = (AOX_0 * (1 + n_max * NRF2act(ROS)) - AOX)/tau_AOX  # tau_AOX ~ 6-24 h ; AOX_0 is LOW in beta cells (0.05-0.3 of liver, section 4.1)
NRF2act = ROS^p/(K_N^p + ROS^p) * NFE2L2_dosage / KEAP1_dosage
dOxDamage/dt = k_ox * ROS* - k_rep * OxDamage                 # slow integrator feeding identity loss, mtDNA damage, apoptosis
```
Note the ER oxidative-folding source: each disulfide formed by ERO1/PDI yields one H2O2 `[RECALLED: Tu & Weissman 2004]`; proinsulin has 3 disulfides, so at 6,000 molecules/s the ER makes ~1.8e4 H2O2/s per cell `[DERIVED from SOURCED-SNIPPET rate + RECALLED stoichiometry]`.

### 4.4 Glucotoxicity / lipotoxicity / IAPP
- Glucotoxicity: chronic hyperglycaemia -> oxidative stress -> loss of PDX1/MAFA DNA binding and insulin gene expression (partly reversible early) `[RECALLED: Robertson, Harmon et al.]`; TXNIP (section 2.5); RIDD of insulin mRNA `[SOURCED-SNIPPET above]`. In Topp/Ha this is the glucose-dependent death term `[SOURCED-FILE]`.
- Lipotoxicity (palmitate): lowers ER Ca/SERCA2b `[SOURCED-SNIPPET, section 3]`; PERK-dependent ER stress, DP5 and PUMA induction via PERK-ATF3/JNK, ceramide, CPE degradation `[RECALLED: Cunha 2008, 2012; Jeffrey 2008]`; Bcl-2 family controls lipotoxic apoptosis `[SOURCED-SNIPPET: Gurzov & Eizirik 2011 Trends Cell Biol]`. Toxicity is glucose-permissive ("glucolipotoxicity") `[RECALLED: Prentki; Poitout & Robertson]`. Model as environmental knob `FFA` multiplying misfold rate, SERCA inhibition and BH3 induction `[ASSUMED]`.
- IAPP (human only; rodent IAPP is non-amyloidogenic): co-packaged and co-secreted with insulin at ~1-2 mol%; oligomers are membrane-toxic, induce ER stress, impair autophagy; S20G variant is more amyloidogenic `[RECALLED: Westermark; Huang 2007; Rivera 2014]`. Model `[ASSUMED]`: `dOlig/dt = k_nuc*(r_IAPP*J_syn)^nu - (k_auto*Autophagy + k_d)*Olig`, nu ~ 2-3 (nucleation-dependent). Aggregation-kinetics templates in the mirror (names only): Morris2008 Finke-Watzky 2-step (566), Auer2010 (555), Proctor2010 aggregation (293) `[SOURCED-FILE index]`.

---

## 5. Mitochondrial dysfunction and mitophagy

- CLEC16A: membrane-associated endosomal protein that binds the E3 ligase Nrdp1 (RNF41); loss of Clec16a raises Parkin and disrupts mitophagy; pancreas-specific Clec16a loss gives abnormal mitochondria, reduced ATP and impaired GSIS; carriers of the diabetogenic CLEC16A SNP have reduced islet CLEC16A expression and reduced insulin secretion `[SOURCED-SNIPPET: Soleimanpour et al. 2014 Cell, PMC4184276]`. CLEC16A-RNF41-USP8 complex needed for maximal respiration and insulin secretion `[SOURCED-SNIPPET: Pearson, Soleimanpour 2018]`.
- PINK1 accumulates on damaged mitochondria and recruits/phosphorylates Parkin `[SOURCED-SNIPPET: review from same group]`.
- TFB1M: T2D risk variant lowers TFB1M expression, impairs mitochondrial translation/OXPHOS, ATP production and insulin secretion; beta-Tfb1m KO -> mitochondrial dysfunction, diabetes `[RECALLED: Koeck et al. 2011 Cell Metab; Sharoyko et al. 2014 Hum Mol Genet]` (search returned nothing on this).
- mtDNA: m.3243A>G (MIDD) heteroplasmy; beta-cell Tfam KO -> mtDNA depletion, diabetes from ~5 weeks, later mass loss `[RECALLED: Silva et al. 2000 Nat Genet; Maassen 2004]`.

Proposed module `[ASSUMED]` (two-pool quality control):
```
dMh/dt = k_bio(PGC1a, demand)*(1 - (Mh+Md)/Mmax) - k_dam*(ROS + c_Ca*Ca_m_overload)*Mh + k_fuse_rescue*Md
dMd/dt = k_dam*(...)*Mh - k_mitophagy*Md - k_fuse_rescue*Md
k_mitophagy = k_mph0 * CLEC16A_dosage * PINK1_dosage * PRKN_dosage * Autophagy_capacity
OXPHOS capacity passed to the fast layer = (Mh + e_d*Md)/M0 * TFB1M_factor * (1 - heteroplasmy_penalty)     # scales max ATP production
ROS leak multiplier = 1 + d_mito * Md/(Mh+Md)                                                                  # damaged mitochondria leak more
```
Time constants: mitochondrial protein turnover half-life days; mitophagy flux hours-days `[RECALLED, loose]`. Vicious cycle: ROS -> damage -> more ROS, less ATP -> less secretion per cell -> higher glucose -> more flux.

---

## 6. Autophagy / proteostasis and identity loss (dedifferentiation)

### 6.1 Autophagy `[RECALLED]`
beta-Atg7 KO: reduced mass, impaired GSIS, ubiquitinated aggregates, deformed mitochondria (Ebato 2008; Jung 2008 Cell Metab); crossed to ob/ob -> overt diabetes (Quan 2012). Autophagy also clears IAPP oligomers and damaged mitochondria, and degrades granules (crinophagy/SINGD). Proteostasis-collapse templates in the mirror (names only): Proctor2005 chaperones in ageing (91), Proctor2007 ubiquitin-proteasome decline (105), Proctor2011 ProteinHomeostasis (344), Sneppen2009 proteasome (548) `[SOURCED-FILE index]`. Model `[ASSUMED]`: a single capacity `Aut` in [0,1.5] induced by AMPK/low mTORC1/ATF4, saturable (`flux = Aut*Vmax*S/(K+S)`), impaired by lysosomal overload.

### 6.2 Dedifferentiation as an alternative to death
| Fact | Provenance |
|---|---|
| FoxO1 beta-cell KO mice under metabolic stress (multiparity, ageing) lose beta-cell mass by dedifferentiation to Ngn3+/Oct4+/Nanog+/L-Myc+ progenitor-like cells, some converting to alpha-like cells, rather than by death | `[RECALLED: Talchai, Xuan, Lin, Sussel, Accili 2012 Cell 150:1223]` |
| Human T2D: dedifferentiated (synaptophysin+, hormone-negative) cells = 31.9% of beta cells in T2D vs 8.7% in controls; 16.8% vs 6.5% of all endocrine cells (P<.001); conversion to alpha- and delta-"like" cells | `[SOURCED-SNIPPET: Cinti et al. 2016 JCEM, PubMed 26713822]` (group sizes inconsistent between abstract and full text per the search summary) |
| Counter-view: only a slight increase in hormone-negative endocrine cells in T2D; impact on the beta-cell deficit "minimal"; may be newly forming cells | `[SOURCED-SNIPPET: Butler et al. 2016 JCEM, "beta-cell deficit in obese T2D, a minor role of dedifferentiation and degranulation"]` |
| Reversibility: dedifferentiation reverses with normalisation of glycaemia (insulin therapy; KATP-GOF mice) | `[RECALLED: Wang et al. 2014 Cell Metab; Brereton et al. 2014 Nat Commun]` |
| Identity TFs: PDX1, MAFA, NKX6-1, NEUROD1, FOXO1 nuclear translocation is an early protective response then lost; disallowed genes (LDHA, HK1) derepressed | `[RECALLED]` |

Proposed identity variable `[ASSUMED]`:
```
dId/dt = k_re*(1 - Id)*H(G_avg < G_ok)*FOXO1act - k_de*Id * S_id^q/(K_id^q + S_id^q)
S_id   = w1*OxDamage + w2*UPR_chronic(CHOP or Ep integrated) + w3*hyperglycaemia_duration + w4*cytokines
```
`Id` in [0,1] multiplies insulin gene transcription, GK/GLUT expression and granule machinery handed to the fast layer; at population level use three pools (functional F, dedifferentiated D, dead) with F<->D reversible and both dying. Calibrate `k_de` so that D/(F+D) ~ 0.1 healthy and ~0.3 in established T2D `[SOURCED-SNIPPET Cinti numbers]`; treat the Butler counter-estimate as the lower-bound scenario. Episodic-stress threshold behaviour `[SOURCED-SNIPPET PMC9360004]` argues for q >= 2.

---

## 7. Apoptosis commitment

### 7.1 Legewie, Bluthgen, Herzel 2006 (PLoS Comput Biol) — intrinsic pathway `[SOURCED-FILE: BIOMD0000000102]`
Units nM and seconds. Positive feedback is implicit: C3* sequesters XIAP away from caspase-9 -> bistable and irreversible C3 activation as a function of Apaf-1 (apoptosome) input.
Species (initial nM): A (Apaf-1) 20, C9 20, X (XIAP) 40, C3 200, all others 0.
```
v1  A + C9 <-> AC9                 k1=2e-3 /nM/s, kb1=0.1 /s
v2  C3 --C9--> C3*                 k2=5e-6
v3  C3 --AC9--> C3*                k3=3.5e-4
v4  C9 --C3*--> C9*                k4=2e-4
v5  AC9 --C3*--> AC9*              k5=2e-4
v6  C3 --C9*--> C3*                k6=5e-5
v7  C3 --AC9*--> C3*               k7=3.5e-3
v8  C9* + A <-> AC9*               k8=2e-3, k8b=0.1
v9..v12  XIAP binding to C9, AC9, C9*, AC9*   k=1e-3 /nM/s, kb=1e-3 /s (each)
v13,v14  C9X + A <-> AC9X ; C9*X + A <-> AC9*X  k=2e-3, kb=0.1
v15 C3* + X <-> C3*X               k15=3e-3, k15b=1e-3
turnover: A: 0.02 nM/s - 1e-3*A ; C9: 0.02 - 1e-3*C9 ; X: 0.04 - 1e-3*X ; C3: 0.2 - 1e-3*C3 ; all complexes and active forms degrade at 1e-3 /s
```
(all second-order in /nM/s, first-order in /s.) Half-life of every species = 11.6 min `[DERIVED]`.

### 7.2 Albeck, Burke, Spencer, Lauffenburger, Sorger 2008 (PLoS Biol 6:e299) EARM 1.0 `[SOURCED-FILE: pysb/examples/earm_1_0.py]`
Mass-action, molecules per cell `[SOURCED-FILE comment]`; time in seconds, second-order constants in /(molecule*s) `[RECALLED units]`. Compartment factor v=0.07 (mito volume / cell volume), translocation rate 0.01.
Initial copies/cell: L 3000, pR 200, flip 100, pC8 2e4, BAR 1e3, pC3 1e4, pC6 1e4, XIAP 1e5, PARP 1e6, Bid 4e4, Bcl2c 2e4, Bax 1e5, Bcl2(mito) 2e4, Mito sites 5e5, mCytoC 5e5, mSmac 1e5, pC9 1e5, Apaf 1e5.
Reactions (kf, kr, kc): L+pR<->L:pR->DISC (4e-7,1e-3,1e-5); flip+DISC (1e-6,1e-3); DISC+pC8->C8 (1e-6,1e-3,1); C8+BAR (1e-6,1e-3); C8+pC3->C3 (1e-7,1e-3,1); C3+pC6->C6 (1e-6,1e-3,1); C6+pC8->C8 (3e-8,1e-3,1); XIAP+C3->C3_ub (2e-6,1e-3,0.1); C3+PARP->cPARP (1e-6,1e-2,1); C8+Bid->tBid (1e-7,1e-3,1); tBid+Bcl2c (1e-6,1e-3); tBid+Bax->aBax (1e-7,1e-3,1); aBax<->MBax (0.01,0.01); MBax+Bcl2 (1e-6/v,1e-3); 2MBax<->Bax2 (2e-6/v,1e-3); Bax2+Bcl2 (1e-6/v,1e-3); 2Bax2<->Bax4 (2e-6/v,1e-3); Bax4+Bcl2 (1e-6/v,1e-3); Bax4+Mito->AMito (1e-6/v,1e-3,1); AMito+mCytoC->ACytoC (2e-6/v,1e-3,10); AMito+mSmac->ASmac (2e-6/v,1e-3,10); ACytoC<->cCytoC (0.01,0.01); cCytoC+Apaf->aApaf (5e-7,1e-3,1); aApaf+pC9<->Apop (5e-8,1e-3); Apop+pC3->C3 (5e-9,1e-3,1); ASmac<->cSmac (0.01,0.01); Apop+XIAP (2e-6,1e-3); cSmac+XIAP (7e-6,1e-3).
Behaviour `[RECALLED]`: "snap-action, variable-delay": long, dose-dependent delay (hours) then all-or-none MOMP and effector caspase activation within minutes; cell-to-cell variability in protein levels (CV ~0.2-0.3) explains fractional killing (Spencer et al. 2009 Nature).

### 7.3 Eissing et al. 2004 (J Biol Chem 279:36892) — NOT opened; values from memory
`[RECALLED; internally consistent: each k_-/k equals the stated initial concentration]`. 8 ODEs, units molecules/cell and minutes:
```
v1 = k1*C8a*C3            k1  = 5.8e-5        v2 = k2*C3a*C8          k2 = 1e-5
v3 = k3*C3a*IAP - k-3*C3a~IAP   k3 = 5e-4, k-3 = 0.21
v4 = k4*C3a*IAP (IAP cleavage)  k4 = 3e-4
v5 = k5*C8a  5.8e-3 ;  v6 = k6*C3a  5.8e-4 ;  v7 = k7*C3a~IAP  1.73e-2
v8 = k8*IAP - k-8     1.16e-2, 464        v9 = k9*C8 - k-9    3.9e-3, 507       v10 = k10*C3 - k-10   3.9e-3, 81.9
v11 = k11*C8a*BAR - k-11*C8a~BAR  5e-4, 0.21 ;  v12 = k12*BAR - k-12  1e-3, 40 ;  v13 = k13*C8a~BAR  1.16e-2
initial: C8 = 130,000 ; C3 = 21,000 ; IAP = 40,000 ; BAR = 40,000 ; active forms 0
```
Result `[SOURCED-SNIPPET for model scope: mutual C8/C3 activation as positive feedback, C3* inhibited by IAP; RECALLED for the conclusion]`: the basic loop is bistable only for unrealistic parameters; adding the C8* inhibitor BAR (CARP) gives a robust bistable switch with a threshold of a few hundred to a few thousand active C8 molecules.

### 7.4 Others `[RECALLED, not opened]`
Fussenegger, Bailey, Varner 2000 Nat Biotechnol 18:768 (first mechanistic receptor- and stress-induced caspase model, Bcl-2/Bcl-xL and p53 inputs); Bagci et al. 2006 Biophys J (bistability from cooperative apoptosome formation; Bax degradation/synthesis ratio sets mono- vs bistability); Rehm et al. 2006 EMBO J (in mirror: BIOMD0000000256 `[SOURCED-FILE index]`; XIAP threshold gives all-or-none caspase-3 within ~10 min); Chen, Cui et al. 2007 (Bcl-2 rheostat bistability). Cytokine/death-receptor templates in the mirror (names only `[SOURCED-FILE index]`): Hoffmann2002 IkB-NF-kB (139/140), Yamada2003 JAK-STAT (93/94), Rateitschak2012 IFN-gamma -> STAT1 (585), Schliemann2011 TNF pro/anti-apoptosis (407), Neumann2010 CD95 -> NF-kB/apoptosis (243), Kallenberger2014 CD95/caspase-8 (523-526).

### 7.5 BCL-2 family rheostat in beta cells
| Statement | Provenance |
|---|---|
| Bcl-2 proteins control the mitochondrial pathway of beta-cell apoptosis induced by cytokines or lipotoxicity | `[SOURCED-SNIPPET: Gurzov & Eizirik 2011 Trends Cell Biol]` |
| BH3-only classes: sensitizers DP5/Hrk, Bik, Bad, Noxa; activators Bid, Bim, PUMA | `[SOURCED-SNIPPET: Gurzov/Eizirik papers]` |
| IL-1b + IFN-g induce PUMA -> Bax translocation -> cytochrome c -> caspase-3; Bcl-XL is inactivated by DP5/Hrk | `[SOURCED-SNIPPET: Gurzov et al. 2010 JBC]` |
| All cytotoxic stresses rapidly and preferentially decrease Mcl-1 protein (vs Bcl-2, Bcl-XL); knockdown of A1 and Mcl-1, but not Bcl-2/Bcl-XL, sensitises to cytokines | `[SOURCED-SNIPPET: Allagnat et al. 2011 / related]` |
| TNF-a + IFN-g kill via STAT1-mediated Bim activation | `[SOURCED-SNIPPET: Barthson et al. 2011/2012 JBC]` |
| Mcl-1 loss is caused by eIF2a-P translational block + JNK-dependent degradation (short half-life ~30-40 min) — a direct UPR -> death link | `[RECALLED: Allagnat et al. 2011 Cell Death Differ]` |
| NF-kB is mostly pro-apoptotic in beta cells (unlike most cell types); iNOS/NO -> SERCA2b down -> ER stress (rodent) | `[RECALLED: Eizirik & Mandrup-Poulsen 2001; Cardozo et al. 2005]` (search returned nothing on NF-kB) |
| T1D candidate genes acting in beta cells via this rheostat: PTPN2 (Bim), GLIS3 (Bim splicing), BACH2, TNFAIP3/A20, TYK2 (IFN-a signalling), CTSH, IFIH1 | `[RECALLED: Eizirik lab reviews]` |

### 7.6 IL-1b dose-response for apoptosis and replication — Palmer et al. 2014 `[SOURCED-FILE: BIOMD0000000620]`
```
IL1R (receptor occupancy) = IL1b / (IL1b + km*(1 + (IL1Ra + Anakinra)/ki)),   km = 8.5, ki = 1.7
apoptosis   = ka*(1 + vha*IL1R^xha/(kmha^xha + IL1R^xha) - vla*IL1R^xla/(kmla^xla + IL1R^xla))
              ka=5.52e-4, vha=4.6, kmha=0.155, xha=0.667, vla=0.65, kmla=1.8e-4, xla=3
replication = kr*((1 - vhr*IL1R^xhr/(kmhr^xhr + IL1R^xhr)) + vlr*IL1R^xlr/(kmlr^xlr + IL1R^xlr))
              kr=3.76e-4, vhr=2.7, kmhr=0.018, xhr=0.5, vlr=1.8, kmlr=1.1e-3, xlr=3
dB/dt = (replication - apoptosis)*B
```
Biphasic: very low occupancy lowers apoptosis (-65%) and raises replication (+180%); high occupancy raises apoptosis (up to +460%) and suppresses replication. At the model's diseased state apoptosis = 7.54e-4 and replication = 5.12e-4 per time unit `[SOURCED-FILE]`; the time unit appears to be days (daily dosing events, 91-unit treatment window) `[inferred from file, not stated]`. Same file gives a 12-compartment RBC/HbA1c glycation chain (Kglucose=2.92e-4, lambda=0.743, Ktr=0.12, Kin=1.05) usable as an HbA1c read-out.

### 7.7 Recommended reduction for the simulator `[ASSUMED]`
Simulating EARM per cell per genotype is too expensive for a combinatorial screen. Use the bistable-switch insight (commitment is all-or-none, fast, irreversible; timing is stochastic) and collapse to a hazard:
```
Prime = (w_BIM*BIM + w_PUMA*PUMA + w_tBID*tBID) / (MCL1 + BCL2 + BCLXL*(1 - s_DP5) + A1)        # activator / free guardian
BIM  <- CHOP, FOXO, STAT1(IFN) ; PUMA <- NF-kB(IL-1b), ATF4/CHOP, p53 ; DP5 <- JNK, STAT1 ; MCL1 <- translation rate (1/(1+eIF2aP)), short half-life
h_apop(t) = h0 + h_max * Prime^n/(K_P^n + Prime^n) + h_extrinsic(immune) + h_necro(ATP collapse, Ca overload)   # per cell per day, n >= 4
P(death in dt) = 1 - exp(-h*dt)   ->   dB/dt contains -h_apop*B
```
Calibrate `h0` to the human baseline 1.3e-4 /day (Ha 2016, section 8.2) and `h0+h_max` to 4.6e-4 /day (Ha maximum) for the "metabolic" branch, with a separate much larger ceiling for immune killing. Constant-hazard ("one-hit") kinetics are standard for degenerative cell loss: Clarke 2000 fits `dN/dt = -mu*N` with mu = 0.278, 0.223 (per time unit, different models) and an exponentially declining risk variant `N = N0*exp((exp(-R*t) - 1)*mu/R)` `[SOURCED-FILE: BIOMD0000000538]`. Optionally validate the hazard reduction once against Legewie/EARM run with lognormal protein variability.

---

## 8. Beta-cell mass and glucose homeostasis models

### 8.1 Topp, Promislow, deVries, Miura, Finegood 2000 (J Theor Biol 206:605) `[SOURCED-FILE: BIOMD0000000341]`
```
dG/dt = R0 - (EG0 + SI*I)*G
dI/dt = beta*sigma*G^2/(alpha + G^2) - k*I
dbeta/dt = (-d0 + r1*G - r2*G^2)*beta
```
| Parameter | Value | Units `[RECALLED from paper; consistent with search summary of arXiv 2405.00323]` |
|---|---|---|
| R0 | 864 | mg/dl/day (net glucose production at zero glucose) |
| EG0 | 1.44 | /day (glucose effectiveness at zero insulin) |
| SI | 0.72 | ml/uU/day (insulin sensitivity) |
| sigma | 43.2 | uU/ml/day per mg beta-cell mass (max secretion) |
| alpha | 20000 | mg^2/dl^2 (half-max at G = 141 mg/dl) |
| k | 432 | /day (insulin clearance; t1/2 = 2.3 min) |
| d0 | 0.06 | /day (death rate at zero glucose) |
| r1 | 0.84e-3 | dl/mg/day |
| r2 | 0.24e-5 | dl^2/mg^2/day |
File initial condition: G=250, I=2.8, B=37 (this is the saddle point).

Fixed points `[DERIVED by script this session]`: physiological G=100 mg/dl, I=10 uU/ml, beta=300 mg (stable); saddle G=250, I=2.8, beta=37; pathological G=R0/EG0=600, beta=0 (stable). Net growth is positive only for 100<G<250, maximal +1.35%/day at G=175; at G=600 net rate = -0.42/day. Glucose and insulin are fast relative to mass; two stable states separated on a slow manifold by a saddle; three routes to hyperglycaemia: regulated (fixed point shifts), bifurcation (physiological + saddle annihilate), dynamical (defects progress faster than mass adapts) `[SOURCED-SNIPPET: abstract]`. Caveats: rodent-calibrated turnover (percent per day; far too fast for adult humans); glucose-only death signal; no secretory-function variable. One repository notes its CellML encoding "does not recreate the published results" `[SOURCED-SNIPPET: biosimulations.org]` — we used the BioModels SBML, whose fixed points check out.

### 8.2 Ha, Satin, Sherman 2016 (Endocrinology 157:624) `[SOURCED-FILE: artielbm.github.io/Models/Pathogenesis/human.ode and ZDF.ode]`
Time in DAYS (file sets aux `thour = t*24`); G mg/dl, I uU/ml; b = beta-cell mass (mg: human IC 1000.4, rat 2.0).
```
G'     = R0 - (Eg0 + Si*I)*G
I'     = b*ISR/BV - k*I
b'     = (P(ISR) - A(M))*b/tau_b
gamma' = (gamma_inf(G) - gamma)/tau_g            # shift of glucose dose-response (K(ATP) density adaptation), ~2 days
sigma' = (sigma_inf(ISR,M) - sigma)/tau_sigma    # maximal secretory capacity ("function"), weeks-months
Si'    = -t_Si*(Si - target_Si)                  # imposed insulin-resistance trajectory (environment knob)

M        = G^kM/(alpha_M^kM + G^kM)                              Mmax=1, alpha_M=150, kM=2
ISR      = sigma*(M+gamma)^kISR/(alpha_ISR^kISR + (M+gamma)^kISR) alpha_ISR=1.2, kISR=2
P(ISR)   = Pmax*ISR^kP/(alpha_P^kP + ISR^kP)                     Pmax=4.55, kP=4, alpha_P=41.77
A(M)     = Amax*M^kA/(alpha_A^kA + M^kA) + A_b                   Amax=3.11, alpha_A=0.44, kA=6, A_b=0.8
gamma_inf= G_bar/(1 + exp(-(G-Gs)/Gn)) - Gshft                   G_bar=0.2, Gs=99.9, Gn=1, Gshft=0.1
M_Gsh    = (G-sigma_Gsh)^kM/(alpha_M^kM + (G-sigma_Gsh)^kM)      sigma_Gsh=75
ISR_Gsh  = sigma*(M_Gsh+gamma)^kISR/(alpha_ISR^kISR + (M_Gsh+gamma)^kISR)
sigma_ISRI = ISRI_bar/(1 + ISRI_k*exp(-(ISR_Gsh-ISRI_s)/ISRI_n)) ISRI_bar=867.6, ISRI_s=0.1, ISRI_n=0.1, ISRI_k=1
sigma_MI   = 1 - MI_bar/(1 + MI_k*exp(-(M_Gsh-MI_s)/MI_n))       MI_bar=1, MI_k=0.2, MI_s=0.2, MI_n=0.02
sigma_inf  = sigma_MI*sigma_ISRI + sigma_b                       sigma_b=3
```
| | Human | ZDF rat |
|---|---|---|
| Eg0, k, R0 | 1.44 /d, 700 /d, 864 mg/dl/d | same |
| BV | 5 | 0.01 |
| tau_b | 8570 d | 42.85 d |
| tau_g | 2.14 d | 2.14 d |
| tau_sigma | 249.9 d | 10.71 d |
| IC: G, I, b, gamma, sigma, Si | 99.77, 9.025, 1000.4, -0.00666, 536.67, 0.8 | 99.77, 9.025, 2.0007, -0.006666, 536.72, 0.8 |
Interventions in file: `Si_tar=0.4`, `R0_tar=864`, `sigma_tar=90` switched on at `tonsi/tonR0/tonsigma` (lifestyle intervention, bariatric surgery).

Checks `[DERIVED by script]`: at the human IC, M=0.3067, ISR=31.58, P=1.1201, A=1.1200 (balanced). Baseline per-capita replication = apoptosis = P/tau_b = 1.31e-4 /day -> mean beta-cell lifetime ~21 years in humans; 2.6e-2 /day in ZDF rats. A(M) rises steeply with glucose: 0.85 (G=80), 1.13 (100), 1.82 (120), 2.92 (150), 3.61 (200), 3.83 (300); maximum per-capita apoptosis in humans = 3.91/8570 = 4.6e-4 /day; maximum replication = 4.55/8570 = 5.3e-4 /day. So in this human model mass can at most fall with a half-life of ~4 years, and function (sigma, gamma) dominates early dynamics. Conceptual claims `[SOURCED-SNIPPET: NIDDK/LBM model page]`: disease onset is a threshold-crossing process, explaining why prevention is easier than cure. Note the sigma equation's negative arm (`sigma_MI`: high metabolic rate M lowers sigma) is the model's stand-in for glucotoxic loss of function/dedifferentiation; our slow cell layer should REPLACE it mechanistically (ER stress, ROS, identity).

### 8.3 Ha & Sherman 2020 (Am J Physiol Endocrinol Metab 319:E410) "Type 2 diabetes: one disease, many pathways" `[SOURCED-FILE: artielbm.github.io/Models/Pathways/pathway_xpp/pathway.ode]`
Time in MINUTES. Same b, gamma, sigma structure (P, A parameters identical to 2016), plus daily meals, OGTT/IVGTT, hepatic glucose production, and an exocytosis pool model. "Parameters are assumed rather than fitted to particular data sets" `[SOURCED-SNIPPET: PMC7473907]`.
```
G' = HGP + OGTT_rate + IVGTT_rate + meal_rate - (Eg0 + unit_con*Si*I)*G     Eg0=0.0118 /min, unit_con=0.0006944 (=1/1440)
I' = b*ISR/BV - k*I                                                        k=0.4861 /min, BV=7200
b' = (P - A)*b/tau_b                                                       tau_b=1.008e7 min (7000 d)
gamma' = (gamma_inf - gamma)/tau_g      tau_g=3081.6 min (2.14 d); G_bar=0.4, Gs=100, Gn=5, Gshft=0.2
sigma' = (sigma_inf - sigma)/tau_sigma  tau_sigma=359856 min (249.9 d); sigma_Gsh=35, ISRI_bar=1.4, sigma_b=0.01752 (sigma now O(1); sigma_ISRI uses ISR itself)
Si' = (tar_Si - Si)/tau_Si ; hepaSi' = (tar_hepaSi - hepaSi)/tau_hepaSi     tau = 360000 min (250 d)
HGP = hepa_max/(alpha_HGP + hepaSi*I) + HGP_b ; hepa_max = 15.443/(0.27+Si) - 3.54277 ; alpha_HGP = 6/(0.4+Si) - 0.5 ; HGP_b = 0.104166
meal_rate = mealbar*(tm^4/(40^4+tm^4))^0.3*exp(-0.015*tm)*envelope, mealbar=11.055, 3 meals at 360-min spacing then 360-min rest (tm = minutes since meal start)
Ca:   ci = 2*(M+gamma)^4/(0.62^4 + (M+gamma)^4) + 0.07 ; Cmd = 150*ci^4/(1 + ci^4) + 0.0635
Amplifying: GF = 4.4567*(G+89)^16/(260^16 + (G+89)^16) + 1.7826
Exocytosis (Chen/Wang/Sherman-type pools; fast pools at QSS, N5 (primed) and N6 (reserve) dynamic):
  r2 = r20*ci/(ci+Kp2) ; r3 = sigma*GF*r30*ci/(ci+Kp2)       r20=0.006, r30=1.205, Kp2=2.3
  N5' = ts*(rm1*CN1*N5 - (r1+rm2)*N5 + r2*N6) ; N6' = ts*(r3 + rm2*N5 - (rm3+r2)*N6)     ts=60, r1=0.6, rm1=1, rm2=0.001, rm3=0.0001
  CN4 = k1*Cmd/(3*km1+u1) ; CN3, CN2, CN1 by the continued-fraction QSS in the file (k1=20, km1=100, u1=2000, u2=3, u3=0.02)
  ISR = ts*9*u3*NR, NR=(u2/u3)*NF, NF=u1*N4/u2
IC: G=78.59, I=5.638, b=1533.9, gamma=-0.0766, sigma=1, Si=0.8, hepaSi=1, N5=60.24, N6=443.4
```
File comment: Si in the code is in units of (1/1440) ml/uU/min; multiply by 6.94 to get the 1e-4 ml/uU/min of the paper's figures. Supplementary .set files cover IGT-first vs IFG-first pathways, KATP gain-of-function (mild/severe), small RRP (vesicle trafficking defect), impaired incretin signalling `[SOURCED-FILE: readme.md]` — i.e. exactly the kind of gene-to-parameter perturbations our gene layer needs, with gamma (KATP), sigma (granule machinery), r-rates (trafficking) as the handles.

### 8.4 De Gaetano et al. 2008 (Am J Physiol Endocrinol Metab 295:E1462) "Mathematical models of diabetes progression" — original NOT opened
Core structure as re-used by Palmer 2014 `[SOURCED-FILE: BIOMD0000000620 — parameter names Kxg, Kxgi, Kxi, Tgl, TigB, Gh, vh are De Gaetano's notation [RECALLED]]`:
```
dG/dt = Tgl - Kxg*G - Kxgi*I*G                         Tgl=0.025405, Kxg=1.6e-5, Kxgi=2.24e-5
dI/dt = TigB * h(G) * B - Kxi*I,  h = (G/Gh)^vh/(1 + (G/Gh)^vh)     Gh=9.0 (mM), vh=4, Kxi=0.05
dB/dt = (replication - apoptosis)*B
dTigB/dt = taus*(ks*(1 - vs*IL1R/(kms+IL1R)) - TigB)   (per-cell secretory capacity, IL-1 suppressible)  taus=0.5, ks=0.291, vs=0.7, kms=0.021
```
(G in mM, I in pM in Palmer's file; initial G=10.8, I=100, B=40.) De Gaetano's own slow equations add a "pancreatic replication reserve" eta that is depleted by hyperglycaemia so compensation eventually fails `[RECALLED, form not reproduced]`.

### 8.5 Karin, Swisa, Glaser, Dor, Alon 2016 (Mol Syst Biol 12:886) dynamical compensation — NOT opened
Concept `[SOURCED-SNIPPET: abstract]`: "dynamical compensation" = the whole output time course y(t) is invariant to a parameter s; achieved by a feedback loop in which the regulated variable controls the functional mass of the controlling tissue. Equations `[RECALLED]`:
```
dG/dt = u0 + u(t) - (C + s*I)*G ;  dI/dt = p*beta*f(G) - gamma*I, f(G)=G^2 ;  dbeta/dt = beta*lambda(G), lambda(G0)=0, G0 = 5 mM
```
Because lambda has a single stable zero at G0, slow mass adaptation exactly compensates changes in s (insulin sensitivity) and p (per-cell secretion) — both steady state and dynamics. Consequence for us: any gene variant that only scales per-cell secretion is silently compensated by mass unless (a) proliferative capacity is limited (adult human: section 8.7), or (b) the variant also changes lambda(G) (death/replication). This is the formal reason the screen must score mass loss and compensation headroom, not only acute secretion.

### 8.6 Ribbing et al. 2010 (J Clin Pharmacol 50:861) — NOT opened
Uses the Topp model to describe fasting glucose, fasting insulin and beta-cell mass over years; states that reduced insulin sensitivity alone does not cause diabetes `[SOURCED-SNIPPET: 2019 review of long-term progression models, PMC6786566]`. Adds an "OFFSET" parameter in the mass-adaptation equation to represent defective adaptation in T2D, fitted to clinical trial data `[RECALLED]`. Other templates in the mirror (names only): DallaMan2007 meal model (379), Sturis1991 (382), Tolic2000 (372), Nyman2011 hierarchical glucose-insulin (356) `[SOURCED-FILE index]`.

### 8.7 Human beta-cell turnover and mass thresholds
| Fact | Provenance |
|---|---|
| Human beta-cell turnover is restricted to the first ~3 decades; 1-2% of beta-cell nuclei labelled (BrdU/IdU) in two subjects <20 y, none in eight subjects >30 y; 14C dating puts beta-cell birth within first 30 years | `[SOURCED-SNIPPET: Perl et al. 2010 JCEM]` |
| Lipofuscin studies: human beta cells live many years with very little adult replication | `[SOURCED-SNIPPET, indirect]`; `[RECALLED: Cnop et al. 2010 Diabetologia]` |
| Ki67+ beta cells 0.13-0.22% in adult human islets transplanted to mice; 0.2-0.7% reported elsewhere; autopsy underestimates Ki67 | `[SOURCED-SNIPPET: Sullivan et al. 2014/2015 Diabetes; 2013 transplant study]` |
| Lean humans show minimal replication or apoptosis throughout adult life (167 autopsies, ages 20-102) | `[SOURCED-SNIPPET]`; `[RECALLED: Saisho et al. 2013 Diabetes Care]` |
| Implied adult human per-capita turnover ~1e-4 /day (Ha 2016: 1.3e-4 /day, lifetime ~21 y) | `[DERIVED from SOURCED-FILE]` |
| Rodent turnover 1-3 %/day (young), falling with age (~0.07 %/day at 1 y) | `[RECALLED: Finegood 1995; Teta et al. 2005]`; Topp/ZDF parameter sets are of this order `[SOURCED-FILE]` |
| T2D autopsy: relative beta-cell volume -63% (obese T2D), -40% (obese IFG), -41% (lean T2D) vs matched controls; apoptosis up 3-fold (obese) and 10-fold (lean); replication very low and unchanged; neogenesis unchanged | `[SOURCED-SNIPPET: Butler et al. 2003 Diabetes 52:102, PubMed 12502499]` |
| T2D autopsy (Europe): beta-cell mass -41% (BMI<25) and -38% (BMI 26-40), ~39% on average; -24% with <5 y vs -54% with >15 y of diabetes | `[SOURCED-SNIPPET: Rahier et al. 2008 Diabetes Obes Metab]` |
| Glucose begins to rise at ~50% beta-cell loss; ~65% loss in overt diabetes; rodents tolerate ~80% | `[SOURCED-SNIPPET: Menge, Meier et al. 2008 Diabetes]` |
| Hemipancreatectomy donors: 7/28 abnormal glucose tolerance at 1 y, all with normal fasting glucose; 4/8 overtly diabetic after 9-18 y | `[SOURCED-SNIPPET: Kendall et al. 1990 NEJM and follow-up, via trial record NCT00841867]` |
| T1D: common view 80-95% loss at onset; meta-analysis of 63 patients dying within 3 weeks of diagnosis shows loss at onset correlates with age (largest in youngest); ~40% reduction suffices at age 20; proposed threshold = insulin-producing capacity vs body-weight-scaled demand | `[SOURCED-SNIPPET: Klinke 2008 PLoS ONE 3:e1374]` |

Workload hypothesis `[RECALLED concept; partially supported by SOURCED-SNIPPET of Jaberi-Douraki: attrition raises ER stress in remaining cells]`: per-cell demand = (whole-body insulin requirement)/(functional cell number); as cells are lost or become dysfunctional, demand per remaining cell rises, raising biosynthetic load, ER stress, ROS -> further loss (positive feedback; the hemipancreatectomy long-term data fit). Our multiscale coupling implements this automatically: organism G -> per-cell `J_syn` -> stress -> hazard -> mass -> G.

Diabetes read-outs `[ASSUMED thresholds = standard diagnostic criteria, RECALLED]`: fasting G >= 126 mg/dl (7.0 mM) diabetes, 100-125 IFG; 2-h OGTT >= 200 mg/dl; HbA1c >= 6.5% (use Palmer's glycation chain `[SOURCED-FILE]`).

---

## 9. T1D-relevant models of autoimmune killing

### 9.1 Maree, Kublik, Finegood, Edelstein-Keshet 2006 (Phil Trans R Soc A 364:1267) `[SOURCED-FILE: BIOMD0000000381]`
Revised Copenhagen model, neonatal NOD mouse, time in days, cells per ml:
```
dM/dt  = J + (k + b)*Ma - c*M - f1*M*Ba - e1*M*(M + Ma)        # resting macrophages
dMa/dt = f1*M*Ba - k*Ma - e2*Ma*(M + Ma)                       # activated macrophages
dBa/dt = W(t) + Amax*Cy/(kc + Cy) - (f1*M + f2*Ma + d)*Ba      # apoptotic beta cells
dBn/dt = d*Ba - (f1*M + f2*Ma)*Bn                              # necrotic beta cells (uncleared apoptotic cells)
dCy/dt = alpha*Bn*Ma - delta*Cy                                # cytotoxic cytokines, produced only on engulfing NECROTIC cells
W(t)   = Wmax*exp(-((t - 9)/3)^2)                              # developmental apoptotic wave, peak day 9
```
Values in file: J=5e4, c=0.1, b=0.09, d=0.5, k=0.4, e1=e2=1e-8, Amax=2e7, kc=1, alpha=5e-9, delta=25, f1=f2=1e-5 (NOD), Wmax=4e7, M(0)=4.77e5 `[SOURCED-FILE]`. Meaning of symbols and "Balb/c has larger f1,f2 (faster clearance) so the wave resolves" `[SOURCED-FILE notes/abstract]`; Balb/c numeric f1=2e-5, f2=5e-5 `[RECALLED]`. Lesson for us: impaired clearance of dying beta cells converts a transient death wave into self-sustaining inflammation — a bistable immune switch triggered by beta-cell-intrinsic death (so any genotype that raises intrinsic apoptosis can, with an immune-permissive background, tip into autoimmunity).

### 9.2 T-cell models — NOT opened `[RECALLED unless stated]`
- Mahaffy & Edelstein-Keshet 2007 SIAM J Appl Math 67:915 (CD8 T-cell cycles in NOD): activated A, memory M, effector E T cells, peptide p, beta cells B:
```
dA/dt = (sigma + alpha*M)*f1(p) - (beta + delta_A)*A - eps*A^2
dM/dt = beta*2^m1*f2(p)*A - f1(p)*alpha*M - delta_M*M
dE/dt = beta*2^m2*(1 - f2(p))*A - delta_E*E
dp/dt = R*E*B - delta_p*p            # peptide produced in proportion to killing
dB/dt = -kappa*E*B
f1 = p^n/(k1^n + p^n),  f2 = a*k2^m/(k2^m + p^m)
```
  (functional forms recalled with moderate confidence; parameter values NOT recalled reliably — do not use numbers without opening the paper.)
- Khadra, Santamaria, Edelstein-Keshet 2009 (J Theor Biol), T-cell avidity maturation/competition; Khadra, Pietropaolo, Nepom, Sherman 2011 PLoS ONE 6:e14796: one-clone then multi-clone models of islet-specific CD8/CD4 T cells plus B cells; autoantibody level/persistence depends on T-cell avidity AND killing efficacy, which together set timing of onset `[SOURCED-SNIPPET: abstract, PMC3091860]`. Jaberi-Douraki et al. 2014 "Predictive models of T1D progression: T-cell cycles and autoantibody release" `[SOURCED-SNIPPET: title, PMC3976292]`.
- "Nevo et al.": I believe this refers to Nevo, Golding, Neumann, Schwartz, Akselrod 2004 J Theor Biol ("Autoimmunity as an immune defense against degenerative processes"), a generic damage-autoimmunity feedback model `[RECALLED, uncertain that this is the intended paper]`.
- Magombedze et al. 2010 Math Biosci Eng (immune regulation of T1D); Shtylla et al. 2019 Front Physiol (single-compartment T1D model with macrophages, DCs, T cells, beta cells, glucose, insulin) `[RECALLED]`.

### 9.3 Optional immune-attack forcing for our simulator `[ASSUMED]`
```
dB/dt |immune = -kappa_imm * E(t) * V_cell * B
V_cell = MHCI(IFN/STAT1/NLRC5, ER stress) * Neo(ER stress, Ca_c, ROS) * Sens(Prime)     # beta-cell-intrinsic vulnerability, baseline 1
option A (prescribed):  E(t) = E0 * (1 + relapsing-remitting waveform)                 # environment knob "autoimmune pressure"
option B (closed loop): dE/dt = a_E * p^n/(k^n + p^n) * HLA_risk - delta_E*E ;  dp/dt = R * (h_apop + kappa_imm*E*V_cell) * B * Neo - delta_p*p
```
Biological justification `[RECALLED]`: ER stress generates neoantigens (defective ribosomal insulin products, Kracht et al. 2017 Nat Med; hybrid insulin peptides, Delong et al. 2016 Science; Ca-dependent PTMs via tTG2/PAD, Marre et al. 2018); HLA class I hyperexpression is a hallmark of T1D islets (Richardson et al. 2016 Diabetologia); cytokines (IFN-a/g, IL-1b, TNF) both raise MHC-I and prime apoptosis (section 7.5). Killing efficacy per T cell and avidity are the key immune-side determinants `[SOURCED-SNIPPET: Khadra 2011]`. The T1D outcome threshold should be demand-relative and age-dependent, not a fixed 80-95% `[SOURCED-SNIPPET: Klinke 2008]`.

---

## 10. Timescale separation strategies used in the literature

| Source | Strategy | Provenance |
|---|---|---|
| Topp 2000 | G, I treated as fast; analysis on the slow manifold of beta (quasi-steady-state G(beta), I(beta)) | `[SOURCED-SNIPPET abstract; SOURCED-FILE equations]` |
| Ha 2016 | Time unit days; no meals; G, I effectively daily means; explicit hierarchy tau_g = 2 d << tau_sigma = 250 d (human) << tau_b = 8570 d; rat uses the same equations with tau_sigma = 10.7 d, tau_b = 42.9 d | `[SOURCED-FILE]` |
| Ha & Sherman 2020 | Brute force: minute-resolution meals integrated for years with a stiff solver (CVODE, dt = 10 min output, total 5e6 min ~ 9.5 y), but the exocytosis cascade is reduced by QSS ("setting all dynamic variables of exo to be steady states"; "fast-slow analysis by considering N6 and N5 slow and all other fast") and electrical activity/Ca is replaced by algebraic functions ci(M+gamma), Cmd(ci) | `[SOURCED-FILE comments]` |
| Diedrichs 2018 / Erguler 2013 | UPR sensor binding (BiP-sensor, BiP-client) treated as instantaneous equilibrium (Diedrichs: algebraic B, Pp, Ip) or accelerated by a factor tmr=10 (Erguler) | `[SOURCED-FILE]` |
| Palmer 2014 / De Gaetano 2008 | Fast glucose/insulin kept as ODEs but slow drug/disease dynamics over ~90 days+ | `[SOURCED-FILE]` |
| Fast beta-cell models (Bertram-Sherman family) | ER Ca and ATP/ADP as slow variables of bursting; averaging over bursts | `[RECALLED]` |

Recommended scheme for `betacell` `[ASSUMED]`:
1. Fast layer -> emulator. For a grid of (G, slow-state theta = {GK/KATP/Ca-channel gene factors, OXPHOS capacity, SERCA scale, leak, granule store, Id, sigma-like capacity}), run the ms-min model to its attractor and store time-averages: ISR, mean Ca_c, mean Ca_er, ATP/ADP, O2 flux (ROS source), duty cycle. Interpolate (or fit a small surrogate). Re-run only when theta leaves the tabulated box.
2. Slow cell layer integrates in hours with averaged fast outputs (averaging theorem; error O(eps)). Intermediate variables with tau < ~10 min (ROS, eIF2a-P, sensor binding, G-I loop) at QSS.
3. Organism layer: for year-scale runs use QSS G, I given (B, per-cell ISR curve, Si) evaluated over a stylised daily profile (fasting + 3 meals) to get both fasting glucose and daily mean exposure — the slow cell layer should be driven by the daily distribution of G, not just the mean, because death/stress terms are steeply nonlinear (kA = 6 in Ha's A(M) `[SOURCED-FILE]`).
4. Population: either deterministic mass ODE with hazard `h_apop(theta)`, or N representative cells (lognormal heterogeneity, CV 0.2-0.3 `[RECALLED: Spencer 2009]`) with stochastic death/dedifferentiation; the heterogeneity matters because recruitment (Schuit) and fractional killing are threshold phenomena.
5. Screen cost control: adaptive stepping (days when stable, hours near transitions), early stop at diabetes threshold or 80-year horizon, cache by parameter vector.

---

## 11. Consolidated slow/organism-layer blueprint and parameter starter table `[ASSUMED synthesis of the above]`

State per representative cell (slow): `mRNA_ins, P_u, P_f, Gran, Btot (BiP), Ep, ATF4, ATF6n, XBP1s, CHOP, GADD34, TXNIP, Ca_er_scale (s_SERCA, leak), AOX, OxDamage, Mh, Md, Aut, Olig_IAPP, Id, MCL1/BCL2/BIM/PUMA (or Prime)`. Organism: `G, I, B_functional, B_dediff, Si(t), E(t)`.

Feedback loops that can generate the synergy/epistasis the screen is looking for:
1. Workload loop: fewer/weaker cells -> higher G -> higher per-cell J_syn -> ER stress/ROS -> death/dedifferentiation.
2. ER loop: misfolding -> CHOP -> SERCA down/leak up -> Ca_er down -> folding capacity down.
3. Redox-mito loop: ROS -> mito damage -> more ROS + less ATP -> less secretion -> higher G.
4. Translation-attenuation trade-off: PERK protects ER but cuts MCL1 and insulin output -> secretory failure + priming.
5. Immune loop: death -> antigen/necrosis -> inflammation/cytokines -> more death (Maree bistability).
Synergy is expected when two variants hit DIFFERENT buffers of the same loop (e.g. higher load x lower folding capacity; lower antioxidant x higher flux; lower MCL1 x higher BIM), because each buffer saturates (Hill/Goldbeter-Koshland/titration nonlinearities above).

| Parameter | Suggested default | Basis |
|---|---|---|
| Max proinsulin synthesis | 3.6e5 /min/cell (range to 1e6) | `[SOURCED-SNIPPET]` / `[RECALLED]` |
| Baseline misfold fraction | 0.10-0.20 | `[RECALLED]`, snippet 5-15% ambiguous |
| Granule store / content | 1e4 granules, 1e6 insulin each | `[SOURCED-SNIPPET]` |
| UPR kinetics | Diedrichs rate constants (per min) | `[SOURCED-FILE]` |
| BiP protein half-life / CHOP protein half-life | 46 h / 2.1 h | `[DERIVED from SOURCED-FILE]` |
| Antioxidant capacity vs liver | SOD 0.3, GPx 0.05-0.15, catalase 0-0.05 | `[SOURCED-SNIPPET]` |
| Human baseline apoptosis = replication | 1.3e-4 /day | `[DERIVED from SOURCED-FILE Ha 2016]` |
| Human max glucotoxic apoptosis / max replication | 4.6e-4 / 5.3e-4 per day | `[DERIVED from SOURCED-FILE]` |
| Adult human replication ceiling (age > 30) | near 0 to 0.2 %Ki67 (scenario parameter) | `[SOURCED-SNIPPET]` |
| Function time constants | gamma 2.1 d; sigma 250 d (human) | `[SOURCED-FILE]` |
| G-I loop | Eg0 1.44 /d, R0 864 mg/dl/d, Si 0.8 ml/uU/d (healthy) -> 0.2-0.4 (resistant), k 700 /d | `[SOURCED-FILE Ha 2016]` |
| Diabetes thresholds for mass | glucose rises at ~50% loss; overt T2D ~40-65% deficit; T1D onset 40-95%, age-dependent | `[SOURCED-SNIPPET]` |
| Dedifferentiated fraction | ~9% healthy, ~32% T2D (upper scenario); "minimal" (lower scenario) | `[SOURCED-SNIPPET]` |
| IL-1 dose-response on apoptosis/replication | Palmer functions | `[SOURCED-FILE]` |
| Caspase switch (validation only) | Legewie / EARM parameters | `[SOURCED-FILE]` |

---

## 12. Open uncertainties / verification to-do
1. No journal full text was opened. Everything tagged SOURCED-SNIPPET or RECALLED needs a full-text check before being presented as literature-derived in docs or a paper (needs `pmc.ncbi.nlm.nih.gov` etc. allowed).
2. "1 million proinsulin/min" vs "6,000/s" (3-fold discrepancy); misfold fraction (5-15% snippet vs "up to 20%" recalled).
3. Trusina 2008, Eissing 2004, Karin 2016, Mahaffy 2007, De Gaetano 2008 equations are recalled; Eissing values are internally consistent but unverified; Mahaffy parameter values deliberately omitted.
4. Erguler parameters are arbitrary-unit; Diedrichs is MEF-calibrated, not beta cell. No beta-cell-calibrated UPR ODE model with real units was found. Mapping "Stress" to proinsulin flux is our assumption.
5. Palmer 2014 time unit inferred (days), units of ka/kr therefore inferred.
6. Human beta-cell turnover: Ha's tau_b is the authors' modelling choice, not a measurement; human replication after age 30 may be ~0, which would make mass loss effectively irreversible — treat replication ceiling as a scenario parameter.
7. Dedifferentiation magnitude in human T2D is disputed (Cinti vs Butler).
8. ROS, mitochondrial quality, autophagy, identity and BCL-2 rheostat modules in sections 3-7 are ASSUMED functional forms; no quantitative beta-cell-specific published ODE models were opened for them (Fridlyand & Philipson 2004 and Heuett & Periwal 2010 are recalled candidates).
9. The BioModels GitHub mirror stops at ID 706; later curated models (possible newer beta-cell/T1D/UPR models) were not checked.
