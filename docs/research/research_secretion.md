# Research sweep 1/4 - FAST LAYER: stimulus-secretion coupling in the single beta cell

Scope: published mathematical models of glucose-stimulated insulin secretion (GSIS) at the ms-to-minutes scale,
with equations and parameter values transcribed so they can be implemented without the papers, plus the
parameter -> gene mapping and numerical notes for coupling to the slow layer.

Status: hypothesis-generating research software. Every gene -> parameter link in section 9 is a modelling
assumption, not a clinical fact.

---------------------------------------------------------------------------------------------------

## 0. Provenance: what was actually opened this session

### 0.1 Access situation
- WebFetch could NOT reach `www.math.fsu.edu` (Bertram's software page), `pmc.ncbi.nlm.nih.gov`, or `modeldb.science`
  (DNS refused: hosts are outside the session's allowed network domains). To fetch them, those hosts have to be
  added to the session's network settings. No further hosts were tried after three failures.
- `curl`/`git clone` to **github.com / raw.githubusercontent.com works**, and GitHub mirrors of the primary model
  code exist. Everything tagged SOURCED-CODE below was read verbatim from these mirrors.
- WebSearch works but returns only result summaries. Facts seen only that way are tagged SEARCH (weak evidence).

### 0.2 Provenance tags used in this file
| Tag | Meaning |
|---|---|
| `[SOURCED-CODE: <file>]` | Value/equation read this session in the authors' own XPP/Matlab source file (via GitHub mirror). Verbatim copies are saved, see 0.3. |
| `[SOURCED-TEXT: Riz2014]` | Read this session in a cached full text of Riz, Braun, Pedersen 2014 PLoS Comput Biol 10:e1003389 (third-party cache of the open-access paper; PDF-to-text extraction dropped minus signs and garbled fractions, cross-checked against the authors' XPP file). |
| `[SOURCED-3P: <file>]` | Read this session in a third-party re-implementation or a database re-export (not the authors' own file). |
| `[SEARCH: <url>]` | Seen only in a web-search result summary this session; the page itself was not opened. Weak. |
| `[RUN: <script>]` | Number computed by me this session by integrating the transcribed model in Python/scipy. |
| `[RECALLED: <citation>]` | From memory, NOT verified this session. Treat value as approximate and citation as to-be-checked. |
| `[ASSUMED]` | Modelling choice / recommendation of this document. |

### 0.3 Verbatim source files saved for the engineer
Directory: `/tmp/claude-0/-home-user/401f2697-cd68-55dc-88f9-2ec89f1f6e63/scratchpad/design/sources_fast/`

Origin A = `https://github.com/artielbm/artielbm.github.io` (Arthur Sherman's model site, commit 8f20716, dated 2026-09-23), folder `Models/`.
Origin B = `https://github.com/ModelDBRepository/267564` (ModelDB mirror).
Origin C = `https://github.com/sys-bio/temp-biomodels` (BioModels mirror, `final/BIOMD0000000376/`).
Origin D = `https://github.com/matthiaskoenig/sbmlutils` (`src/sbmlutils/resources/testdata/xpp/PLoSCompBiol_Fig1.ode`).
Origin E = `https://github.com/monarch-initiative/dismech` (`references_cache/PMID_24391482.md`).
Origin F = `https://github.com/onecalfman/IntegratedOscillatorModel.jl` (third-party Julia code, commit 4506c30).

| Saved file | Origin | Paper it belongs to (as stated in the file header / readme) |
|---|---|---|
| `IOM2.0_Marinelli2022_BJ121-1449_ModelDB267564_IOM.ode` | B (identical to A `Invariance/IOM.ode` except header) | Marinelli et al. 2022 Biophys J 121:1449-1464, "Oscillations in K(ATP) conductance drive slow calcium oscillations in pancreatic beta-cells" |
| `IOM2.0_Marinelli2022_BJ121-692_PFKM.ode` | A `IOM2.0/`, `PFKm/BJ_22a.ode` | Marinelli et al. 2022 Biophys J 121:692-704 (PFK-M knockout paper) |
| `IOM1.7_Fletcher_barebones.ode/.m` | A `IOM1.7/` | Fletcher et al. 2022 Physiology 37:216-223 model, bare-bones version (adds Isoc) |
| `IOM1.7_plus_Chen_secretion_Fletcher2022_Physiology.ode` | A `Subthreshold/` (also ModelDB 267562) | Fletcher, Marinelli, Bertram, Satin, Sherman 2022 Physiology 37:216-223 |
| `IOM1.0_McKenna2016_Fig3.ode`, `DOM_McKenna2016_Fig2.ode` | A `McKenna/` | McKenna et al. 2016 Biophys J 110:733-742 |
| `DOM1.0_Bertram2004_glycophan.ode` | A `DOM1.0/` | Bertram, Satin, Zhang, Smolen, Sherman 2004 Biophys J 87:3074-3087 |
| `DOM2.0_Bertram2007_BIOMD0000000376_export.ode` | C | Bertram, Satin, Pedersen, Luciani, Sherman 2007 Biophys J 92:1544-1555 (SBML -> XPP auto-export; NOT the authors' file) |
| `Mito_Bertram2006_JTB.ode` | A `MitoJTB06/` | Bertram, Pedersen, Luciani, Sherman 2006 J Theor Biol 243:575-586 |
| `PBM_BertramSherman2004_*.ode` | A `Invariance/PBM.ode`, `Phantom_II/figure13.ode` | Bertram & Sherman 2004 Bull Math Biol 66:1313-1344 |
| `ChayKeizer1983_ck.ode` | A `ChayKeizer/` | Chay & Keizer 1983 Biophys J 42:181-190 |
| `ChayKeizer_like_with_ER_ShermanBertram2005.ode` | A `Wiley/cker.ode` | Sherman & Bertram 2005 Wiley encyclopedia chapter |
| `ShermanRinzelKeizer1988_srk.ode` | A `SRK/` | Sherman, Rinzel, Keizer 1988 Biophys J 54:411-425 |
| `ShermanRinzel1992_smodel_burst.ode` | A `SModel/` | Sherman & Rinzel 1992 PNAS 89:2471-2474 |
| `KeizerMagnus1989_km.ode` | A `KeizerMagnus/` | "adapted from" Keizer & Magnus 1989 Biophys J 56:229-242 |
| `Chen2008_{steps,phitwo,potentiation,ramp,henquin-pools,fast,cav-ko}.ode` | A `Chen08/` | Chen, Wang, Sherman 2008 Biophys J 95:2226-2241 |
| `PedersenSherman2009_hcsp_PNAS09.ode`, `..._hcsp-fast.ode` | A `HCSP/` | Pedersen & Sherman 2009 PNAS 106:7432-7436 |
| `Riz2014_human_PLoSCompBiol_Fig1.ode` | D | Riz, Braun, Pedersen 2014 PLoS Comput Biol 10:e1003389 (authors' supplementary XPP file, redistributed as test data) |
| `Riz2014_fulltext_cache_PMID24391482.md` | E | same paper, extracted full text |
| `Peercy2015_cAMP_Fig5B.ode` | A `cAMP_Oscs/` | Peercy, Sherman, Bertram 2015 Biophys J 109:439-449 |
| `HaSherman2020_pathway.ode`, `HaSatinSherman2016_human.ode` | A `Pathways/`, `Pathogenesis/` | Ha & Sherman 2020 Am J Physiol Endocrinol Metab; Ha, Satin, Sherman 2016 Endocrinology 157:624-635 |
| `IOM1.5_thirdparty_julia_*.jl` | F | third-party re-implementation said to follow Marinelli et al. 2018 J Theor Biol 454:310-319 |
| `py_checks/iom2.py`, `iom2_dose.py`, `iom17sec.py`, `iom17_step.py` | written this session | my Python transcriptions used for the RUN numbers |

NOT obtained (need the FSU / PMC hosts): the authors' own `BJ_07` files (Bertram 2007), `JTB_18a.ode`/`JTB_18b.ode`
(IOM 1.5: Marinelli 2018, McKenna & Bertram 2018), the text of Bertram-Satin-Sherman 2018 Diabetes 67:351-359,
Pedersen 2010 Biophys J 99:3200-3207 text, Grodsky 1972 J Clin Invest 51:2047 text, Rorsman & Ashcroft 2018 text.

---------------------------------------------------------------------------------------------------

## 1. Model family map and recommendation

| Model | States | Time unit | What it gives | Use in `betacell` |
|---|---|---|---|---|
| Chay-Keizer 1983 | 5 (V, m, h, n, Ca) | ms | fast bursting by Ca -> K(Ca) | historical only |
| Sherman-Rinzel-Keizer 1988 | 3 (V, n, Ca) | ms | minimal Ca-driven burster | unit-test toy |
| s-model (Sherman-Rinzel 1992) | 3 (V, n, s) | ms | generic slow-variable burster | unit-test toy |
| Keizer-Magnus 1989 (adapted) | 4 (V, n, c, ADP-fraction) | ms | first Ca -> ATP/ADP -> K(ATP) loop | idea source |
| Phantom burster (Bertram-Sherman 2004) | 5 (V, n, c, c_er, a) | ms | fast/medium/slow bursting, ER Ca, IP3R term | reduced fast model candidate |
| DOM 1.0 (Bertram 2004) | 7 (V, n, c, ADP, c_er, G6P, FBP) | ms | adds PFK glycolytic oscillator | superseded |
| DOM 2.0 (Bertram 2007) | 11 (+ NADHm, psi_m, Ca_m, ADPm) | ms | glycolysis + mitochondria | superseded by IOM 2.0 |
| IOM 1.0 (McKenna 2016) | 7 (V, n, c, c_er, F6P, FBP, ATPc) | ms | Ca-activated PDH: Ca feedback onto glycolysis | superseded |
| IOM 1.5 (Marinelli 2018) | 8 (V, n, c, c_er, c_m, ADP, F6P, FBP) | ms | canonical IOM | authors' file not obtained |
| **IOM 1.7 (Fletcher 2022)** | 7 (V, n, c, c_er, ADP, F6P, FBP) | ms | Hill pumps, pump-linked ATP hydrolysis, GK Hill function of G (K=8 mM, n=1.7); published together with the Chen exocytosis module | **default "tier B" fast model** |
| **IOM 2.0 (Marinelli 2022)** | 11 (+ c_m, ADPm, NADHm, psi_m) | ms | explicit mitochondria (ANT, F1F0, respiration, uniporter, NCLX), two PFK isoforms | **"tier C" for mitochondrial genes** |
| Chen-Wang-Sherman 2008 | 8 pools + Cmd, Ci | s | docked/primed/RRP pools, microdomain Ca, amplifying pathway, biphasic secretion | **exocytosis module** |
| Pedersen-Sherman 2009 | 9 pools (+3x2 release chains) | s | newcomer granules, highly Ca-sensitive pool | optional variant |
| Riz-Braun-Pedersen 2014 (human) | 10 (+3 glycolysis + a) | ms | human channel complement: Na, T/L/PQ Ca, Kv, BK, SK, HERG, K(ATP), leak | **"tier H" for human channel genes** |
| Ha-Sherman 2016/2020 | algebraic fast layer + slow ODEs | min/day | precedent for collapsing the fast layer into algebraic functions | **template for fast -> slow coupling ("tier A")** |

Recommendation `[ASSUMED]`:
1. Implement IOM 1.7 + Chen 2008 exocytosis exactly as in `IOM1.7_plus_Chen_secretion_Fletcher2022_Physiology.ode`
   (17 ODEs). It is the only published, author-distributed file found that already joins the IOM to a granule-pool
   model and has glucose as an explicit input in mM with glucokinase S0.5 = 8 mM, n = 1.7.
2. Implement IOM 2.0 (11 ODEs) as an alternative metabolic core when a genotype touches mitochondrial parameters.
3. Implement the Riz 2014 human model as a separate electrophysiology core for human-specific channels
   (SCN, CACNA1A/H, KCNH2, KCNN, KCNMA1); it is in pA/pF and resolves single action potentials.
4. Do not run the fast ODEs inside the slow loop. Build a cached response surface (section 10.4).

---------------------------------------------------------------------------------------------------

## 2. Shared building blocks of the Bertram/Satin/Sherman family

Units in all IOM/DOM/PBM files `[SOURCED-CODE: IOM2.0 ...ode header]`: time ms; V mV; conductance pS; current fA;
capacitance fF (Cm = 5300 fF = 5.3 pF); concentrations uM; fluxes uM/ms; alpha in umol/(fA ms) (when divided by cell volume in L gives uM/(fA ms)).

### 2.1 Membrane equation and currents (mouse-type, 4 currents)
```
Cm dV/dt = -(I_Ca + I_K + I_K(Ca) + I_K(ATP))            [+ I_soc in IOM 1.7 bare-bones]
dn/dt    = (n_inf(V) - n)/tau_n

m_inf(V) = 1/(1 + exp((v_m - V)/s_m))        I_Ca    = g_Ca  * m_inf(V) * (V - V_Ca)
n_inf(V) = 1/(1 + exp((v_n - V)/s_n))        I_K     = g_K   * n        * (V - V_K)
q_inf(c) = c^h/(k_d^h + c^h)                 I_K(Ca) = g_KCa * q_inf(c) * (V - V_K)
                                             I_K(ATP)= gbar_KATP * o_inf(ADP,ATP) * (V - V_K)
```
`[SOURCED-CODE: all IOM/DOM files; identical functional forms]`

### 2.2 K(ATP) open fraction (Magnus-Keizer form)
```
MgADP = 0.165*ADP      ADP3- = 0.135*ADP      ATP4- = 0.05*ATP          (uM)
o_inf = [ 0.08*(1 + 2*MgADP/k_dd) + 0.89*(MgADP/k_dd)^2 ]
        / [ (1 + MgADP/k_dd)^2 * (1 + ADP3-/k_td + ATP4-/k_tt) ]
k_dd = 17 uM, k_td = 26 uM, k_tt = 1 uM
```
`[SOURCED-CODE: IOM2.0, IOM1.7, DOM1.0, McKenna Fig3 - same numbers in all]`. The DOM 1.0 file attributes the form to
"Magnus and Keizer, 1998" `[SOURCED-CODE comment]`; the underlying channel-state model is Hopkins et al. 1992
`[RECALLED: Hopkins, Fatherazi, Peter-Riesch, Corkey, Cook 1992 J Membr Biol 129:287]`.
Diazoxide is simulated by raising k_tt, tolbutamide by lowering gbar_KATP `[SOURCED-CODE comment IOM1.7; third-party README]`.

Operating point `[RUN: inline calculation with atot = 3000 uM, gbar = 19700 pS]`:

| ADP (uM) | ATP (uM) | ATP/ADP | o_inf | g_KATP (pS) |
|---|---|---|---|---|
| 600 | 2239 | 3.73 | 0.0058 | 114 |
| 700 | 2062 | 2.95 | 0.0065 | 127 |
| 800 | 1855 | 2.32 | 0.0073 | 144 |
| 900 | 1591 | 1.77 | 0.0086 | 169 |
| 1000 | 1000 | 1.00 | 0.0133 | 261 |

So the model works at about 0.6-1.3% channel open fraction; bursting sits in a g_KATP window of roughly 110-260 pS.
Any gene effect on gbar_KATP or on the ATP-sensitivity constants acts through this narrow window.

### 2.3 Adenine nucleotides (adenylate-kinase equilibrium)
```
A_tot = ATP + ADP + AMP (conserved),   AMP = ADP^2/ATP
=> ATP = 0.5*( A_tot - ADP + sqrt( (A_tot - ADP)^2 - 4*ADP^2 ) )
```
`[SOURCED-CODE: IOM2.0, IOM1.7, DOM1.0]`; A_tot = 3000 uM in IOM 1.7/2.0 and DOM 1.0. The square root is real only for
ADP <= A_tot/3 (1000 uM): clamp the radicand at 0 in code `[RUN: observed NaN above 1000 uM]`.
Exceptions: Bertram 2007 export uses ATP = A_tot - ADP with A_tot = 2500 uM and constant AMP = 500 uM `[SOURCED-3P: BIOMD0000000376 export]`;
McKenna 2016 uses ATPc as the state, ADPc = 2.5 mM - ATPc, AMP = 0.5 (mM units) `[SOURCED-CODE: McKenna Fig3]`.

### 2.4 PFK rate (Smolen 1995 16-state allosteric model)
Binary indices a (AMP bound), b (FBP bound), g (F6P bound), d (ATP bound):
```
w(a,b,g,d) = (AMP/K1)^a (FBP/K2)^b (F6P^2/K3)^g (ATP^2/K4)^d
             / ( f_amp^(a*g) * f_mt^(a*d) * f_fbp^(b*g) * f_bt^(b*d) * f_atp^(g*d) )
J_PFK = v_PFK * [ w(1,1,1,0) + k_PFK * SUM_{g=1, (a,b,d) != (1,1,0)} w ] / SUM_{all 16} w
```
`[SOURCED-CODE: weight1..weight16 lines of IOM2.0 / IOM1.7 / DOM1.0, checked term by term; my Python version of this
formula reproduces oscillations, see section 10]`. Naming in the 2004 paper: f_amp = f13, f_mt = f41, f_fbp = f23,
f_bt = f42, f_atp = f43 `[SOURCED-CODE comment, DOM1.0 glycophan.ode]`.
Common values: K1 = 30 (uM), K2 = 1 (uM), K3 = 50000 (uM^2, enters as F6P^2/K3), K4 = 1000 (uM^2, enters as ATP^2/K4), f_amp = 0.02, f_atp = 20, f_fbp = 0.2,
f_bt = 20, f_mt = 20 `[SOURCED-CODE]`. k_PFK ("lambda" in 2004) = 0.06 (0.05 / 0.04 in the two IOM 1.7 files).

### 2.5 Ca handling
```
dc/dt    = f_ca * ( J_mem - J_er [- J_m/sigma_m] )
dc_er/dt = f_ca * sigma_er * J_er                (sigma_er = V_cyt/V_er = 31; f_ca = 0.01 free fraction)
J_mem    = -( alpha*I_Ca + J_PMCA )              alpha = 4.5e-6 uM/(fA ms)  ( = 5.18e-18 umol/(fA ms) / 1.15e-12 L )
J_er     = J_SERCA - p_leak*(c_er - c)
```
Linear pumps (DOM, IOM 1.0/1.5/2.0): J_PMCA = k_PMCA*c, J_SERCA = k_SERCA*c.
Hill pumps (IOM 1.7): J_PMCA = v_PMCA*c^2/(c^2 + K_PMCA^2), J_SERCA = v_SERCA*c^2/(c^2 + K_SERCA^2). `[SOURCED-CODE]`
Optional IP3 receptor flux (phantom burster): J_IP3 = [c/(d_act + c)] * [IP3/(d_IP3 + IP3)] * [d_inact/(d_inact + c)] * (c_er - c),
d_act = 0.35, d_inact = 0.4, d_IP3 = 0.5 uM `[SOURCED-CODE: Phantom_II/figure13.ode; note the bare-bones IOM 1.7 file has a
commented-out cubic variant with p_IP3 = 1]`.
Optional store-operated current (IOM 1.7 bare-bones): I_soc = g_soc * K_soc^4/(K_soc^4 + c_er^4) * (V - V_soc),
V_soc = -20 mV, K_soc = 300 uM, g_soc = 0 by default (10 pS "for commentary") `[SOURCED-CODE: IOM_1_7.ode]`.

---------------------------------------------------------------------------------------------------

## 3. IOM 2.0 (Marinelli et al. 2022) - full equations and parameters

All from `[SOURCED-CODE: IOM2.0_Marinelli2022_BJ121-1449_ModelDB267564_IOM.ode]` unless noted. 11 state variables:
V, n, c, c_er, c_m (file name `cam`), ADP, F6P, FBP, ADPm, NADHm, psi_m. Mitochondrial species are in uM here
(they were mM in the 2006/2007 models).

### 3.1 Equations
```
dV/dt    = -(I_Ca + I_K + I_K(Ca) + I_K(ATP))/Cm
dn/dt    = (n_inf - n)/tau_n
dc/dt    = f_ca*( J_mem - J_m/sigma_m - J_er )
dc_er/dt = f_ca*sigma_er*J_er
dc_m/dt  = f_ca*J_m
dADP/dt  = J_hyd - J_ANT/sigma_m
dF6P/dt  = 0.3*( J_GK - J_PFK )
dFBP/dt  = J_PFK - J_PDH/(2*sigma_m)
dADPm/dt = J_ANT - J_F1F0
dNADHm/dt= J_PDH + J_DH - J_O
dpsi_m/dt= ( J_Hres - J_Hatp - J_ANT - J_Hleak - J_NaCa - 2*J_uni )/C_mito

J_mem  = -( (alpha/V_cyt)*I_Ca + k_PMCA*c )
J_er   = k_SERCA*c - p_leak*(c_er - c)
J_uni  = (p21*psi_m - p22)*c^2
J_NaCa = p23*(c_m - c)*exp(p24*psi_m)
J_m    = J_uni - J_NaCa
J_GK   = v_GK/(1 + (K_GK/G)^n_GK)                       (G in uM)
J_PFK  = J_PFK-M + J_PFK-C     (two copies of section 2.4 with different K2, K4)
s_inf  = c_m/(c_m + K_CaPDH);   J_GPDH = s_inf*sqrt(FBP)
J_PDH  = v_PDH*J_GPDH/(K_NADHm,PDH + NADHm/NADm),   NADm = NADm_tot - NADHm
J_DH   = v_DH*[c_m/(c_m + K_CaDH)]/(K_NADHm,DH + NADHm/NADm)
ATPm   = Am_tot - ADPm
J_ANT  = p19/(1 + p20*ADPm/ATPm) * exp(FRT/2 * psi_m)
J_hyd  = (k_hyd*c + k_hyd,bas)*ATP
J_F1F0 = [p16*p13/(p13 + ATPm)] / (1 + exp((p14 - psi_m)/p15))
J_O    = p4*NADHm/(p5 + NADHm) / (1 + exp((psi_m - p6)/p7))
J_Hres = p8*NADHm/(p9 + NADHm) / (1 + exp((psi_m - p10)/p11))
J_Hatp = 3*J_F1F0
J_Hleak= p17*psi_m - p18
```
Note the sign convention: in this file J_er is flux INTO the ER and J_m is flux INTO mitochondria.
Note J_NaCa here is p23*(c_m - c)*exp(...), whereas the 2006/2007 models use p23*(c_m/c)*exp(...) `[SOURCED-CODE: JTB_06.ode; SOURCED-3P: BIOMD376]`.

### 3.2 Parameters (IOM 2.0)
| Symbol (file name) | Value | Unit | Meaning |
|---|---|---|---|
| g_Ca (`gca`) | 1000 | pS | Ca conductance |
| V_Ca | 25 | mV | |
| v_m (`nim`), s_m | -20, 12 | mV | I_Ca activation |
| g_K (`gk`) | 2700 | pS | delayed rectifier |
| V_K | -75 | mV | |
| tau_n | 20 | ms | |
| v_n (`nin`), s_n | -16, 5 | mV | |
| g_KCa (`gkca`) | 150 | pS | K(Ca); 150 -> ~6 min bursts, 300 -> ~2 min, 700 -> ~9 s `[SEARCH: pmc.ncbi.nlm.nih.gov/articles/PMC9072586/figure/fig13]` |
| k_d, Hill | 0.5 uM, 2 | | K(Ca) activation |
| gbar_KATP | 19700 | pS | |
| k_dd, k_td, k_tt | 17, 26, 1 | uM | K(ATP) nucleotide constants |
| A_tot | 3000 | uM | cytosolic adenine nucleotides |
| alpha | 5.18e-18 | umol/(fA ms) | current -> flux |
| V_cyt | 1.15e-12 | L | |
| k_PMCA | 0.2 | 1/ms | |
| k_SERCA | 0.4 | 1/ms | |
| p_leak | 2.0e-4 | 1/ms | ER leak |
| p21, p22 | 0.013, 1.6 | uM^-1 ms^-1 mV^-1; uM^-1 ms^-1 | uniporter |
| p23, p24 | 0.0015, 0.016 | 1/ms; 1/mV | mitochondrial Na/Ca exchanger |
| v_GK, K_GK, n_GK | 0.0037 uM/ms, 19e3 uM, 2 | | glucokinase flux vs G (default G = 11e3 uM gives J_GK = 0.00093) |
| PFK-M: K1, K2, K3, K4 | 30, 1, 50000, 1000 | | |
| PFK-C: K1, K2, K3, K4 | 30, 2, 50000, 100 | | |
| both: f_amp, f_atp, f_fbp, f_bt, f_mt | 0.02, 20, 0.2, 20, 20 | | |
| k_PFK (M and C) | 0.06 | | |
| v_PFK-M, v_PFK-C | 0.01, 0.01 | uM/ms | |
| K_CaPDH | 1.5 | uM | c_m activation of PDH |
| Am_tot | 15000 | uM | mitochondrial adenine nucleotides |
| p19, p20 | 0.6, 2 | | ANT |
| FRT | 0.037 | 1/mV | F/RT |
| k_hyd, k_hyd,bas | 1.864e-6, 6.48e-7 | uM^-1 ms^-1; 1/ms | ATP hydrolysis, Ca-dependent and basal |
| p13, p14, p15, p16 | 10000 uM, 190 mV, 8.5 mV, 4 uM/ms | | F1F0 ATP synthase |
| p4, p5, p6, p7 | 5.28 uM/ms, 250 uM, 165 mV, 5 mV | | respiration (O2 consumption) |
| NADm_tot | 10000 | uM | |
| K_NADHm,PDH; v_PDH | 1.3; 0.4 | | PDH |
| v_DH, K_CaDH, K_NADHm,DH | 1.1, 0.08 uM, 1.3 | | Ca-activated TCA dehydrogenases |
| p17, p18 | 0.0014, 0.02 | | proton leak |
| p8, p9, p10, p11 | 7.4, 100 uM, 165 mV, 5 mV | | respiratory proton pumping |
| Cm | 5300 | fF | |
| f_ca | 0.01 | | free Ca fraction |
| sigma_m, sigma_er | 290, 31 | | volume ratios |
| C_mito | 180 | uM/mV | inner-membrane capacitance |
| Initial conditions | V=-45, n=0, c=0.1, c_er=320, c_m=1, ADP=970, F6P=14, FBP=84, ADPm=14200, NADHm=4150, psi_m=170 | | |
| XPP numerics | cvode, tol 1e-10, dt 10, total 900000 ms | | |

Difference in the PFK-M knockout file (`IOM2.0_..._PFKM.ode`): J_GK is a constant 0.001 uM/ms; everything else identical `[SOURCED-CODE: diff of the two files]`.

### 3.3 Behaviour of my transcription `[RUN: py_checks/iom2_dose.py; 45 min simulated, statistics over the last ~25 min]`
| G (mM) | mean c (uM) | c range (uM) | V range (mV) | mean ATP/ADP | fraction of time V > -50 mV | slow period (min) |
|---|---|---|---|---|---|---|
| 2 | 0.039 | 0.037-0.041 | -68.2..-66.9 | 1.17 | 0 | - |
| 4 | 0.048 | 0.047-0.048 | -64.8..-64.5 | 1.36 | 0 | - |
| 5 | 0.059 | 0.057-0.061 | -62.0..-61.1 | 1.46 | 0 | - |
| 6 | 0.075 | 0.049-0.197 | -65.7..-20.9 | 1.40 | 0.13 | (long, not resolved) |
| 7 | 0.091 | 0.053-0.197 | same | 1.42 | 0.20 | 8.5 |
| 8 | 0.095 | 0.055-0.197 | same | 1.42 | 0.21 | 7.1 |
| 9 | 0.113 | 0.057-0.197 | same | 1.42 | 0.30 | 6.3 |
| 11 | 0.132 | 0.060-0.198 | same | 1.41 | 0.39 | 5.6 |
| 13 | 0.141 | 0.062-0.199 | same | 1.40 | 0.41 | 6.4 |
| 15 | 0.146 | 0.063-0.199 | same | 1.39 | 0.41 | 7.3 |
| 20 | 0.157 | 0.148-0.171 | -51.8..-22.5 | 1.36 | 0.38 | continuous |

Reading: threshold for electrical activity between 5 and 6 mM; slow oscillations with ~5-8 min period from 7 to 15 mM;
plateau fraction and mean Ca rise with glucose and saturate. This agrees qualitatively with the search-result statement that
the IOM bursts with a ~6 min period at 11 mM for g_KCa = 150 pS `[SEARCH: PMC9072586 fig13 summary]`. I did not compare traces against the published figures.
Caveat: the model's ATP/ADP ratio moves only between ~1.2 and ~1.5. It is NOT calibrated to measured islet ATP/ADP ratios (section 8.3).

---------------------------------------------------------------------------------------------------

## 4. IOM 1.7 (Fletcher et al. 2022) with the Chen exocytosis module - default fast model

All from `[SOURCED-CODE: IOM1.7_plus_Chen_secretion_Fletcher2022_Physiology.ode]` (call this "1.7-S"); differences in the
bare-bones file `IOM1.7_Fletcher_barebones.ode` ("1.7-B") are listed in 4.3. File header: "Based on JTB_18a.ode, adding the Chen et al. 2008 secretion model".

### 4.1 Equations (7 electrical/metabolic states + c_md + af + 8 granule states)
```
J_GK    = v_GK * G^n_GK/(G^n_GK + K_GK^n_GK)                    (G in mM)
J_PFK   = section 2.4 with one isoform
J_GAPDH = sqrt(FBP)
c_m     = k_cam * c                                             (mitochondrial Ca slaved to c)
J_PDH   = v_PDH * [c_m/(c_m + K_CaPDH)] * J_GAPDH
y       = k_y * J_PDH
J_prod  = exp( (r + y)*(1 - k_KM*c) ) * ADP                     (k_KM = 0: no Keizer-Magnus Ca inhibition)
J_hyd   = ( v_hyd,bas + v_hyd*(J_PMCA + J_SERCA/2) ) * ATP
V_K     = 23.537*ln(K_o/120)                                    (K_o = 5 mM -> -74.8 mV)
currents: section 2.1 with K(Ca) Hill coefficient 4
J_in    = -alpha*I_Ca
J_PMCA  = nu_PMCA*c^2/(c^2 + K_PMCA^2);  J_SERCA = nu_SERCA*c^2/(c^2 + K_SERCA^2);  J_leak = p_leak*(c_er - c)

dV/dt    = -(I_Ca + I_K + I_K(Ca) + I_K(ATP))/Cm
dn/dt    = (n_inf - n)/tau_n
dc/dt    = f_ca*( J_in - J_PMCA - (J_SERCA - J_leak) )
dc_er/dt = f_ca*sigma_er*( J_SERCA - J_leak )
dc_md/dt = f_ca*( J_in/v_md - B*(c_md - c) )                    (exocytotic microdomain Ca)
dADP/dt  = ( J_hyd - J_prod )/tau_a
dF6P/dt  = 0.3*( J_GK - J_PFK )
dFBP/dt  = J_PFK - 0.5*J_PDH

Amplifying factor:  d(af)/dt = ( J_GAPDH/(J_GAPDH + k_af) - af )/tau_af
r3 = r3_bas + r30 * c/(c + K_p) * (1 + v_af*af)       (resupply / mobilisation, granules per s)
r2 = r20 * c/(c + K_p)                                 (priming, 1/s)

Granule pools (rates per second; multiply right-hand sides by ts = 0.001 because time is in ms):
dN6/dt = r3 + r_m2*N5 - (r_m3 + r2)*N6                         N6: docked, not primed
dN5/dt = r_m1*N1 - (r1 + r_m2)*N5 + r2*N6                      N5: primed, outside the microdomain
dN1/dt = -(3*k_p1*c_md + r_m1)*N1 + k_m1*N2 + r1*N5            N1: primed, at the Ca-channel microdomain (IRP), 0 Ca bound
dN2/dt = 3*k_p1*c_md*N1 - (2*k_p1*c_md + k_m1)*N2 + 2*k_m1*N3  N2: 1 Ca bound
dN3/dt = 2*k_p1*c_md*N2 - (k_p1*c_md + 2*k_m1)*N3 + 3*k_m1*N4  N3: 2 Ca bound
dN4/dt = k_p1*c_md*N3 - (3*k_m1 + u1)*N4                       N4: 3 Ca bound, prefusion
dNF/dt = u1*N4 - u2*NF                                         NF: fused
dNR/dt = u2*NF - u3*NR                                         NR: releasing
ISR    = 60*9*(u3*NR)                                          (file's output variable; 9 = insulin per granule scaling, 60 = per minute)
```
Pool descriptions are from the file's comments `[SOURCED-CODE]`.

### 4.2 Parameters ("1.7-S")
| Symbol | Value | Unit | Note |
|---|---|---|---|
| v_GK, K_GK, n_GK | 0.0070 uM/ms, 8.0 mM, 1.7 | | glucokinase |
| K1..K4 | 30, 1, 50000, 1000 | | PFK |
| f_amp, f_atp, f_fbp, f_bt, f_mt | 0.02, 20, 0.2, 20, 20 | | |
| k_PFK, v_PFK | 0.040, 0.0075 uM/ms | | |
| v_PDH, K_CaPDH | 0.0125, 200 uM | | |
| k_cam | 400 | | c_m = 400*c |
| k_y, r, k_KM | 25, 0.75, 0 | | ADP phosphorylation |
| v_hyd, v_hyd,bas | 5.0, 1.0 | | ATP hydrolysis linked to pump rates |
| A_tot | 3000 | uM | |
| tau_a | 300000 | ms | |
| g_Ca, V_Ca, v_m, s_m | 1000 pS, 25, -20, 12 mV | | |
| g_K, v_n, s_n, tau_n | 2700 pS, -16, 5 mV, 20 ms | | |
| g_KCa, k_d, Hill | 500 pS, 0.5 uM, 4 | | file comment cites SK EC50 ~0.44-0.48 uM, n ~4 (PMID 11134030) |
| gbar_KATP, k_tt, k_dd, k_td | 26000 pS, 1, 17, 26 uM | | |
| alpha | 4.5e-6 | uM/(fA ms) | |
| nu_PMCA, K_PMCA | 0.04 uM/ms, 0.1 uM | | |
| nu_SERCA, K_SERCA | 0.35 uM/ms, 0.2 uM | | |
| p_leak | 0.0002 | 1/ms | |
| v_md, B | 0.0055, 10 | -, 1/ms | microdomain volume fraction and exchange rate |
| f_ca, sigma_er, Cm | 0.01, 31, 5300 fF | | |
| k_af, tau_af, v_af | 10, 50000 ms, 8 | | amplifying factor ("ideally should mimic NADPH", file comment) |
| K_p | 2.3 | uM | Ca dependence of r2, r3 |
| r3_bas, r30 | 0.075, 1.205 | granules/s | |
| r20 | 0.015 | 1/s | |
| k_p1, k_m1 | 20 uM^-1 s^-1, 100 1/s | | Ca binding to the fusion sensor |
| r1, r_m1 | 0.6, 1 | 1/s | N5 <-> N1 |
| r_m2, r_m3 | 0.001, 0.0001 | 1/s | |
| u1, u2, u3 | 2000, 3, 0.02 | 1/s | fusion, pore expansion, insulin release |
| ICs | V=-60, n=0, c=0.1, c_er=185, ADP=780, F6P=60, FBP=40, af=0, N6=218.017777, N5=24.539936, N1=14.71376, N2=0.612519, N3=0.0084499, N4=5.098857e-6, NF=0.003399, NR=0.50988575; c_md has no IC in the file (I used 0.1) | | |
| XPP numerics | cvode, tol 1e-9, atol 1e-12, dt 20 ms, total 1.8e6 ms | | |
| Glucose protocol in the file | G = G_bas + (G_max - G_bas)*pulse(t), G_bas = 3, G_max = 10 mM, tau = 900000 ms | | |

The file's comments say the authors changed the secretion parameters relative to Chen 2008: "bas_r3, r20 increased to give
more basal secretion; vmd (microdomain volume) increased slightly" `[SOURCED-CODE comment]`.

### 4.3 Bare-bones IOM 1.7 file differences ("1.7-B") `[SOURCED-CODE: IOM1.7_Fletcher_barebones.ode]`
v_GK = 0.005, G = 15 mM default, k_PFK = 0.05, v_PFK = 0.01, v_PDH = 0.005, K_CaPDH = 300, k_y = 20, r = 0.7, v_hyd = 6,
v_hyd,bas = 0.8, g_KCa = 50 pS, k_d = 0.3 uM (Hill 4), gbar_KATP = 27000 pS, v_PMCA = 0.042, K_PMCA = 0.1, v_SERCA = 0.125,
K_SERCA = 0.2, p_leak = 0.000075, sigma_er = 30, V_K = -75 fixed, plus I_soc (g_soc = 0). No secretion module.

### 4.4 Behaviour of my transcription of 1.7-S
Constant glucose, started from the file's ICs `[RUN: py_checks/iom17sec.py; averages over minutes 60-90]`:

| G (mM) | mean c (uM) | mean c_md (uM) | mean ATP/ADP | mean ISR (file units) | fraction of time V > -50 mV |
|---|---|---|---|---|---|
| 3 | 0.058 | 0.24 | 2.00 | 53 | 0 |
| 5 | 0.060 | 0.26 | 2.09 | 66 | 0 |
| 6 | 0.091 | 0.41 | 1.96 | 88 | 0.19 |
| 7 | 0.098 | 0.45 | 1.97 | 98 | 0.24 |
| 8 | 0.100 | 0.46 | 1.99 | 104 | 0.25 |
| 10 | 0.108 | 0.50 | 2.02 | 116 | 0.29 |
| 12 | 0.114 | 0.51 | 2.02 | 123 | 0.30 |
| 15 | 0.121 | 0.54 | 2.03 | 131 | 0.33 |
| 20 | 0.122 | 0.54 | 2.03 | 132 | 0.33 |

Step 3 -> 11 mM after 60 min at 3 mM `[RUN: py_checks/iom17_step.py]`: basal ISR 50; ISR in minute 2-3 after the step 132, then
~110, with later values 108-124 following the slow oscillation. Docked pool N6 rises from 282 to 328 over the hour.

Important consequence for the project `[RUN + ASSUMED]`: with this published parameter set the stimulated/basal secretion
ratio is only about 2.5 and the first-phase peak is small, because the file was tuned to study BASAL pulsatility (raised
r3_bas and r20). For a GSIS readout with a realistic dynamic range, either (a) use the original Chen 2008 values
(r3_bas = 0, r20 = 0.006, section 6) driven by c and c_md from the IOM, or (b) re-fit r3_bas, r20, v_md. This re-tuning is a
modelling choice that must be recorded in the parameter provenance.

---------------------------------------------------------------------------------------------------

## 5. Earlier members of the family (for reference and for alternative parameterisations)

### 5.1 DOM 1.0 - Bertram, Satin, Zhang, Smolen, Sherman 2004 `[SOURCED-CODE: DOM1.0_Bertram2004_glycophan.ode]`
```
dV/dt   = -(I_K + I_Ca + I_KCa + I_KATP)/Cm
dn/dt   = (n_inf - n)/tau_n
dCa/dt  = f_cyt*(J_mem + J_er),   J_mem = -(alpha*I_Ca + k_PMCA*Ca),  J_er = p_leak*(Ca_er - Ca) - k_SERCA*Ca
dCaer/dt= -f_er*sigma_V*J_er
dADP/dt = ( ATP - ADP*exp( (r + gamma)*(1 - Ca/r1) ) )/tau_a,   gamma = v_gamma*R_GPDH/(k_gamma + R_GPDH)
dG6P/dt = kappa*(R_GK - R_PFK),   F6P = 0.3*G6P
dFBP/dt = kappa*(R_PFK - 0.5*R_GPDH),   R_GPDH = 0.2*sqrt(FBP)
R_PFK   = Vmax*(lambda*SUM_top + w(1,1,1,0))/SUM_all      (section 2.4)
```
Parameters: Cm = 5300 fF, g_K = 2700 pS, g_Ca = 1000 pS, V_K = -75, V_Ca = 25 mV, tau_n = 20 ms, n_inf half -16 slope 5, m_inf half -20
slope 12, K_d = 0.5 uM (Hill 2), alpha = 4.5e-6, k_PMCA = 0.2, f_cyt = f_er = 0.01, p_leak = 0.0002, sigma_V = 31, k_SERCA = 0.4,
K1 = 30, K2 = 1, K3 = 50000, K4 = 1000, f_amp = 0.02, f_mt = 20, f_fbp = 0.2, f_bt = 20, f_atp = 20, A_tot = 3000, lambda = 0.06, Vmax = 2,
v_gamma = 2.2, k_gamma = 10, r = 1, r1 = 0.35 uM, tau_a = 300000 ms, kappa = 0.005.
Regime sets (R_GK, gbar_KATP pS, gbar_KCa pS): compound (0.2, 25000, 600); slow (0.2, 27000, 100); fast (0.4, 25000, 600);
subthreshold (0.2, 30000, 100); accordion (0.2, 23000, 600). The file notes that "kappa" was erroneously called lambda in the paper.
The site also lists an errata PDF for parameter errors in the paper (not opened).

### 5.2 Simplified mitochondria - Bertram, Pedersen, Luciani, Sherman 2006 `[SOURCED-CODE: Mito_Bertram2006_JTB.ode]`
Units: ADPm, NADHm in mM; c, c_m, ADP, FBP in uM; fluxes uM/ms.
```
J_GPDH = k_GPDH*sqrt(FBP)                                   k_GPDH = 0.0005
J_uni  = (p21*psi - p22)*c^2                                p21 = 0.01, p22 = 1.1
J_NaCa = p23*(c_m/c)*exp(p24*psi)                           p23 = 0.001, p24 = 0.016
J_PDH  = [p1/(p2 + NADHm/NADm)]*[c_m/(p3 + c_m)]*J_GPDH     p1 = 400, p2 = 1, p3 = 0.01 uM
J_Hleak= p17*psi + p18                                      p17 = 0.002, p18 = -0.03
J_O    = [p4*NADHm/(p5 + NADHm)]/(1 + exp((psi - p6)/p7))   p4 = 0.6, p5 = 0.1 mM, p6 = 177, p7 = 5 mV
J_Hres = [p8*NADHm/(p9 + NADHm)]/(1 + exp((psi - p10)/p11)) p8 = 7, p9 = 0.1, p10 = 177, p11 = 5
J_Hatp = [p12*p13/(p13 + ATPm)]/(1 + exp((p14 - psi)/p15))  p12 = 120, p13 = 10 mM, p14 = 190, p15 = 8.5
J_F1F0 = [p16*p13/(p13 + ATPm)]/(1 + exp((p14 - psi)/p15))  p16 = 35
J_ANT  = p19*[RATm/(RATm + p20)]*exp(0.5*FRT*psi)           p19 = 0.35, p20 = 2, RATm = ATPm/ADPm, FRT = 96480/(310.16*8315)
J_hyd  = (k_hyd*c + J_hyd,bas)*ATP                          k_hyd = 5e-5, J_hyd,bas = 5e-5; ATP = 2500 - ADP
dADPm/dt = gamma*(J_ANT - J_F1F0)      gamma = 0.001 (uM -> mM)
dc_m/dt  = -f_mito*(J_NaCa - J_uni)    f_mito = 0.01
dNADHm/dt= gamma*(J_PDH - J_O)
dpsi/dt  = (J_Hres - J_Hatp - J_ANT - J_Hleak - J_NaCa - 2*J_uni)/C_mito     C_mito = 1.8 uM/mV
dADP/dt  = -delta*J_ANT + J_hyd        delta = 0.07 (file comment: 3.9/53.2)
Totals: Am_tot = 15 mM, NADm_tot = 10 mM.
```

### 5.3 DOM 2.0 - Bertram et al. 2007 `[SOURCED-3P: DOM2.0_Bertram2007_BIOMD0000000376_export.ode; SBML auto-export, not run by me]`
5.1's electrical module + 5.2's mitochondria + glycolysis:
dG6P/dt = kappa*(J_GK - J_PFK), dFBP/dt = kappa*J_PFK - 0.5*J_GPDH, kappa = 0.001, J_GK = 0.4, VmaxPFK = 5, lambda = 0.06, K4 = 220
(K1 = 30, K2 = 1, K3 = 50000), AMP = 500 uM constant, ATP = 2500 - ADP; J_PDH uses (J_GPDH + J_GPDH,bas) with J_GPDH,bas = 0.0005;
J_Hatp = 3*J_F1F0; p21 = 0.04, p23 = 0.01; g_KCa = 300 pS, gbar_KATP = 16000 pS, k_PMCA = 0.1 with J_mem = -(alpha*I_Ca + k_PMCA*(c - 0.05));
dc/dt = f_cyt*(J_mem + J_er + delta*J_mito), delta = 3.9/53.2; ICs V = -60, G6P = 301, FBP = 2.16, NADHm = 0.4, psi = 164, c_m = 0.2,
ADPm = 11.1, ADP = 1137, c = 0.17, c_er = 345. Treat as secondary: confirm against the authors' BJ_07 files once the FSU host is reachable.

### 5.4 IOM 1.0 - McKenna et al. 2016 `[SOURCED-CODE: IOM1.0_McKenna2016_Fig3.ode]`
Units differ: nucleotides in mM (ATPc state; ADPc = 2.5 - ATPc), F6P/FBP in uM, time ms.
```
dV/dt   = -(I_Kv + I_CaV + I_KCa + I_KATP)/Cm
ds_Kv/dt= (s_Kv,inf - s_Kv)/tau_Kv                              tau_Kv = 111 ms
dc/dt   = f_c*(J_mem + J_er),   J_mem = -(I_CaV/(2F) + k_PMCA*c),  J_er = k_er,out*(c_er - c) - k_er,in*c
dc_er/dt= -f_er*(V_c/V_er)*J_er
dF6P/dt = (J_GK - J_PFK)/(1 + K_GPI),   K_GPI = 19/3
dFBP/dt = (J_PFK - 0.5*J_PDH)/(1 + K_LG),   K_LG = 0.25
dATPc/dt= J_ANT - J_hyd
J_PDH   = v_PDH/(1 + K_PDH,cam/c_m)*sqrt(FBP),   c_m = k_ca*c
ADPm    = K_ADPm*exp(-J_PDH/K_ADPm,PDH);  ATPm = 15 - ADPm
J_ANT   = (39/532)*v_ANT/(1 + K_ANT*ADPm/ATPm)*exp(FRT/2*psi_m)     (psi_m fixed at 164 mV)
J_hyd   = (k_hyd*c + k_hyd,bas)*ATPc
```
Parameters: J_GK = 9.45e-5; PFK-M v = 9e-4, K_FBP = 1, K_ATP = 2.5e-4; PFK-C v = 0.00144, K_FBP = 10, K_ATP = 1.13636e-4; k_PFK,bas = 0.06,
K_AMP = 0.03, K_F6P = 5e4, f's as in 2.4; AMP = 0.5; v_PDH = 3.7e-4, K_PDH,cam = 0.1, k_ca = 5; K_ADPm = 12.5, K_ADPm,PDH = 0.0047,
v_ANT = 7.245e-5, K_ANT = 2, FRT = 0.037; k_hyd = 2.34e-5, k_hyd,bas = 8.1e-6; Cm = 5300; f_c = 1/115; g_CaV = 180, half -20, slope 12;
F = 2e7/207; k_PMCA = 0.0414; V_c/V_er = 620/23; f_er = 0.01; k_er,out = 4.14e-5, k_er,in = 0.0828; g_Kv = 486, half -16, slope 5;
g_KCa = 18, K = 0.5, Hill 2; g_KATP = 2960 with MgADP = 165*ADPc, ADP3- = 135*ADPc, ATP4- = 50*ATPc.
(Conductance numbers are on a different scale from the other files because of the different flux conversion.)

### 5.5 IOM 1.5 - Marinelli et al. 2018 `[SOURCED-3P: IOM1.5_thirdparty_julia_*.jl; authors' JTB_18a.ode not obtained]`
8 states (V, n, c, c_er, c_m, ADP, F6P, FBP):
```
dc/dt   = f_ca*(J_mem - J_m - J_er);   J_m = k_uni*c - k_NaCa*(c_m - c);   dc_m/dt = f_ca*sigma_m*J_m
dADP/dt = ( ATP - exp( (1 + 2.2*J_PDH/(J_PDH + 0.05))*(1 - c/0.35) )*ADP )/tau_a
dF6P/dt = 0.3*(J_GK - J_PFK);  dFBP/dt = J_PFK - J_PDH/2;  J_PDH = v_PDH*[c_m/(c_m + K_CaPDH)]*sqrt(FBP)
```
Values in that code: g_Ca 1000, g_KCa 50, g_K 2700, gbar_KATP 25000 pS, k_d 0.5 (Hill 2), k_PMCA 0.2, k_SERCA 0.4, p_leak 2e-4,
k_uni 0.4, k_NaCa 0.001, sigma_m 100, sigma_er 31, J_GK 0.001, k_PFK 0.06, v_PFK 0.01, tau_a 300000, K_CaPDH 200, v_PDH 0.009.
The form matches my memory of the 2018 paper `[RECALLED: Marinelli, Vo, Gerardo-Giorda, Bertram 2018 J Theor Biol 454:310]`, but verify against JTB_18a.ode.

### 5.6 Phantom bursting model - Bertram & Sherman 2004 `[SOURCED-CODE: PBM_BertramSherman2004_as_in_Marinelli2022.ode]`
A 5-variable model with glucose as an explicit parameter; a good reduced fast model.
```
dV/dt   = -(I_Ca + I_KCa + I_KATP + I_K)/Cm
dn/dt   = (n_inf - n)/tau_n
dc/dt   = f_ca*(J_er + J_mem);   J_mem = -(alpha*I_Ca + k_PMCA*c);   J_er = p_leak*(c_er - c) - k_SERCA*c
dc_er/dt= -f_ca*sigma_er*J_er
da/dt   = (a_inf(c) - a)/tau_a;   a_inf = 1/(1 + exp((r - c)/s_a));   r = (G - p_r)/k_r      (G in mM)
I_KATP  = Dz*gbar_KATP*a*(V - V_K);   I_KCa = g_KCa*c^5/(k_d^5 + c^5)*(V - V_K)
```
g_Ca = 1200, g_K = 3000, g_KCa = 10, gbar_KATP = 500 pS; V_Ca = 25, V_K = -75; v_m = -20, s_m = 12, v_n = -16, s_n = 5, tau_n = 16 ms;
k_d = 0.3 uM; p_r = 1.75, k_r = 58, s_a = 0.1, tau_a = 300000 ms; alpha = 4.5e-6, k_PMCA = 0.2, k_SERCA = 0.4, p_leak = 5e-4;
Cm = 5300, f_ca = 0.01, sigma_er = 5; G = 11; ICs V = -66, n = 0, c = 0.1, a = 0.52, c_er = 110.
(The 2004 figure-13 file uses fixed r = 0.14, g_KCa = 100, and includes the IP3R term of section 2.5.)

---------------------------------------------------------------------------------------------------

## 6. Simple reduced electrical models

### 6.1 Chay-Keizer 1983 `[SOURCED-CODE: ChayKeizer1983_ck.ode]`
Units: conductances mS/cm^2, Ca uM, V mV, t ms.
```
Cm dV/dt = I_app + 2*g_Ca*m^3*h*(V_Ca - V) + g_K*n^4*(V_K - V) + g_KCa*Ca/(Ca + K_diss)*(V_K - V) + g_L*(V_L - V)
dm/dt = phi*(alpha_m*(1 - m) - beta_m*m)   (same for h, n);   phi = 3^((T - 6.3)/10), T = 20
dCa/dt = f*( 3/(r*F)*g_Ca*m^3*h*(V_Ca - V) - k_Ca*Ca )
alpha_m = -0.1*((V + V')-25)/(exp(-((V + V')-25)/10) - 1);  beta_m = 4*exp(-(V + V')/18)
alpha_h = 0.07*exp(-(V + V')/20);                          beta_h = 1/(exp(-((V + V')-30)/10) + 1)
alpha_n = -0.01*((V + V*)-10)/(exp(-((V + V*)-10)/10) - 1); beta_n = 0.125*exp(-(V + V*)/80)
```
Cm = 1, g_Ca = 6.5, g_K = 12, g_L = 0.04, g_KCa = 0.09; V_Ca = 100, V_K = -75, V_L = -40; V' = 50, V* = 30; r = 8.9e-4 cm, f = 0.004,
F = 96487, K_diss = 1 uM, k_Ca = 0.04 /ms. ICs V = -54.774, Ca = 0.10749, m = 0.027532, h = 0.086321, n = 0.00044035.
In this model glucose acts through k_Ca (Ca removal rate) `[RECALLED: Chay & Keizer 1983]`.

### 6.2 Sherman-Rinzel-Keizer 1988 `[SOURCED-CODE: ShermanRinzelKeizer1988_srk.ode]`
```
C dV/dt = -I_Ca(V) + g_K*n*(V_K - V) + gbar_KCa*Ca/(K_d + Ca)*(V_K - V)
dn/dt   = lambda*(n_inf(V) - n)/tau_n(V),  tau_n = c/(exp((V - Vbar)/a) + exp((Vbar - V)/b))
dCa/dt  = f*( -alpha*I_Ca(V) - k_Ca*Ca )
I_Ca = g_Ca*m_inf(V)*h_inf(V)*(V - V_Ca);  m_inf = 1/(1 + exp((V_m - V)/s_m));  h_inf = 1/(1 + exp((V - V_h)/s_h));  n_inf = 1/(1 + exp((V_n - V)/s_n))
```
gbar_KCa = 30000 pS, g_K = 2500, g_Ca = 1400, C = 5309.3 fF, lambda = 1.6, V_Ca = 110, V_K = -75, Vbar = -75, V_n = -15, s_n = 5.6,
V_m = 4, s_m = 14, V_h = -10, s_h = 10, a = 65, b = 20, c = 60 ms, f = 0.001, alpha = 4.506e-6, k_Ca = 0.03 /ms, K_d = 100 uM. ICs V = -65, n = 0.001, Ca = 0.5.

### 6.3 s-model (Sherman & Rinzel 1992) `[SOURCED-CODE: ShermanRinzel1992_smodel_burst.ode]`
```
tau dV/dt = g_Ca*m_inf(V)*(V_Ca - V) + g_K*n*(V_K - V) + g_s*s*(V_K - V)        (tau = tau_n = 20 ms; conductances dimensionless)
tau_n dn/dt = lambda*(n_inf(V) - n);     tau_s ds/dt = s_inf(V) - s
x_inf(V) = 1/(1 + exp((V_x - V)/s_x))
```
V_Ca = 25, V_K = -75; g_K = 10, g_Ca = 3.6, g_s = 4; V_n = -16, s_n = 5.6; V_m = -20, s_m = 12; V_s = -40, s_s = 10; lambda = 0.9; tau_s = 20000 ms.
ICs V = -60, n = 0.001, s = 0.18. Glucose is not explicit; g_s or V_s shifts are used as proxies `[ASSUMED]`.

### 6.4 Keizer-Magnus-type ADP feedback `[SOURCED-CODE: KeizerMagnus1989_km.ode, "adapted from" the 1989 paper]`
```
dd/dt = k_a*( (tot - d) - d*exp( r*(1 - c/r1) ) )          d = ADP fraction, tot = 1
g_KATP = gbar_KATP*(1 + d/k_one)/(1 + d/k_one + (tot - d)/k_two)
```
k_one = 0.45, k_two = 0.012, k_a = 5e-5 /ms, r = 0.9, r1 = 0.35 uM, gbar_KATP = 6000 pS; with g_Ca = 1000, g_K = 2700, Cm = 5300, alpha = 4.5e-6,
k_c = 0.15, f = 0.01. Here glucose enters through r (ATP production drive). This is the simplest explicit "metabolism -> K(ATP)" closure.

---------------------------------------------------------------------------------------------------

## 7. Human beta-cell electrophysiology (Pedersen 2010; Riz, Braun, Pedersen 2014)

Sources: `[SOURCED-CODE: Riz2014_human_PLoSCompBiol_Fig1.ode]` and `[SOURCED-TEXT: Riz2014]` (Table 1 and Eqs. 13-47). The Riz model is the
Pedersen 2010 model plus SK channels, a submembrane Ca compartment and (for slow patterns) a glycolytic oscillator. Pedersen 2010 itself was not opened.

Units: V mV, t ms, currents pA/pF, conductances nS/pF, Ca uM, Cm = 10 pF.

### 7.1 Equations
```
dV/dt = -( I_SK + I_BK + I_Kv + I_HERG + I_Na + I_CaL + I_CaPQ + I_CaT + I_KATP + I_leak + I_GABAR )
dx/dt = (x_inf(V) - x)/tau_x      for x in {m_Kv, m_BK, h_Na, h_CaL, h_CaT, m_HERG, h_HERG}
x_inf(V) = 1/(1 + exp((V - V_x)/n_x))            (n_x < 0 for activation, > 0 for inactivation)
h_CaL,inf = max(0, min(1, 1 + m_CaL,inf(V)*(V - V_Ca)/57 mV))        (Ca-dependent inactivation surrogate)
tau_mKv = tau_mKv0 + 10*exp((-20 - V)/6) ms  for V >= -26.6 mV;  tau_mKv0 + 30 ms otherwise

I_SK   = g_SK * Ca_m^n/(K_SK^n + Ca_m^n) * (V - V_K)
I_BK   = gbar_BK * m_BK * (-I_Ca(V) + B_BK) * (V - V_K),   I_Ca = I_CaL + I_CaPQ + I_CaT
I_Kv   = g_Kv * m_Kv * (V - V_K)
I_HERG = g_HERG * m_HERG * h_HERG * (V - V_K)
I_Na   = g_Na * m_Na,inf(V) * h_Na * (V - V_Na)
I_CaL  = g_CaL * m_CaL,inf(V) * h_CaL * (V - V_Ca)
I_CaPQ = g_CaPQ * m_CaPQ,inf(V) * (V - V_Ca)
I_CaT  = g_CaT * m_CaT,inf(V) * h_CaT * (V - V_Ca)
I_KATP = g_KATP*(V - V_K);   I_leak = g_leak*(V - V_leak);   I_GABAR = g_GABAR*(V - V_Cl)

dCa_m/dt = f*( alpha*Cm*(-I_CaL - I_CaPQ - I_CaT)/Vol_m - (Vol_c/Vol_m)*[ B*(Ca_m - Ca_c) + J_PMCA + J_NCX ] )
dCa_c/dt = f*( B*(Ca_m - Ca_c) - J_SERCA + J_leak )
J_SERCA = J_SERCA,max*Ca_c^2/(K_SERCA^2 + Ca_c^2);  J_PMCA = J_PMCA,max*Ca_m/(K_PMCA + Ca_m);  J_NCX = J_NCX,0*Ca_m
```

### 7.2 Parameters (Riz 2014 Table 1; signs taken from the XPP file)
| Parameter | Value | Parameter | Value |
|---|---|---|---|
| V_K | -75 mV | V_Na | 70 mV |
| V_Ca | 65 mV | V_Cl | -40 mV |
| g_SK | 0.1 nS/pF | K_SK, n | 0.57 uM, 5.2 |
| gbar_BK | 0.020 nS/pA | tau_mBK | 2 ms |
| V_mBK, n_mBK | 0, -10 mV | B_BK | 20 pA/pF |
| g_Kv | 1.000 nS/pF | tau_mKv0 | 2 ms |
| V_mKv, n_mKv | 0, -10 mV | | |
| g_HERG | 0 (Pedersen 2010 used 0.2 nS/pF, per Table 1 footnote) | tau_mHERG, tau_hHERG | 100, 50 ms |
| V_mHERG, n_mHERG | -30, -10 mV | V_hHERG, n_hHERG | -42, 17.5 mV |
| g_Na | 0.400 nS/pF | tau_hNa | 2 ms |
| V_mNa, n_mNa | -18, -5 mV | V_hNa, n_hNa | -42, 6 mV |
| g_CaL | 0.140 nS/pF | tau_hCaL | 20 ms |
| V_mCaL, n_mCaL | -25, -6 mV | | |
| g_CaPQ | 0.170 nS/pF | V_mCaPQ, n_mCaPQ | -10, -6 mV |
| g_CaT | 0.050 nS/pF | tau_hCaT | 7 ms |
| V_mCaT, n_mCaT | -40, -4 mV | V_hCaT, n_hCaT | -64, 8 mV |
| g_KATP | 0.010 nS/pF | g_GABAR | 0 (0.02 / 0.10 nS/pF for 10 / 100 uM GABA) |
| g_leak | 0.015 nS/pF | V_leak | -30 mV |
| J_SERCA,max | 0.060 uM/ms | K_SERCA | 0.27 uM |
| J_PMCA,max | 0.021 uM/ms | K_PMCA | 0.50 uM |
| J_leak | 0.00094 uM/ms | J_NCX,0 | 0.01867 1/ms |
| f | 0.01 | B | 0.1 1/ms |
| Vol_c | 1.15e-12 L | Vol_m | 0.1e-12 L |
| alpha | 5.18e-15 umol/(pA ms) | Cm | 10 pF |
| ICs | V = -63, m_Kv = 0.02, m_BK = 0.002, h_Na = 0.97, h_CaL = 0.98, h_CaT = 0.52, m_HERG = 0.1, h_HERG = 0.7, Ca_m = 0.30, Ca_c = 0.17 | XPP numerics | cvode, tol 1e-10, dt 0.01 ms, total 3000 ms |

Variants reported in the figure legends `[SOURCED-TEXT: Riz2014]`: bursting with g_SK = 0.03, g_Kv = 0.25 nS/pF, n_mCaPQ = -10 mV;
K(ATP) variants 0.0175, 0.021, 0.016, 0.002 nS/pF; TTX figure g_Na = 0.7, tau_hNa = 3 ms, g_Kv = 0.25, g_SK = 0.023, g_leak = 0.012;
stochastic K(ATP) factor (1 + 0.2*white noise).

### 7.3 Glycolytic extension for slow patterns (taken by Riz et al. "without modification from reference [11]") `[SOURCED-TEXT: Riz2014 Eqs. 35-47]`
Reference [11] is the Westermark-Lansner glycolysis model `[RECALLED: Westermark & Lansner 2003 Biophys J 85:126]`.
```
d(G6P.F6P)/dt = V_GK - V_PFK;   d(FBP)/dt = V_PFK - V_FBA;   d(DHAP.G3P)/dt = 2*V_FBA - V_GAPDH
da/dt = V_GAPDH - k_A*a;        g_KATP = ghat_KATP/(1 + a)
V_GK   = V_GK,max * G^h_GK/(K_GK^h_GK + G^h_GK)
V_PFK  = V_PFK,max * (F6P/K_PFK)^h / [ (F6P/K_PFK)^h + (1 + (FBP/X_PFK)^h_X)/(1 + alpha_G^h*(FBP/X_PFK)^h_X) ],
         h = h(FBP) = h_PFK - (h_PFK - h_act)*FBP/(K_FBA + FBP)
V_FBA  = V_FBA,max*( FBP/K_FBA - G3P*DHAP/(P_FBA*Q_FBA*K_FBA) ) / ( 1 + FBP/K_FBA + DHAP/Q_FBA + G3P*DHAP/(P_FBA*Q_FBA) )
V_GAPDH= V_GAPDH,max*G3P/(K_GAPDH + G3P)
F6P = (G6P.F6P)*K_GPI/(1 + K_GPI);  G3P = (DHAP.G3P)*K_TPI/(1 + K_TPI);  DHAP = (DHAP.G3P) - G3P
```
The V_PFK expression was garbled by text extraction; the form above is my reconstruction from the fragments and must be checked against the PLoS PDF.
Parameters (mM, ms): V_GK,max = 5.56e-5 mM/ms, K_GK = 8 mM, h_GK = 1.7, G = 10 mM; V_PFK,max = 5.56e-4, K_PFK = 4.0 mM, h_PFK = 2.5, h_act = 1,
X_PFK = 0.01 mM, h_X = 2.5, alpha_G = 5.0; V_FBA,max = 1.39e-4, K_FBA = 0.005 mM, P_FBA = 0.5 mM, Q_FBA = 0.275 mM; V_GAPDH,max = 1.39e-3,
K_GAPDH = 0.005 mM; K_GPI = 0.3, K_TPI = 0.045455; k_A = 1e-4 /ms; ghat_KATP = 0.050 nS/pF.

### 7.4 Human versus mouse - what matters for the gene layer
| Feature | Mouse-type models (IOM) | Human (Riz/Pedersen) | Provenance |
|---|---|---|---|
| Voltage-gated Na+ current | absent from the model | present, g_Na = 0.4 nS/pF, contributes to action-potential upstroke; TTX reduces spike amplitude | `[SOURCED-TEXT: Riz2014]` |
| Ca2+ channel types | single lumped I_Ca (L-type dominated; R-type is represented in Chen 2008 as I_R = 0.25*I_L) | T-type (g = 0.05), L-type (0.14), P/Q-type (0.17) separately | `[SOURCED-CODE: Riz ode; Chen2008]` |
| Repolarising K+ | delayed rectifier + K(Ca) | Kv + BK (Ca-current-coupled) + SK + optional HERG | `[SOURCED-CODE]` |
| HERG (KCNH2) | none | g_HERG = 0.2 nS/pF in Pedersen 2010, set to 0 in Riz 2014 to test SK substitution | `[SOURCED-TEXT: Riz2014 Table 1 footnote]` |
| K(ATP) | ~1% open of 20-27 nS in spiking range | g_KATP ~0.010 nS/pF x 10 pF = 0.1 nS total | `[SOURCED-CODE]`; "human K(ATP) current ~10% of mouse" `[SEARCH: pmc.ncbi.nlm.nih.gov/articles/PMC5890885 summary, truncated]` |
| Electrical pattern | slow/compound bursting, minutes | mostly spiking or rapid bursting; slow patterns need the glycolytic add-on | `[SOURCED-TEXT: Riz2014]` |
| Cell size | Cm 5.3 pF | Cm 10 pF, radius ~13 um, cell volume 1.15 pL | `[SOURCED-TEXT: Riz2014]` |
| Glucose transporter | GLUT2 (Slc2a2), Km ~15-17 mM | GLUT1 (SLC2A1) predominant, Km ~6 mM (3 mM for 3-O-methylglucose in De Vos 1995); GLUT3 also named | `[SEARCH: pmc.ncbi.nlm.nih.gov/articles/PMC11262048; jci.org/articles/view/118308; link.springer.com/article/10.1007/s00424-020-02383-4]` |
| Glucose threshold | ~5-7 mM | lower (~3-4 mM) | `[RECALLED: Rorsman & Ashcroft 2018 Physiol Rev 98:117]` |

---------------------------------------------------------------------------------------------------

## 8. Insulin granule exocytosis and upstream metabolism

### 8.1 Chen, Wang, Sherman 2008 - original parameterisation `[SOURCED-CODE: Chen2008_*.ode]`
Units: time min in the file via ts = 60 (all rates below are per SECOND), Ca uM, V mV, conductance pS, current fA.
```
V clamped: V = V_rest + (V_burst - V_rest)*step(t)                      V_rest = -70, V_burst = -20 mV
m_inf = 1/(1 + exp((V_m - V)/s_m));  I_L = g_L*m_inf*(V - V_Ca);  I_R = 0.25*I_L
J_L = alpha*I_L/v_md;  J_R = alpha*I_R/v_cell
J_SERCA = J_SERCA,max*Ci^2/(K_SERCA^2 + Ci^2);  J_PMCA = J_PMCA,max*Ci/(K_PMCA + Ci);  J_NCX = J_NCX0*(Ci - 0.25);  L = J_SERCA + J_PMCA + J_NCX + J_leak
dC_md/dt = -f_md*J_L - f_md*B*(C_md - Ci)
dCi/dt   = -f_i*J_R + f_v*f_i*B*(C_md - Ci) - f_i*L
r2 = r20*Ci/(Ci + K_p2);    r3 = GlucFact*r30*Ci/(Ci + K_p)
pool equations: exactly as in section 4.1 (N1..N6, NF, NR) plus dSE/dt = u3*NR (cumulative secretion)
```
| Parameter | Value | Parameter | Value |
|---|---|---|---|
| g_L | 250 pS | V_m, s_m, V_Ca | -20, 5, 25 mV |
| alpha | 5.18e-15 umol/(s fA) | v_md, v_cell | 4.2e-15, 1.15e-12 L |
| f_md, f_i | 0.01, 0.01 | B | 200 1/s |
| f_v | 0.00365 (= v_md/v_cell) | | |
| J_SERCA,max, K_SERCA | 41.0 uM/s, 0.27 uM | J_PMCA,max, K_PMCA | 21.0 uM/s, 0.5 uM |
| J_leak | -0.94 uM/s | J_NCX0 | 18.67 1/s |
| k1 (Ca binding on) | 20 uM^-1 s^-1 | k_m1 | 100 1/s |
| r1, r_m1 | 0.6, 1 1/s (note: `steps.ode` has r10 = 0.06, the other six files 0.6) | r20, r_m2 | 0.006, 0.001 1/s |
| r30, r_m3 | 1.205 granules/s, 0.0001 1/s | K_p, K_p2 | 2.3, 2.3 uM |
| u1, u2, u3 | 2000, 3, 0.02 1/s | GlucFact | 1 at rest; 1.2 for "3 G" in henquin-pools; G_burst = 3 in steps/phitwo |
| ICs | C_md = 0.0674, Ci = 0.06274, N1 = 14.71376, N2 = 0.612519, N3 = 0.0084499, N4 = 5.098857e-6, N5 = 24.539936, N6 = 218.017777, NF = 0.003399, NR = 0.50988575 | | |

Outputs in the files: docked = N6 + N5 + N1; primed = N5 + N1; fusion rate JF = u1*N4; capacitance rate = u1*N4*3.5 fF per granule;
measured secretion = 4.5*(SE(t) - SE(t - 2 min)), where the comment explains 4.5 as "9 fg/granule * 1000 cells/islet" halved for a
2-minute sample, "derived from Rorsman and Renstrom" `[SOURCED-CODE comment]`.
Mechanistic content `[SOURCED-CODE readme + file structure]`: first phase = emptying of the primed/microdomain pools (N1, N5);
second phase = resupply r3; the amplifying pathway is tested by multiplying one of r1, r2, r3, u1, u2, u3 by a glucose factor
(`steps.ode`: stepr1..stepu3); `phitwo.ode` puts the glucose factor on r3 (resupply) to obtain a rising second phase; R-type
knockout is `cav-ko.ode`. The paper title states the purpose: identifying the targets of the amplifying pathway.

### 8.2 Pedersen & Sherman 2009 - newcomer granules / highly Ca-sensitive pool `[SOURCED-CODE: PedersenSherman2009_hcsp_PNAS09.ode]`
Pool chain: `-> NA -> ND -> N6 -> N5 -> N1 -> NF -> NR ->` with direct fusion from ND (the HCSP) at cytosolic Ca.
```
dNA/dt = ra - r_ma*NA - r_d*NA + r_md*ND                     ra = GlucFact*ra0*Ci/(Ci + K_p)
dND/dt = r_d*NA - r_md*ND - r3*ND + r_m3*N6 - fusion*ND      fusion = F_max*Ci^4/(K_f^4 + Ci^4)   (HCSP, cytosolic Ca)
dN6/dt = r3*ND + r_m2*N5 - (r_m3 + r2)*N6 - fff6*N6
dN5/dt = r_m1*N1 - (r1 + r_m2)*N5 + r2*N6 - fff5*N5
dN1/dt = r1*N5 - r_m1*N1 - fff*N1                            fff = fff_max*C_md^4/(K_fff^4 + C_md^4)   (microdomain Ca)
dNF/dt = fff*N1 - u2*NF;  dNR/dt = u2*NF - u3*NR;  dNFH/dt = fusion*ND - u2*NFH;  dNRH/dt = u2*NFH - u3*NRH
```
Parameters: r1 = 0.005, r_m1 = 0.025, r20 = 0.00015, r_m2 = 0.001, r30 = 0.002 (r3 = r30 constant in the islet protocol), r_m3 = 0.00007,
u2 = 3, u3 = 0.02, ra0 = 0.224, r_ma = 0.0002, K_p = K_p2 = 0.01 uM, r_d = 0.002, r_md = 0.16; F_max = 30 /s, K_f = 2.5 uM, n = 4;
fff_max = 30 /s, K_fff = 22 uM, n = 4; microdomain: v_md = 0.00385e-15 L (comment: radius 20 nm, 115 domains), B = 17250 /s
(comment: f_md*3*230 um^2/s / (0.02 um)^2), g_L = g_R = 150 pS. ICs: N1 = 7.69, N5 = 38.45, N6 = 297.17, NA = 964.8, ND = 12.06.
Compared with Chen 2008, the three sequential Ca-binding steps are replaced by a Hill function of microdomain Ca.

### 8.3 Grodsky 1972 threshold-distribution ("packet") model
What was confirmed this session `[SEARCH: jci.org/articles/view/107011; doi.org/10.1172/JCI107011]`: Grodsky GM, J Clin Invest 51(8):2047-2059,
1972; labile insulin is stored in non-homogeneous packets whose glucose thresholds follow a bell-shaped distribution; a packet releases
quickly once glucose reaches its threshold; total early release is a sigmoidal function of glucose and its derivative gives the (skewed)
bell-shaped threshold density; it extended an earlier two-compartment model and reproduces staircase, step and ramp protocols.
The equations were NOT seen. From memory `[RECALLED: Grodsky 1972; reformulated in Pedersen, Corradin, Toffolo, Cobelli 2008 Phil Trans R Soc A 366:3525]`, low confidence on exact form:
```
xi(theta, t) = amount of labile insulin in packets with threshold theta
d xi(theta,t)/dt = -m*H(G(t) - theta)*xi(theta,t) + gamma(theta)*P(G,t) - k*xi(theta,t) + k'*(redistribution term)
SR(t) = m * INTEGRAL_0^G(t) xi(theta,t) d theta
dP/dt = alpha_P*( P_inf(G) - P )            (slow "provision"/potentiation signal that sets refilling and so the second phase)
```
Use for the project `[ASSUMED]`: do not implement packets inside a cell. Represent the same phenomenon as cell-to-cell heterogeneity of
activation thresholds (sample gbar_KATP or K_GK across cells in the population layer); a staircase response then follows from recruitment.

### 8.4 Biphasic secretion - how the pieces map
- First phase (about 5-10 min in islets) = discharge of N1 + N5 (primed pools, ~40 granules at rest in the Chen ICs) once c_md rises.
- Second phase = rate-limited by r3 (resupply) and r2 (priming), amplified by glucose metabolism (GlucFact in Chen; `af` in 1.7-S).
- Granule numbers `[RECALLED: Rorsman & Renstrom 2003 Diabetologia 46:1029; Olofsson et al. 2002]`: ~10,000 granules per mouse beta cell,
  ~600 docked, RRP ~50-100; Chen's docked total (N6 + N5 + N1 ~ 257) and my run's N6 ~ 280-330 are the model's own numbers `[SOURCED-CODE / RUN]`.

### 8.5 Glucose transport and glucokinase
| Quantity | Value | Provenance |
|---|---|---|
| Glucokinase S0.5 | ~7-8 mM (7.5-7.6 mM for recombinant wild type in two tables) | `[SEARCH: pmc.ncbi.nlm.nih.gov/articles/PMC4088975; PMC2950051; PMC6626954 table; PMC2279319 table]` |
| Glucokinase Hill coefficient | ~1.7 (1.4-1.65 in some recombinant preparations) | same |
| Glucokinase kcat | preparation dependent: 20.9 /s (GST fusion) to ~48 /s | same |
| Value used in the IOM 1.7 files | K_GK = 8 mM, n = 1.7 | `[SOURCED-CODE]` |
| Value used in the human Riz model | K_GK = 8 mM, h = 1.7 | `[SOURCED-TEXT: Riz2014]` |
| Value used in IOM 2.0 | K_GK = 19 mM, n = 2 (a fitted flux function, not the enzyme S0.5) | `[SOURCED-CODE]` |
| GLUT2 Km (rodent islets) | ~15-17 mM | `[SEARCH: PMC11262048 summary]` |
| GLUT1 Km (human islets) | ~6 mM | `[SEARCH: PMC11262048 summary]` |
| Human beta-cell 3-O-methylglucose uptake | Km 3 mM, Vmax 3 mmol/min per litre | `[SEARCH: jci.org/articles/view/118308, De Vos et al. 1995]` |

None of the Bertram/Sherman files contains a transport step: extracellular glucose enters J_GK directly, which assumes transport is not
rate-limiting. To make SLC2A2/SLC2A1 mappable, add an intracellular-glucose state `[ASSUMED]`:
```
dG_i/dt = V_glut*( G_e/(K_glut + G_e) - G_i/(K_glut + G_i) ) - J_GK(G_i)         (symmetric facilitated carrier)
```
with K_glut = 17 mM (mouse GLUT2) or 6 mM (human GLUT1) from the table and V_glut chosen so that transport capacity is >= ~50-100x
the glucokinase flux in the wild type `[RECALLED: transport capacity far exceeds phosphorylation in rodent beta cells, Matschinsky]`. With that
choice heterozygous loss has little effect and only near-complete loss lowers G_i - which should be stated as the model's prediction, not as data.

### 8.6 ATP/ADP ratio - model versus measurement
- Model: IOM 2.0 mean ATP/ADP 1.2 -> 1.4-1.5 from 2 to >= 5 mM glucose; IOM 1.7-S about 1.9-2.1 `[RUN]`. These are effective variables tuned to drive the Magnus-Keizer K(ATP) formula.
- Measurement `[RECALLED: Detimary, Jonas, Henquin 1996 Endocrinology 137:4671 and related work]`: whole-islet ATP/ADP rises from roughly 2-4 at low glucose
  to roughly 8-12 at high glucose, largely through a fall in ADP; free cytosolic ADP is far below total ADP. Not verified this session.
- Consequence `[ASSUMED]`: gene effects on metabolism should be expressed as relative changes of model fluxes (v_GK, v_PDH, p4, p16 ...), and the
  model's ATP/ADP should not be compared numerically with assay values without a calibration map.

### 8.7 cAMP / incretin module `[SOURCED-CODE: Peercy2015_cAMP_Fig5B.ode]`
```
v_AC  = vbar_AC*( alpha_AC + beta_AC*c^3/(c^3 + K_AC,Ca^3) ) / (1 + AMP/K_AC,AMP)
v_PDE = vbar_PDE*( alpha_PDE + beta_PDE*c^3/(c^3 + K_PDE,Ca^3) ) * cAMP/(cAMP + K_PDE,cAMP)
d cAMP/dt = v_AC*( (1 - fixATP)*2*ATP/(ATP + K_AC,ATP) + fixATP ) - v_PDE
```
vbar_AC = 0.0006 uM/ms, alpha_AC = 0.5, beta_AC = 3.0, K_AC,Ca = 0.05 uM, K_AC,AMP = 200, K_AC,ATP = 1400 uM; vbar_PDE = 0.0024 uM/ms,
alpha_PDE = 0.4, beta_PDE = 1.2, K_PDE,Ca = 0.1 uM, K_PDE,cAMP = 3 uM; file says "reduced from Yu et al.".
Coupling to secretion is not in that file. Proposed `[ASSUMED]`: incretin receptor activity multiplies vbar_AC by (1 + k_inc*[GLP-1 or GIP occupancy]); cAMP then
multiplies r2 and r3 (PKA/Epac2 effects on priming and resupply) and optionally u1, by (1 + a_cAMP*cAMP/(K + cAMP)). Ha & Sherman 2020 list an
"impaired incretin signaling" scenario acting on their secretion amplification `[SOURCED-CODE readme: FIGS15.set description]`.

---------------------------------------------------------------------------------------------------

## 9. Parameter -> gene mapping for the fast layer

Columns: model parameter; gene(s); direction for loss of function (LoF); suggested dosage rule; evidence tag for the BIOLOGY (the mapping itself is always `[ASSUMED]`).
Default dosage rule `[ASSUMED]`: parameter multiplier = 1 - d*(1 - a), with d = 0.5 (heterozygous) or 1 (homozygous) and a = residual
activity of the variant allele (0 for null, 0.3-0.8 for hypomorphs). Dominant-negative channel subunits (tetramers) need a different rule:
functional fraction = (fraction of wild-type subunits)^4 for a pure dominant negative.

| Parameter (model) | Gene(s) | LoF effect on parameter | Expected fast-layer phenotype | Biology evidence |
|---|---|---|---|---|
| v_GK, K_GK, n_GK (IOM 1.7; V_GK,max, K_GK in Riz) | GCK | v_GK down (het ~0.5x) and/or K_GK up | right-shifted glucose threshold, lower mean Ca and ISR at a given G; GoF -> left shift (hyperinsulinism) | S0.5 and Hill `[SEARCH, 8.5]`; GCK-MODY and GCK hyperinsulinism `[RECALLED]`; "relative activity index" concept exists `[SEARCH: PMC6626954 table]` |
| V_glut, K_glut (added transport step, 8.5) | SLC2A2 (mouse-dominant), SLC2A1/SLC2A3 (human) | V_glut down | no effect until transport becomes limiting | human GLUT1 predominance `[SEARCH]`; GLUT2 mutations cause transient neonatal diabetes in a minority of carriers `[SEARCH: PMC11262048 summary]`; Fanconi-Bickel `[RECALLED]` |
| gbar_KATP (IOM); g_KATP / ghat_KATP (Riz) | KCNJ11 (Kir6.2), ABCC8 (SUR1) | channel-number LoF: gbar down -> depolarised at low G (hyperinsulinism) | loss of glucose dependence, high basal Ca; chronic Ca load to pass to the slow layer | congenital hyperinsulinism `[RECALLED]` |
| k_tt (ATP inhibition constant), k_dd, k_td (MgADP activation) | KCNJ11, ABCC8 | "GoF" neonatal-diabetes/MODY variants: k_tt up (less ATP inhibition) and/or stronger MgADP activation (k_dd down) | hyperpolarised, no Ca rise, secretory failure although metabolism is intact | Q52R: ATP IC50 6.6 uM (WT) -> ~21 uM (heterozygous mix) -> ~83 uM (homomeric) `[SEARCH: mirror of Proks et al. 2004 PNAS, pubmed 15583126]`; R201 mutations milder than Q52R/V59 `[SEARCH: PMC536014 / PMC4901145 summaries]`; E23K: very small loss of ATP inhibition, unproven `[SEARCH]` |
| g_Ca (IOM); g_CaL (Riz); g_L in Chen (microdomain Ca for exocytosis) | CACNA1C, CACNA1D (L-type), CACNB2, CACNA2D1 | g down | lower c_md and Ca influx; first phase most affected | L-type as main exocytotic channel in mouse `[RECALLED: Schulla et al. 2003 EMBO J 22:3844]` |
| g_CaPQ (Riz) | CACNA1A | g down | human spike-height/exocytosis reduction | human P/Q coupling `[RECALLED: Braun et al. 2008 Diabetes 57:1618]`; conductance value `[SOURCED-TEXT]` |
| g_CaT (Riz) | CACNA1H (CACNA1G) | g down | higher threshold for spike initiation | `[SOURCED-TEXT: Riz2014]` for the model role |
| I_R = 0.25*I_L (Chen) | CACNA1E | factor down | second-phase reduction (`cav-ko.ode` is the R-type knockout simulation) | `[SOURCED-CODE readme]`; `[RECALLED: Jing et al. 2005 J Clin Invest 115:146]` |
| g_Na, V_hNa (Riz) | SCN3A, SCN8A, SCN9A, SCN1B | g down | lower spike amplitude; depends on resting potential | `[SOURCED-TEXT: Riz2014]` |
| g_K (IOM); g_Kv (Riz) | KCNB1 (Kv2.1), KCNB2 | g down | broader spikes, more Ca per spike, more secretion | `[RECALLED: Jacobson et al. 2007 Cell Metab 6:229]` |
| g_HERG (Riz) | KCNH2 | g down | less repolarising reserve, more firing; long-QT-2 carriers reported with higher insulin responses | conductance and default `[SOURCED-TEXT]`; clinical observation `[RECALLED: Hyltén-Cavallius et al. 2017 Circulation 135:1705]` - not confirmed this session |
| extra slow K conductance (add `g_KCNQ1*(V - V_K)` with slow gate) | KCNQ1 (with KCNE2) | uncertain | uncertain: the T2D risk locus is imprinted and may act through neighbouring CDKN1C on beta-cell MASS rather than through the channel | "KCNQ1 expressed in human beta cells but uncertain role; Kcnq1-null mice and LQT1 patients not hyperglycaemic; knockdown in human islets does not alter secretion; risk only when maternally inherited" `[SEARCH: PMC3581222, PMC2699873, pubmed 19516902 summaries]`. Give this mapping LOW confidence and put the main KCNQ1-locus effect in the slow layer (proliferation). |
| g_KCa, k_d (IOM); g_SK, K_SK (Riz); gbar_BK (Riz) | KCNN2, KCNN3, KCNN4; KCNMA1 | g down | longer active phases / faster oscillation change; in IOM g_KCa sets the burst period (150 -> 300 -> 700 pS = ~6 min -> 2 min -> 9 s) | `[SEARCH: PMC9072586 fig13]`; SK pharmacology comment `[SOURCED-CODE: IOM1.7]` |
| k_SERCA / nu_SERCA, K_SERCA | ATP2A2 (SERCA2b), ATP2A3 (SERCA3) | nu down | lower c_er, higher c; faster oscillations (thapsigargin-like); lower pump-linked ATP use in IOM 1.7. c_er is the handle to the slow layer's ER stress | model behaviour `[SOURCED-CODE readmes: Phantom_II figures 14-15]`; SERCA3 polymorphisms in T2D `[RECALLED: Varadi et al. 1999]` |
| p_leak; J_IP3 (d_IP3, IP3 level); added RyR CICR term | RYR2; ITPR1/2/3; WFS1 and TMEM-family as ER Ca leak modifiers (slow-layer overlap) | leak up (RyR2 gain-of-function "leaky" variants; WFS1 loss) | lower c_er, altered oscillations; main effect expected on ER stress in the slow layer | IP3R formula `[SOURCED-CODE]`; RYR2/WFS1 biology `[RECALLED]` |
| g_soc, K_soc (IOM 1.7-B) | STIM1, ORAI1, TRPC1 | g down | less depolarising drive when stores are low | I_soc form `[SOURCED-CODE]`, comment cites doi 10.1371/journal.pone.0069598 |
| k_PMCA / nu_PMCA, J_NCX0 | ATP2B1-4, SLC8A1 | nu down | higher c, more K(Ca) activation and more ATP hydrolysis feedback in IOM 1.7 | `[ASSUMED]` |
| v_PFK (PFK-M, PFK-C), K2, K4 | PFKM, PFKL/PFKP | v_PFK-M -> 0 | oscillations persist via PFK-C (the 2022 knockout paper's conclusion in its title) | `[SOURCED-CODE header: "Slow oscillations persist in pancreatic beta cells lacking phosphofructokinase M"]` |
| v_PDH, K_CaPDH; p4, p8 (respiration), p16 (F1F0), p19 (ANT), p21-p22 (uniporter), p23 (NCLX), v_DH (IOM 2.0) | mtDNA MT-TL1 (m.3243A>G), TFB1M, PDHA1/PDK, MCU/MICU1, SLC8B1, SLC25A4/5 (ANT), ATP5 genes; r or k_y in IOM 1.7 as lumped "mitochondrial ATP production" | flux down | lower ATP/ADP, higher g_KATP, right-shifted threshold; also ROS in slow layer | mapping `[ASSUMED]`; MIDD and TFB1M biology `[RECALLED]` |
| glycerol-phosphate / NADH shuttle (not explicit; lump into v_PDH or k_y) | GPD2, MDH, SLC25A12 | down | reduced coupling of glycolysis to ATP | `[ASSUMED]` |
| r1, r2 (r20), u1, k_p1, k_m1 (Chen) | STX1A, SNAP25, VAMP2, STXBP1 (Munc18-1), UNC13A/B (Munc13 priming -> r2), RIMS2, SYT7 / SYT9 (Ca sensor -> k_p1, k_m1 or K_fff), SYTL4, RAB3A, RAB27A, RPH3AL | rate down | smaller primed pools, blunted first phase; Ca-sensor changes shift the Ca dependence of fusion | reduced islet expression of STX1A, SYT4, SYT7, SYT11, SYT13, SNAP25, STXBP1 in T2D donors, correlating with GSIS `[SEARCH: Andersson et al. 2012 Mol Cell Endocrinol 364:36, lup.lub.lu.se record]` |
| r3 (r30, r3_bas), amplification v_af | granule supply and trafficking: KIF5B, MYO5A, RAB27A, SOX4->STXBP6, plus granule biogenesis (slow layer supplies granule number) | r3 down | reduced second phase | "impaired vesicle trafficking - small RRP" scenario exists in Ha & Sherman 2020 `[SOURCED-CODE readme: FIGS14.set]` |
| ISR scaling per granule (the factor 9), u3 | SLC30A8 (ZnT8: insulin crystallisation, zinc co-release), PCSK1/PCSK2/CPE (proinsulin processing; slow layer) | LoF protective in humans | Model as LoF -> modest increase of releasable insulin per granule or of r3, LOW confidence on mechanism | protein-truncating variants: 65% reduced T2D risk `[SEARCH: pubmed 24584071, Flannick et al. 2014 Nat Genet 46:357]` |
| vbar_AC multiplier (8.7) -> r2, r3 amplification | GLP1R, GIPR, ADCY5, GNAS, PDE3B/PDE4 (vbar_PDE), RAPGEF4 (Epac2), PRKACA | receptor LoF -> less amplification | lower second phase and incretin effect; no effect in the absence of incretin | cAMP module `[SOURCED-CODE]`; ADCY5 and GIPR as T2D loci `[RECALLED]` |
| g_GABAR, V_Cl (Riz) | GABRA2/GABRB3/GABRG2, SLC12A-family (Cl- gradient) | g down | less depolarising Cl- current in human cells | `[SOURCED-TEXT: Riz2014]` |
| K_o -> V_K (IOM 1.7-S), g_leak (Riz) | KCNK16 (TALK-1), KCNK3 | leak K down | depolarisation, lower threshold | `[RECALLED: Vierra et al. 2015 Diabetes 64:3818]` |

Confidence guide for the gene layer `[ASSUMED]`: HIGH for GCK, KCNJ11, ABCC8 (monogenic, direction and mechanism known); MEDIUM for Ca-channel,
SERCA, exocytosis-machinery and mitochondrial mappings (direction known, magnitude assumed); LOW for KCNQ1, KCNH2, SLC30A8 and incretin-pathway
variants in terms of fast-layer mechanism.

---------------------------------------------------------------------------------------------------

## 10. Numerical notes

### 10.1 Units cheat-sheet
| Family | time | V | conductance | current | capacitance | Ca | notes |
|---|---|---|---|---|---|---|---|
| IOM / DOM / PBM / SRK / KM files | ms | mV | pS | fA | fF | uM | 1 min = 60000 ms; alpha = 4.5e-6 uM/(fA ms) |
| Chen 2008, Pedersen-Sherman 2009 | rates per s; file time unit set by `ts` (60 -> min, 1 -> s, 0.001 -> ms) | mV | pS | fA | - | uM | alpha = 5.18e-15 umol/(s fA) |
| Riz 2014 human | ms | mV | nS/pF | pA/pF | Cm = 10 pF (not in dV/dt) | uM | alpha = 5.18e-15 umol/(pA ms) |
| Chay-Keizer 1983 | ms | mV | mS/cm^2 | uA/cm^2 | uF/cm^2 | uM | |
| Ha-Sherman 2016/2020 | day (2016) or min (2020) | - | - | - | - | uM | glucose mg/dl |

Conversion example: I_Ca = -4000 fA at alpha = 4.5e-6 gives J_in = 0.018 uM/ms of total Ca, 1.8e-4 uM/ms of free Ca after f_ca = 0.01.

### 10.2 Stiffness and solver choice
- Time scales in one system: tau_n = 20 ms; spikes at a few Hz; cytosolic Ca seconds; c_er tens of seconds; ADP/FBP minutes (tau_a = 300 s);
  exocytosis from u1 = 2000 /s to r_m3 = 1e-4 /s. Stiffness ratio > 1e6 when the secretion module is included.
- The authors use CVODE with tight tolerances (tol 1e-9 to 1e-10) and output step 10-20 ms `[SOURCED-CODE: @ lines]`; one file uses Dormand-Prince (meth=5dp, tol 1e-6).
- Measured this session `[RUN: py_checks/iom2.py, scipy 1.18, pure-Python right-hand side, rtol 1e-6, atol 1e-8, max_step 200 ms]`:
  IOM 2.0, 30 min simulated at 11 mM: LSODA 50 s wall (9.8e5 RHS calls, 4.5e5 steps), BDF 129 s (1.3e6 RHS calls). LSODA and BDF agreed on mean c (0.130 vs 0.133 uM),
  c range, V range and ATP/ADP range.
  IOM 1.7-S (17 ODEs), 90 min simulated: 8 s (silent cell) to 164 s (active cell at 20 mM) with LSODA `[RUN: iom17sec.py]`.
- Cost is dominated by the spiking phases (accuracy-limited steps of a few ms), so an implicit method does not buy much during activity; LSODA's automatic
  switching is the practical default. Radau was not tested.
- Speed-ups `[ASSUMED]`: (1) vectorise or JIT the right-hand side (the PFK sum is 16 terms; write it out or use numba/Cython - numba is not installed, check
  availability); (2) supply an analytic or sparse Jacobian; (3) run the genotype x glucose grid in parallel over the 4 CPUs (done here with multiprocessing.Pool(4));
  (4) for screening, remove spikes: replace n by n_inf(V) is NOT valid (it kills spiking), but averaging over spikes can be avoided altogether by using the
  quasi-steady response surface of 10.4.
- Guard rails found necessary `[RUN]`: clamp the adenylate-kinase radicand at >= 0; clamp FBP >= 0 before sqrt; ADPm < Am_tot and NADHm < NADm_tot in IOM 2.0 (division by ATPm, NADm);
  the BK/SK Hill terms in Riz need Ca_m > 0.

### 10.3 Initial conditions and transients
- The files' ICs are not steady states for other parameter sets. With 1.7-S the first minutes after t = 0 show an artefactual secretion burst (peak ISR 382 file units at every glucose level) `[RUN]`.
- Protocol `[ASSUMED]`: equilibrate at basal glucose (3 mM) for >= 60 simulated min, store the state, then apply the test protocol. For oscillatory regimes discard at least
  2-3 slow periods (>= 20 min) and average over an integer number of periods (or >= 30 min).
- Slowest fast-layer variables: N6 (docked pool; rose 282 -> 328 over 60 min after a step and was still drifting) `[RUN]`, c_er, FBP at high glucose (665-1090 uM at 20 mM in IOM 2.0, still accumulating) `[RUN]`.

### 10.4 Coupling to the slow layer (time-averaging)
Quasi-steady assumption: fast-layer attractor is reached in minutes to ~1 h, slow variables change over hours to months.

For each cell state (genotype-modified fast parameters theta_fast, slow-state-dependent modifiers, glucose G) compute once and cache:
```
<c>        = (1/T) INTEGRAL c dt                 mean cytosolic Ca            -> Ca-dependent signalling, calcineurin/NFAT, proliferation, Ca toxicity
<c_er>                                           mean ER Ca                   -> ER-stress module (folding capacity)
<c_m>, <psi_m>, <NADHm>, J_O                     (IOM 2.0 only)               -> ROS production proxy
<ATP/ADP>, <J_hyd>                               energy state and ATP demand  -> AMPK/mTOR, biosynthesis capacity
PF         = fraction of time with V > -50 mV    plateau fraction             -> workload measure
<ISR>      = (1/T) INTEGRAL 9*u3*NR dt           secretion per cell           -> plasma insulin (organism layer) AND biosynthetic demand (proinsulin load)
ISR_1st    = integral of ISR over the first 10 min after a step from basal    -> first-phase index (optional)
period, amplitude of c                           pulsatility                  -> optional
```
Use the trapezoid rule on the solver's own (non-uniform) time points, as in `py_checks/iom2_dose.py`.
Grid `[ASSUMED]`: G in {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 20, 25} mM; interpolate monotonically in G (PCHIP). Store per genotype; slow-layer modifiers that scale fast
parameters (for example ER-stress-dependent SERCA activity, dedifferentiation-dependent v_GK and gbar_KATP expression, granule supply r3) should enter as a small number of
extra grid dimensions or via a fitted emulator, otherwise the table explodes.

Precedent for an algebraic fast layer `[SOURCED-CODE: HaSherman2020_pathway.ode]` (time in min, G in mg/dl):
```
M    = G^2/(150^2 + G^2)                                     metabolic rate
Ci   = 2*(M + gamma)^4/(0.62^4 + (M + gamma)^4) + 0.07       cytosolic Ca; gamma = slow K(ATP)-density adaptation variable
Cmd  = 150*Ci^4/(1 + Ci^4) + 0.0635                          microdomain Ca
r2   = r20*Ci/(Ci + 2.3);   r3 = sigma*GF(G)*r30*Ci/(Ci + 2.3)     sigma = slow secretory-capacity variable
GF   = 4.4567*(G + 89)^16/(260^16 + (G + 89)^16) + 1.7826    glucose amplifying factor
N1..N4, NF, NR in rapid equilibrium with N5 (closed-form ratios CN1..CN4); only N5 and N6 are integrated
ISR  = 60*9*u3*NR
```
with the Chen rate constants of 8.1 (k1 = 20, k_m1 = 100, r1 = 0.6, r_m1 = 1, r20 = 0.006, r_m2 = 0.001, r30 = 1.205, r_m3 = 0.0001, u1 = 2000, u2 = 3, u3 = 0.02).
Rapid-equilibrium closure (also given as commented code in the 1.7-S file):
```
C4 = k1*Cmd/(3*k_m1 + u1)
C3 = [2*k1*Cmd/(2*k_m1 + k1*Cmd)] / (1 - [3*k_m1/(2*k_m1 + k1*Cmd)]*C4)
C2 = [3*k1*Cmd/(2*k1*Cmd + k_m1)] / (1 - [2*k_m1/(2*k1*Cmd + k_m1)]*C3)
C1 = [r1/(3*k1*Cmd + r_m1)] / (1 - [k_m1/(3*k1*Cmd + r_m1)]*C2)
N1 = C1*N5;  N2 = C2*N1;  N3 = C3*N2;  N4 = C4*N3;  NF = u1*N4/u2;  NR = u2*NF/u3
dN5/dt = r_m1*C1*N5 - (r1 + r_m2)*N5 + r2*N6;   dN6/dt = r3 + r_m2*N5 - (r_m3 + r2)*N6
```
Because exocytosis is nonlinear in Cmd, <ISR> is not ISR(<Cmd>) for an oscillating cell: average the flux, not the Ca `[ASSUMED, standard averaging argument]`.

### 10.5 Suggested validation targets for the implementation `[ASSUMED, numbers from RUN above]`
1. IOM 2.0 at G = 11 mM from the file ICs: slow oscillation, V between about -66 and -21 mV, c between 0.06 and 0.20 uM, mean c ~0.13 uM, period ~5.6 min.
2. IOM 2.0 glucose threshold between 5 and 6 mM; silent at 2-5 mM with V about -68 to -61 mV.
3. 1.7-S at G = 3 mM: silent, c ~0.06 uM, ATP/ADP ~2.0; at G = 11 mM: plateau fraction ~0.3, mean c ~0.11 uM.
4. K(ATP) table of section 2.2 (pure algebra).
5. Chen 2008 `phitwo.ode`: voltage step -70 -> -20 mV gives a first-phase peak followed by a sustained second phase (not run by me; compare with Fig. 6 of the paper).
6. Riz 2014 default: spontaneous action potentials from V(0) = -63 mV within 3 s of simulated time (not run by me).

---------------------------------------------------------------------------------------------------

## 11. Open issues and uncertainties
1. IOM 1.5 authors' file (JTB_18a.ode) and the Bertram 2007 authors' files were not obtained; sections 5.3 and 5.5 rest on a database re-export and a third-party re-implementation.
2. Pedersen 2010 was only seen through Riz 2014 (which states it re-uses the 2010 currents and gives the HERG value used there). The V_PFK formula of the glycolytic add-on is a reconstruction.
3. Grodsky 1972 equations are from memory only.
4. The published IOM 1.7 + secretion parameter set has a low stimulated/basal secretion ratio (~2.5 in my runs); re-tuning is needed for GSIS dose-response and must be documented as an assumption.
5. `Chen2008_steps.ode` has r10 = 0.06 where the other Chen files have r1 = 0.6; unresolved which is intended for Fig. 10.
6. Model ATP/ADP ratios are not calibrated to measurements.
7. All IOM-family models are mouse-islet models; the human electrical model has no validated link to a granule-pool model in the sources found. Joining Riz 2014 (Ca_m, Ca_c) to Chen 2008 (C_md, Ci) is new modelling.
8. None of my Python runs were compared against the published figures point by point; they only show that the transcribed equations run and give the qualitative regimes described.
9. Gene-to-parameter magnitudes are assumptions except where a number is quoted with a tag; several biology statements in section 9 are RECALLED and need a literature check by the gene-layer sweep.

---------------------------------------------------------------------------------------------------

## 12. Reference list
Opened this session as code or text (see 0.3):
- Marinelli I, Thompson BM, Parekh VS, Fletcher PA, Gerardo-Giorda L, Sherman AS, Satin LS, Bertram R. Oscillations in K(ATP) conductance drive slow calcium oscillations in pancreatic beta-cells. Biophys J 121:1449-1464, 2022. (code)
- Marinelli I, Parekh V, Fletcher P, Thompson B, Ren J, Tang X, Saunders TL, Ha J, Sherman A, Bertram R, Satin LS. Slow oscillations persist in pancreatic beta cells lacking phosphofructokinase M. Biophys J 121:692-704, 2022. (code)
- Fletcher PA, Marinelli I, Bertram R, Satin LS, Sherman AS. Pulsatile basal insulin secretion is driven by glycolytic oscillations. Physiology 37:216-223, 2022. (code)
- McKenna JP, Ha J, Merrins MJ, Satin LS, Sherman A, Bertram R. Ca2+ effects on ATP production and consumption have regulatory roles on oscillatory islet activity. Biophys J 110:733-742, 2016. (code)
- Bertram R, Satin L, Zhang M, Smolen P, Sherman A. Calcium and glycolysis mediate multiple bursting modes in pancreatic islets. Biophys J 87:3074-3087, 2004. (code)
- Bertram R, Pedersen MG, Luciani DS, Sherman A. A simplified model for mitochondrial ATP production. J Theor Biol 243:575-586, 2006. (code)
- Bertram R, Satin LS, Pedersen MG, Luciani DS, Sherman A. Interaction of glycolysis and mitochondrial respiration in metabolic oscillations of pancreatic islets. Biophys J 92:1544-1555, 2007. (BioModels BIOMD0000000376 export only)
- Bertram R, Sherman A. A calcium based phantom bursting model for pancreatic beta-cells (title as given in Sherman's readme). Bull Math Biol 66:1313-1344, 2004. (code)
- Chay TR, Keizer J. Minimal model for membrane oscillations in the pancreatic beta-cell. Biophys J 42:181-190, 1983. (code)
- Sherman A, Rinzel J, Keizer J. Emergence of organized bursting in clusters of pancreatic beta-cells by channel sharing. Biophys J 54:411-425, 1988. (code)
- Sherman A, Rinzel J. Rhythmogenic effects of weak electrotonic coupling in neuronal models. PNAS 89:2471-2474, 1992. (code; title from memory)
- Keizer J, Magnus G. ATP-sensitive potassium channel and bursting in the pancreatic beta cell. Biophys J 56:229-242, 1989. (adapted code; title from memory)
- Chen YD, Wang S, Sherman A. Identifying the targets of the amplifying pathway for insulin secretion in pancreatic beta-cells by kinetic modeling of granule exocytosis. Biophys J 95:2226-2241, 2008. (code)
- Pedersen MG, Sherman A. Newcomer insulin secretory granules as a highly calcium-sensitive pool. PNAS 106:7432-7436, 2009. (code)
- Riz M, Braun M, Pedersen MG. Mathematical modeling of heterogeneous electrophysiological responses in human beta-cells. PLoS Comput Biol 10:e1003389, 2014. (code and cached full text)
- Peercy BE, Sherman AS, Bertram R. Modeling of glucose-induced cAMP oscillations in pancreatic beta-cells: cAMP rocks when metabolism rolls. Biophys J 109:439-449, 2015. (code)
- Ha J, Satin LS, Sherman AS. A mathematical model of the pathogenesis, prevention and reversal of type 2 diabetes. Endocrinology 157:624-635, 2016. (code)
- Ha J, Sherman A. Type 2 diabetes: one disease, many pathways. Am J Physiol Endocrinol Metab, 2020. (code)

Seen only as search-result summaries:
- Marinelli I, Vo T, Gerardo-Giorda L, Bertram R. Transitions between bursting modes in the integrated oscillator model for pancreatic beta-cells. J Theor Biol 454:310-319, 2018.
- McKenna JP, Bertram R. Fast-slow analysis of the integrated oscillator model for pancreatic beta-cells. J Theor Biol 457:152-162, 2018. (citation from Sherman's readme)
- Grodsky GM. A threshold distribution hypothesis for packet storage of insulin and its mathematical modeling. J Clin Invest 51:2047-2059, 1972.
- Rorsman P, Ashcroft FM. Pancreatic beta-cell electrical activity and insulin secretion: of mice and men. Physiol Rev 98:117-214, 2018.
- De Vos A, et al. Human and rat beta cells differ in glucose transporter but not in glucokinase gene expression. J Clin Invest, 1995.
- Proks P, et al. Molecular basis of Kir6.2 mutations associated with neonatal diabetes or neonatal diabetes plus neurological features. PNAS, 2004. (title from memory; numbers from a search summary of a mirror of pubmed 15583126)
- Andersson SA, et al. Reduced insulin secretion correlates with decreased expression of exocytotic genes in pancreatic islets from patients with type 2 diabetes. Mol Cell Endocrinol 364:36-45, 2012.
- Flannick J, et al. Loss-of-function mutations in SLC30A8 protect against type 2 diabetes. Nat Genet 46:357-363, 2014.

Citation seen in a source file but paper not opened: Smolen 1995 J Theor Biol 174:137-148 (cited in Sherman's DOM1.0 readme as the origin of the PFK model); "Magnus and Keizer, 1998" (cited in a code comment as the origin of the K(ATP) formula; journal details Am J Physiol 274:C1158-C1173 are from memory).

From memory only (verify before citing): Bertram, Satin, Sherman 2018 Diabetes 67:351-359; Pedersen 2010 Biophys J 99:3200-3207; Hopkins et al. 1992; Westermark & Lansner 2003; Pedersen, Corradin, Toffolo, Cobelli 2008; Detimary et al. 1996;
Rorsman & Renstrom 2003; Braun et al. 2008; Schulla et al. 2003; Jing et al. 2005; Jacobson et al. 2007; Vierra et al. 2015; Hyltén-Cavallius et al. 2017; Varadi et al. 1999.
