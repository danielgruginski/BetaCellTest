# Research sweep 3 of 4 — GENE LAYER catalog
## Candidate genes whose variation acts THROUGH the beta cell to cause or modify diabetes

Goal (user, verbatim): "map, from candidate genes into the inner works of the beta cell, what genetic combinations could theoretically trigger the loss of those cells and diabetes". This file is the gene -> parameter mapping substrate for `betacell`.

---

## 0. How to read this file: provenance tags and what was actually opened this session

Every gene fact, disease classification, inheritance mode, and fold-change is tagged. **Nothing here should be re-exported as "literature-derived" without checking the full primary text** unless it carries a `SOURCED-*` tag.

| Tag | Meaning |
|---|---|
| `[SOURCED-FILE]` | A data file I downloaded and parsed **this session** (see 0.1). Highest confidence for gene->disease->inheritance facts. |
| `[SOURCED-SEARCH: <citation>]` | I read a web-search **result summary** this session (abstract / figure-legend level, via the WebSearch tool, which runs outside the container). The underlying paper was NOT opened in full. Treat numbers as abstract-level. |
| `[RECALLED: <citation>]` | From my training memory, not verified this session. |
| `[ASSUMED]` | A modelling choice I am making for the gene->parameter map. Not a claim about biology. |

### 0.1 What was actually opened / reachable this session

- **Container curl is heavily restricted.** `pmc.ncbi.nlm.nih.gov`, `omim.org`, `clinicalgenome.org`, `t2d.hugeamp.org`, `ncbi.nlm.nih.gov`, `nature.com`, `uniprot.org`, `ebi.ac.uk`, `mygene.info` all fail to resolve from curl/WebFetch. **WebFetch to PMC also failed** (ENOTFOUND). Reachable by curl: `github.com` / `raw.githubusercontent.com`, `s3.amazonaws.com`, `pypi.org`, `huggingface.co`, `api.github.com`.
- **The WebSearch / (attempted WebFetch) tools DO work** — they run outside the container. All `[SOURCED-SEARCH]` tags below come from WebSearch result summaries obtained this session. `web_tools_worked = true`.
- **Files downloaded and parsed this session (`[SOURCED-FILE]`):**
  1. **HPO release 2026-09-02** `genes_to_disease.txt` + `phenotype.hpoa` (from `github.com/obophenotype/human-phenotype-ontology/releases/latest/download/`). Parsed to extract, for each candidate gene: OMIM disease ID + name, Mendelian/polygenic flag, **inheritance mode** (from HPO inheritance terms), and **diabetes/glycaemia feature tags** (DM/NDM/MODY/hyperinsulinaemic hypoglycaemia/reduced beta cells/islet-cell hyperplasia/pancreatic hypoplasia, with HPO frequency fractions). Output: `/tmp/claude-0/-home-user/401f2697-cd68-55dc-88f9-2ec89f1f6e63/scratchpad/dl/genes/hpo_gene_disease.tsv`. This is the backbone of the "disease evidence / inheritance" columns and is genuinely sourced. Note HPO inheritance is annotated per disease and can be coarse (e.g. it labels OMIM:125853 "noninsulin-dependent DM" as "AD" because that is how the term is attached; read that as "T2D susceptibility locus", not Mendelian dominant).
  2. **Type 2 Diabetes Knowledge Portal "Predicted T2D Effector Genes" documentation PDF** (`s3.amazonaws.com/broad-portal-resources/effector_predictions_documentation.pdf`, last update 2019-06-05; Mahajan & McCarthy). Full classification scheme extracted (see 0.2). **The gene table itself (which gene = CAUSAL/STRONG/...) was NOT in this PDF** — it is an interactive table on the portal, which is unreachable. So effector-tier calls for individual T2D genes below are `[SOURCED-SEARCH]` or `[RECALLED]`, not from this file.

### 0.2 T2DKP effector-gene classification scheme `[SOURCED-FILE: effector_predictions_documentation.pdf]`

Mahajan & McCarthy combine three evidence domains — **genetic** (GWAS coding PPA, exome-array PPA, burden test, OMIM monogenic, literature), **regulatory** (islet cis-eQTL, chromatin conformation, allelic imbalance, glucose-regulation), **perturbation** (RNAi in human beta-cell line, zebrafish/mouse/rat/Drosophila mutant phenotype). Combined tiers:

- **CAUSAL** = meets "1C" genetic criteria (strong GWAS/exome/burden, OR strong literature coding variants, OR medium/low coding + monogenic evidence, OR within a T2D region + monogenic).
- **STRONG** = multiple level-2 domains (2C+2P, 2C+2R, 2R+2P).
- **MODERATE** = one level-2 + a level-3 from a different domain.
- **POSSIBLE** = one level-2 domain, or regulatory+perturbation both level-3.
- **WEAK** = one level-3 domain only.
- **T2D_related** = associated with glycaemic traits but not T2D itself.

I map these to my evidence grade: CAUSAL->~B/C, STRONG->C, others->C/D unless monogenic.

### 0.3 My evidence grade (as the task requested)

- **A** = monogenic, clear beta-cell mechanism (confirmed Mendelian gene-disease + mechanism).
- **B** = strong functional evidence (knockout/knock-in/human-islet perturbation shows the beta-cell effect) even if the human genetics is GWAS or rare.
- **C** = GWAS / suggestive association, effector-gene plausible but mechanism inferred.
- **D** = speculative / included for completeness or as a pathway node.

### 0.4 Model parameters referenced (names used across sweeps; `[ASSUMED]` naming where a sweep has not fixed them)

Fast layer: `J_GLUT` (glucose uptake Vmax), `Vmax_GK` / `K_m,GK` / `h_GK` (glucokinase), `J_glyc` (glycolytic flux), `ATP_ADP` (mito ATP/ADP output, `J_ATP`), `g_KATP` (max K-ATP conductance) & `K_ATP,ATP` (ATP sensitivity), `g_Ca_L` (L-type Ca conductance, Cav1.2/1.3), `g_K` (delayed-rectifier/TALK), `Ca_cyt`, `Ca_er`, `k_exo` (exocytosis/priming rate), `N_gran` (readily-releasable + reserve granule pool). Slow layer (from `research_stress.md` §11): `J_syn` (proinsulin synthesis flux), `f_misfold` (baseline misfold fraction), `BiP`/folding capacity, `ATF4/ATF6n/XBP1s/CHOP/GADD34`, `TXNIP`, `s_SERCA`/`ER_leak` (-> `Ca_er`), `AOX` (antioxidant capacity), `OxDamage`, `Mh/Md` (mito healthy/damaged), `Aut` (autophagy flux), `Id` (beta-cell identity), BCL-2 rheostat (`MCL1,BCL2,BCL2L1 / BIM,PUMA,HRK`), `k_rep` (replication), `k_apo` (apoptosis). Organism layer: `B` (mass), `Si` (insulin sensitivity knob), `E` (autoimmune-attack knob), `G`,`I`.

---

## 1. Glucose sensing & glycolytic entry (the "glucose sensor")

| Gene | Protein / function | Disease evidence (inheritance) | Direction of pathogenic effect | Beta-cell consequence | Model parameter(s) & direction (rough fold) | Grade | Provenance |
|---|---|---|---|---|---|---|---|
| **GCK** | Glucokinase, rate-limiting glucose phosphorylation; the glucose sensor | MODY2 (AD, OMIM:125851, MODY 16/16); PNDM (AR/biallelic, OMIM:606176); familial hyperinsulinaemic hypoglycaemia-3 (AD activating, OMIM:602485); T2D locus | **Het LoF** -> regulatory up-shift of glucose threshold; **biallelic LoF** -> PNDM; **GoF** -> hyperinsulinism | Raises/lowers the glucose set-point for secretion; biallelic near-null = almost no glucose sensing | `Vmax_GK` down (het ~0.5x; biallelic ~0.05-0.1x) and/or `K_m,GK` up; GoF: `Vmax_GK` up / `K_m` down | A | gene-disease+inheritance `[SOURCED-FILE HPO]`; GCK-MODY stable FPG 5.4-8.3 mM, HbA1c 5.8-7.6%, non-progressive `[SOURCED-SEARCH: Chakera 2015; Steele 2013; MODY reviews]` |
| **GCKR** | Glucokinase regulatory protein (liver-centric; sequesters GCK) | T2D/glycaemic GWAS (fasting glucose/TG) | Common P446L alters GCK regulation | Mostly hepatic; minor islet role | `Vmax_GK` modifier (small) `[ASSUMED]` | C | `[RECALLED: Orho-Melander 2008]` |
| **SLC2A2 (GLUT2)** | Low-affinity glucose transporter (rodent beta cell; in human islets debated, strongly in liver) | Fanconi-Bickel syndrome (AR, OMIM:227810); T2D locus | Biallelic LoF -> FBS; glucose transport loss | Impaired glucose entry (large effect in rodent model; human beta cell uses GLUT1/3 too) | `J_GLUT` down (biallelic ~0.1-0.3x) | B | `[SOURCED-FILE HPO]`; human-beta-cell GLUT1/GLUT3 caveat `[RECALLED: De Vos 1995]` |
| **SLC2A1 (GLUT1)** | Glucose transporter, major in human beta cell | GLUT1-deficiency (AD/AR, brain phenotype, OMIM:606777) — not primarily diabetes | LoF -> neuro; beta-cell role via human glucose uptake | Candidate for human glucose uptake term | `J_GLUT` down (human) `[ASSUMED]` | D | `[SOURCED-FILE HPO]` (no DM feature) |
| **G6PC2** | Islet-specific glucose-6-phosphatase catalytic subunit; hydrolyses G6P in a **futile cycle with GCK**, setting GSIS glucose threshold | Strongest common determinant of human **fasting glucose** (GWAS); no overt diabetes | **LoF lowers fasting glucose** (protective direction); risk/raising allele raises FBG | Shifts glucose dose-response of secretion; `G6pc2`-KO mice ~15% lower FBG, same insulin | Add opposing dephosphorylation term to `J_glyc`; LoF -> left-shift GSIS threshold (KO ~ -15% FBG) | B | futile cycle + KO ~15% FBG `[SOURCED-SEARCH: G6PC2 reviews; Bosma/Oeser]` |
| **HK1** | Hexokinase 1 — a **"disallowed" gene** normally silenced in beta cells | Congenital hyperinsulinism (non-coding intron-2 regulatory variants -> inappropriate beta-cell expression) | **GoF by de-repression** (14 de novo non-coding variants in a 42 bp element) | Low-Km hexokinase switched ON -> insulin secretion at low glucose -> HI; "disallowed gene" paradigm | Add `HK1_leak` low-Km phosphorylation term -> lowers secretion threshold (GoF) | A/B | `[SOURCED-SEARCH: Wakeling 2022 Nat Genet; follow-up 89 families]` |
| **SLC16A1 (MCT1)** | Monocarboxylate (pyruvate/lactate) transporter — another disallowed gene | Exercise-induced hyperinsulinism (AD, promoter GoF) | **GoF by de-repression** (promoter-activating) | Pyruvate entry triggers secretion during anaerobic exercise | Add `MCT1_leak` pyruvate->`J_ATP` term (GoF) `[ASSUMED structure]` | B | `[RECALLED: Otonkoski 2007]` (WebSearch did not return it) |

---

## 2. Mitochondrial metabolism / ATP coupling

| Gene | Protein / function | Disease evidence (inheritance) | Direction | Beta-cell consequence | Model parameter(s) & direction | Grade | Provenance |
|---|---|---|---|---|---|---|---|
| **MT-TL1 (m.3243A>G)** | Mt tRNA-Leu(UUR); MIDD / MELAS | Maternally inherited (mito); MIDD; MELAS (OMIM:540000) | Heteroplasmic LoF of mt translation | OXPHOS deficit -> low ATP -> impaired ATP/ADP coupling, progressive beta-cell loss | `J_ATP` down scaling with heteroplasmy; `Mh`->`Md` up | A | `[SOURCED-FILE HPO]`; onset ~32 yr, heteroplasmy-dependent, penetrance rises with level `[SOURCED-SEARCH: MIDD cohort reviews; UK Biobank m.3243]` |
| **MT-TK / MT-TE** | Mt tRNA-Lys / -Glu | MELAS/mito syndromes incl. DM | Mito LoF | As above | `J_ATP` down `[ASSUMED]` | B | `[SOURCED-FILE HPO]` |
| **POLG** | Mt DNA polymerase gamma | mtDNA depletion/deletion syndromes (AR/AD) | LoF -> mtDNA depletion | Secondary OXPHOS failure incl. diabetes in some | `J_ATP` down; `Md` up | B | `[SOURCED-FILE HPO]` (no explicit DM tag in our parse) |
| **TFB1M** | Mt transcription/rRNA dimethyltransferase | T2D GWAS; islet functional | Risk allele lowers expression -> OXPHOS/secretion defect | Reduced ATP production, GSIS | `J_ATP` down (modest) | C | `[RECALLED: Koeck 2011]` |
| **CDKAL1** | Methylthiotransferase; ms2t6A modification of **tRNA-Lys(UUU)** for accurate proinsulin translation | One of top T2D GWAS loci (intron) | Risk allele -> reduced function -> **proinsulin mistranslation** | Lys-codon misreading in proinsulin -> reduced glucose-stim proinsulin synthesis + **ER stress**; beta-KO mice: reduced secretion, ER stress, HFD-hypersensitive | `f_misfold` up; `J_syn(effective)` down; couples to UPR module | B/C | `[SOURCED-SEARCH: Wei 2011 JCI]`; CAUSAL effector `[RECALLED/SOURCED-SEARCH]` |
| **NNT** | Nicotinamide nucleotide transhydrogenase; mito redox/NADPH | Glucocorticoid deficiency (AR); C57BL/6J carries natural LoF deletion (affects islet ROS) | LoF -> redox imbalance | Impaired ROS handling / insulin secretion (mouse strain effect confounds many studies) | `AOX` down; `J_ATP` modifier | C/D | `[SOURCED-FILE HPO]`; B6 caveat `[RECALLED: Freeman 2006]` |
| **UCP2** | Uncoupling protein 2 | Congenital hyperinsulinism (LoF) and T2D-susceptibility (GoF context) | **LoF -> HI** (less uncoupling, more ATP); GoF -> less secretion | Modulates ATP yield per glucose -> secretion gain | `J_ATP` coupling efficiency: LoF up (HI), GoF down | C | `[SOURCED-FILE HPO polygenic]`; HI link `[RECALLED: Gonzalez-Barroso 2008]` |
| **PC / MPC1 / MPC2 / GPD2 / ME1** | Anaplerosis & mito pyruvate carrier / glycerol-P shuttle | PC def, MPC def (AR) with hypoglycaemia; GPD2 is a T2D polygenic entry | LoF | Anaplerotic/amplifying-pathway signals for secretion | `J_ATP`/amplification term down `[ASSUMED]` | C/D | `[SOURCED-FILE HPO]` |
| **COQ2 / COQ9** | CoQ10 biosynthesis | Primary CoQ10 deficiency (AR) | LoF | OXPHOS secondary deficit | `J_ATP` down `[ASSUMED]` | D | `[SOURCED-FILE HPO]` |

---

## 3. K(ATP) channel & ion channels (membrane excitability)

| Gene | Protein / function | Disease evidence (inheritance) | Direction | Beta-cell consequence | Model parameter(s) & direction | Grade | Provenance |
|---|---|---|---|---|---|---|---|
| **KCNJ11 (Kir6.2)** | Pore of K-ATP channel | PNDM2 (AD activating, OMIM:618856); TNDM3; MODY13 (OMIM:616329); familial HI-2 (AR LoF, OMIM:601820); T2D (E23K) | **GoF (activating) -> PNDM**; **LoF -> congenital HI** (-> later diabetes via apoptosis in some) | GoF: K-ATP stays open, no depolarisation, no secretion. LoF: channel shut, Ca influx, HI, chronic Ca -> apoptosis | `g_KATP`/`K_ATP,ATP`: GoF -> ATP-insensitive (open), secretion ->0; LoF -> closed, tonic `Ca_cyt` up | A | `[SOURCED-FILE HPO]`; sulfonylurea transfer ~90% `[SOURCED-SEARCH: Pearson 2006; Bowman 2016]`; Kir6.2+GCK mouse crosses `[SOURCED-SEARCH: Remedi 2005; Yan 2022]` |
| **ABCC8 (SUR1)** | Regulatory subunit of K-ATP | PNDM3 (OMIM:618857); TNDM2; MODY12 (OMIM:621196); familial HI-1 (AD/AR, OMIM:256450); T2D | Same GoF/LoF logic as KCNJ11 | Same as KCNJ11; dominant HI variants -> variable, some progress to diabetes | `g_KATP`/`K_ATP,ATP` (as KCNJ11) | A | `[SOURCED-FILE HPO]`; HI->later diabetes crossover `[SOURCED-SEARCH: Kapoor; Abdulhadi-Atwan 2008]` |
| **ABCC9 (SUR2)** | SUR2 (cardiac/smooth muscle) | Cantu/cardiomyopathy — not primary beta cell | — | Low beta-cell relevance | — | D | `[SOURCED-FILE HPO]` (no DM) |
| **KCNQ1** | Kv7.1 voltage-gated K+; beta-cell + cardiac; **imprinted locus (KCNQ1OT1) modulating CDKN1C** | Top T2D GWAS locus (Asian); LQT1 (AD) carriers show hyperinsulinaemia/reactive hypoglycaemia | Risk allele reduces secretion (via imprinting/CDKN1C on beta-cell mass); LoF (LQT) -> hypersecretion | Repolarising K+ current; inhibition raises secretion; T2D allele acts partly through parent-of-origin CDKN1C | `g_K` modifier; and (imprinting) `k_rep`/mass via CDKN1C `[ASSUMED link]` | B/C | `[SOURCED-FILE HPO]`; LQT1 hyperinsulinism `[SOURCED-SEARCH: Torekov 2014]`; imprinting `[RECALLED: Travers 2013]` |
| **KCNK16 (TALK-1)** | Two-pore K+ channel, **most islet-enriched K+ channel** | MODY (AD, L114P GoF); A277E common T2D risk | **GoF -> MODY/TNDM** (increased K+ current limits insulin secretion) | GoF hyperpolarises beta cell -> less Ca -> less insulin; also raises glucagon | `g_K` (TALK) up (GoF ~3.6x current); secretion down | A/B | `[SOURCED-SEARCH: Graff 2021 JCI Insight; Nakhe 2024 eLife]` |
| **KCNH6 (Kv11.2 / hERG2)** | Voltage-gated K+; also Munc18-1 interaction (exocytosis) | Diabetes pedigree (AD, P235L); KO/KI mice | LoF -> early hyperinsulinism then insulin-deficient diabetes | Biphasic: over-stimulation -> beta-cell failure; exocytosis role beyond electrical | `g_K` down (early) -> later `N_gran`/`k_exo` down | B | `[SOURCED-SEARCH: Yang 2018 Cell Rep; 2024 follow-up]` |
| **CACNA1D (Cav1.3)** | L-type Ca channel; depolarisation-triggered Ca influx | Primary aldosteronism+neuro (AD, GoF, OMIM:615474); SANDD (AR) | GoF elsewhere; in beta cell Ca entry for exocytosis | Ca influx coupling secretion | `g_Ca_L` (Cav1.3) up/down | B/C | `[SOURCED-FILE HPO]`; beta-cell Ca role `[RECALLED: Reinbothe 2013]` |
| **CACNA1C (Cav1.2)** | L-type Ca channel | Timothy syndrome (AD, GoF, OMIM:601005, hypoglycaemia 7/17) | GoF | Ca influx for exocytosis; Timothy has hypoglycaemia (hypersecretion) | `g_Ca_L` (Cav1.2) up (GoF) | B/C | `[SOURCED-FILE HPO]` |
| **CACNA1A (Cav2.1)** | P/Q-type Ca channel | ataxias/migraine (AD) — minor islet | — | Minor | `g_Ca` modifier `[ASSUMED]` | D | `[SOURCED-FILE HPO]` |
| **CACNA1H (Cav3.2)** | T-type Ca channel | aldosteronism (AD); T2D polygenic entry | — | Low-threshold Ca, pacemaking | `g_Ca_T` modifier `[ASSUMED]` | D | `[SOURCED-FILE HPO polygenic]` |
| **TRPM4 / TRPM5 / TRPM2** | Ca-activated cation channels; shape bursting/Ca oscillations | TRPM4 cardiac; TRPM2 thermo/ROS | — | Modulate membrane potential/Ca pattern; TRPM2 is ROS-gated | `g_cation`/bursting modifiers `[ASSUMED]` | D | `[SOURCED-FILE HPO]` (no DM) |
| **KCNB1 / KCNMA1 (BK)** | Kv2.1 / BK K+ channels | neuro phenotypes | — | Repolarisation / AP shape | `g_K` modifiers `[ASSUMED]` | D | `[SOURCED-FILE HPO]` |
| **KCNJ15** | Kir4.2 | T2D-associated (Asian) | Risk allele | Secretion modulation | `g_K` modifier | D | `[SOURCED-FILE HPO polygenic]` |

---

## 4. Ca2+ handling (cytosolic & ER)

| Gene | Protein / function | Disease evidence (inheritance) | Direction | Beta-cell consequence | Model parameter(s) & direction | Grade | Provenance |
|---|---|---|---|---|---|---|---|
| **ATP2A2 (SERCA2)** | ER Ca2+ re-uptake pump | Darier disease (AD, OMIM:124200) — skin; beta-cell SERCA2b central to ER Ca | LoF lowers ER Ca | **Links Ca and ER folding**: low ER Ca impairs chaperones -> misfolding; CHOP downregulates SERCA (feed-forward) | `s_SERCA` down -> `Ca_er` down -> folding capacity down (couples §3 of stress file) | B | `[SOURCED-FILE HPO]` (skin disease); beta-cell SERCA2b-CHOP loop `[RECALLED: Cardozo 2005]` |
| **ATP2A3 (SERCA3)** | ER Ca pump (islet) | T2D-associated | Risk allele | ER Ca handling | `s_SERCA` down `[ASSUMED]` | D | `[RECALLED]` |
| **RYR2** | Ryanodine receptor Ca release | CPVT (AD, OMIM:604772) — cardiac; beta-cell CICR | GoF -> ER Ca leak | ER Ca depletion -> stress; amplifies secretion | `ER_leak` up -> `Ca_er` down `[ASSUMED]` | C/D | `[SOURCED-FILE HPO]`; beta CICR `[RECALLED: Johnson 2004]` |
| **ITPR1/3 (IP3R)** | IP3 receptor ER Ca release | — | — | ER Ca release coupling | `ER_leak` modifier `[ASSUMED]` | D | `[RECALLED]` |
| **CASR** | Ca-sensing receptor | hypocalcaemia/hypercalcaemia (AD); islet role | GoF/LoF | Modulates secretion via extracellular Ca | `k_exo` modifier `[ASSUMED]` | D | `[SOURCED-FILE HPO]` |

---

## 5. Exocytosis / granule biogenesis & docking

| Gene | Protein / function | Disease evidence (inheritance) | Direction | Beta-cell consequence | Model parameter(s) & direction | Grade | Provenance |
|---|---|---|---|---|---|---|---|
| **STX1A** | Syntaxin-1A, SNARE | T2D-associated; functional | Reduced expression | Fewer fusion events | `k_exo` down | C | `[RECALLED: Ostenson 2006]` |
| **SNAP25** | SNARE | congenital myasthenia (AD, OMIM:616330) — neuromuscular | LoF | SNARE complex for fusion | `k_exo` down | C | `[SOURCED-FILE HPO]` (no DM) |
| **VAMP2** | Vesicle SNARE | neurodev disorder (AD) | LoF | Granule fusion | `k_exo` down | D | `[SOURCED-FILE HPO]` |
| **STXBP1 (Munc18-1)** | SNARE regulator | epileptic enceph (AD) | LoF | Docking/priming (partners KCNH6) | `k_exo`/priming down | D | `[SOURCED-FILE HPO]` |
| **SYT7** | Synaptotagmin-7, Ca sensor | — | — | Ca-triggered fusion, replenishment | `k_exo` Ca-sensitivity | C | `[RECALLED: Gustavsson 2008]` |
| **UNC13A / UNC13B (Munc13)** | Priming factor | neuro (UNC13A); UNC13B linked to diabetic nephropathy | LoF | Granule priming (RRP) | priming rate -> `N_gran(RRP)` down | C/D | `[SOURCED-FILE HPO]` |
| **PCSK1 (PC1/3)** | Proinsulin convertase | PC1/3 deficiency (AR, OMIM:600955); obesity/glycaemic common variants | Biallelic LoF | Impaired proinsulin->insulin processing; raised proinsulin | add `k_process` down -> mature-insulin fraction down; proinsulin up | A/B | `[SOURCED-FILE HPO]` |
| **PCSK2 (PC2)** | Convertase (also glucagon) | — | LoF | Processing | `k_process` down | C | `[RECALLED]` |
| **CPE** | Carboxypeptidase E | IDD+hypogonadism (AR, OMIM:619326, T2D 1/1); mouse fat/Cpe | Biallelic LoF | Prohormone processing + granule sorting | `k_process` down; granule sorting | B | `[SOURCED-FILE HPO]` |
| **PAM** | Peptidylglycine alpha-amidating monooxygenase; granule lumen | T2D GWAS **coding risk alleles** (effector-gene evidence) | Risk alleles reduce PAM expression + catalytic activity | **Reduced insulin content** (~ -17.6% on knockdown) + altered secretion dynamics | `N_gran`/insulin content down (~0.8x for risk allele) | B | `[SOURCED-SEARCH: Thomsen 2018 Nat Genet]` |
| **CHGA/CHGB, SCG2** | Granins, granule biogenesis | — | — | Granule formation/number | `N_gran` modifiers `[ASSUMED]` | D | `[RECALLED]` |

---

## 6. Zinc / granule maturation

| Gene | Protein / function | Disease evidence (inheritance) | Direction | Beta-cell consequence | Model parameter(s) & direction | Grade | Provenance |
|---|---|---|---|---|---|---|---|
| **SLC30A8 (ZnT8)** | Zinc transporter into granules; crystallises insulin hexamers | T2D GWAS; **rare LoF PROTECTIVE** (p.R138*, K34Sfs) | **LoF -> PROTECTIVE** (65% lower T2D in PTV carriers); common R325W is risk (direction disputed) | LoF paradoxically enhances secretion in human beta cells; granule zinc/crystallisation changed | `N_gran`/insulin-crystallisation term; LoF -> secretion up / survival up (PROTECTIVE flag) | A/B | `[SOURCED-SEARCH: Flannick 2014 Nat Genet — PTV 65% reduced risk; R325W disputed]` |
| **IAPP (amylin)** | Islet amyloid polypeptide; co-secreted | S20G early-onset diabetes (amyloidogenic); human IAPP forms toxic amyloid | GoF toxicity (aggregation) | Human (not rodent) IAPP oligomers -> ER/ membrane stress -> beta-cell death in T2D | `Olig_IAPP` term -> feeds `OxDamage`/apoptosis; GoF (S20G) accelerates | B/C | `[RECALLED: Sakagashira 1996; human-IAPP amyloid literature]` (not returned by WebSearch) |

---

## 7. Insulin gene & proinsulin folding load

| Gene | Protein / function | Disease evidence (inheritance) | Direction | Beta-cell consequence | Model parameter(s) & direction | Grade | Provenance |
|---|---|---|---|---|---|---|---|
| **INS** | (Pre)proinsulin | PNDM4 (AD misfolding + AR deficiency, OMIM:618858); MODY10 (OMIM:613370); IDDM2/T1D; hyperproinsulinaemia (OMIM:616214) | **Dominant misfolding (e.g. C96Y/Akita)** -> ER-stress beta-cell loss; **biallelic null** -> deficiency; promoter/VNTR -> T1D risk | Misfolded proinsulin jams ER -> chronic UPR -> CHOP -> apoptosis (dominant-negative on WT allele) | Dominant: `f_misfold` up sharply + `J_syn(functional)` down; null allele: `J_syn` down | A | `[SOURCED-FILE HPO]`; Akita C96Y het, onset, Chop-rescue `[SOURCED-SEARCH: Oyadomari 2002; Munich C95S]`; PNDM median dx 9 wk `[SOURCED-SEARCH: Stoy/Edghill 2007 PNAS]` |

---

## 8. ER folding / UPR (PERK, IRE1, ATF6, CHOP, ISR)

| Gene | Protein / function | Disease evidence (inheritance) | Direction | Beta-cell consequence | Model parameter(s) & direction | Grade | Provenance |
|---|---|---|---|---|---|---|---|
| **EIF2AK3 (PERK)** | ER-stress kinase, phosphorylates eIF2alpha (translational attenuation) | Wolcott-Rallison syndrome (AR, OMIM:226980; neonatal DM + reduced beta cells) | Biallelic LoF | No translational brake under ER stress -> beta-cell apoptosis; proliferation defect | remove PERK arm: `GADD34`-equivalent attenuation lost -> `f_misfold` effective up, apoptosis up | A | `[SOURCED-FILE HPO: reduced pancreatic beta cells]`; Perk-KO beta-cell loss `[SOURCED-SEARCH]` |
| **EIF2S1 (eIF2alpha)** | Translation initiation; Ser51 phospho-switch | (model: S51A knock-in) | Reduced phospho-eIF2alpha | Can't attenuate translation on HFD -> ER distension, proinsulin trafficking defect, fewer granules, obesity+diabetes (het S51A) | `GADD34`/attenuation node; impaired -> `f_misfold` up, `N_gran` down | A/B | `[SOURCED-SEARCH: Scheuner 2005 Nat Med; Back 2009]` |
| **EIF2S3** | eIF2gamma | MEHMO syndrome (XLR, OMIM:300148) | LoF | Translation initiation defect; beta-cell dysfunction | `J_syn`/ISR node down | A | `[SOURCED-FILE HPO]` |
| **EIF2B1** | eIF2B subunit (guanine exchange for eIF2) | PNDM (de novo AD; De Franco 2020) + vanishing white matter (AR, OMIM:603896) | **De novo missense -> eIF2B insensitive to eIF2-P** | Unregulated UPR despite stress signal -> beta-cell death; hepatitis episodes | ISR feedback node broken -> apoptosis up under load | A/B | `[SOURCED-SEARCH: De Franco 2020 Diabetes]`; VWM AR `[SOURCED-FILE HPO]` |
| **PPP1R15B (CReP)** | eIF2alpha phosphatase (constitutive) | Microcephaly + impaired glucose metab (AR, OMIM:616817) | LoF -> **increased** eIF2alpha-P | Dysregulated eIF2alpha-P (opposite of PERK loss) is also deleterious to beta cells | attenuation node over-active -> `J_syn` chronically down | A | `[SOURCED-FILE HPO]`; eIF2alpha-P balance `[SOURCED-SEARCH]` |
| **DNAJC3 (p58IPK)** | ER co-chaperone / PERK inhibitor | Ataxia+deafness+DM (AR, OMIM:616192, T1DM 5/5) | Biallelic LoF | Loss of chaperone -> beta-cell loss | folding capacity (`BiP`-partner) down -> `f_misfold` up | A | `[SOURCED-FILE HPO]` |
| **ATF6** | UPR branch TF (ER-membrane, Golgi-cleaved) | Achromatopsia (AR, OMIM:616517) — retina; beta-cell adaptive UPR | LoF of adaptive arm | Loss of adaptive chaperone induction -> less folding reserve | `ATF6n` induction down -> folding capacity down | B | `[SOURCED-FILE HPO]` (eye disease; beta role inferred) |
| **ERN1 (IRE1alpha)** | UPR kinase/RNase -> XBP1 splicing | no clean monogenic DM | Hyper- or hypo-activity both harmful | Adaptive (XBP1s) vs terminal (RIDD, apoptosis) depending on duration | `XBP1s` node; chronic hyperactivity -> RIDD -> `J_syn` down, apoptosis | B | `[RECALLED: Han 2009]` |
| **XBP1** | UPR TF (spliced) | T2D polygenic entry | Reduced adaptive capacity | Chaperone/ERAD gene induction | folding capacity up-regulator; down -> `f_misfold` up | C | `[SOURCED-FILE HPO polygenic]` |
| **DDIT3 (CHOP)** | Pro-apoptotic UPR TF | no human monogenic DM; **mouse rescue node** | GoF-equivalent (induction) is pro-death | Executioner of ER-stress apoptosis; downregulates SERCA & BCL2, raises ROS | `CHOP` node -> apoptosis up, `s_SERCA` down, `AOX` down. **Deletion rescues** (Akita, db/db) | A(mech) | `[SOURCED-SEARCH: Oyadomari 2002; Song 2008 — Chop-KO improves beta-cell function & reduces oxidative damage]` |
| **HSPA5 (BiP/GRP78)** | Master ER chaperone, UPR sensor-keeper | no monogenic DM | Reduced capacity | Core folding buffer; titration sets UPR activation | `BiP`/folding-capacity directly | B | `[RECALLED]` (no HPO disease) |
| **WFS1 (wolframin)** | ER membrane protein; **negatively regulates ATF6 via HRD1-proteasome**; ER Ca | Wolfram syndrome 1 (AR, OMIM:222300, DM 20/20); Wolfram-like (AD, OMIM:614296); DFNA6 deafness | Biallelic LoF -> juvenile DM + optic atrophy; het -> milder/risk | Loss -> chronic ATF6 hyperactivity + raised cytosolic Ca + calpain-2 -> beta-cell apoptosis | `ATF6n` disinhibited (up, chronic) + `Ca_cyt` up (calpain) -> apoptosis; folding reserve down | A | `[SOURCED-FILE HPO]`; ATF6/HRD1 `[SOURCED-SEARCH: Fonseca 2010]`; calpain-2/Ca `[SOURCED-SEARCH: Lu 2014 PNAS]`; DM onset median ~6 yr `[SOURCED-SEARCH: WFS registries]` |
| **CISD2 (ERIS)** | ER/mito-contact protein; negative regulator of calpain-2 | Wolfram syndrome 2 (AR, OMIM:604928, DM 16/16) | Biallelic LoF | ER-mito Ca / autophagy defect -> beta-cell loss | `Ca_cyt`/mito-contact -> apoptosis; autophagy down | A | `[SOURCED-FILE HPO]`; CISD2-calpain `[SOURCED-SEARCH]` |
| **MANF** | ER-stress-regulated neurotrophic/ER-homeostasis factor | Diabetes+deafness+dev delay (AR, OMIM:620651) | Biallelic LoF | Mild ER stress + impaired insulin processing; failure under metabolic load | folding/repair capacity down -> `f_misfold` up under high `J_syn` | A/B | `[SOURCED-FILE HPO]`; hESC-beta KO `[SOURCED-SEARCH: Montaser 2021 Diabetes]` |
| **SEC61A1** | ER translocon channel | CVID/neutropenia/kidney (AD, OMIM:620670) — beta-cell translocation role | LoF | Proinsulin translocation / ER Ca leak | translocation -> `J_syn(functional)` down; `ER_leak` up `[ASSUMED]` | C | `[SOURCED-FILE HPO]` (no DM tag) |
| **YIPF5** | ER-to-Golgi trafficking | Microcephaly+epilepsy+DM-2 (AR, OMIM:619278, DM 6/6) | Biallelic LoF | **Proinsulin retained in ER -> ER stress -> apoptosis** (secretion machinery intact) | ER->Golgi export term down -> ER proinsulin load up -> `f_misfold`/stress up | A | `[SOURCED-FILE HPO]`; mechanism `[SOURCED-SEARCH: De Franco 2020 JCI]` |
| **IER3IP1** | ER-Golgi trafficking (MEDS) | Microcephaly+epilepsy+DM (AR, OMIM:614231, DM 2/2) | Biallelic LoF | ER stress -> neonatal beta-cell loss | as YIPF5 (trafficking/stress) | A | `[SOURCED-FILE HPO]` |
| **CNOT1** | CCR4-NOT; beta-cell mRNA | Pancreatic agenesis/neonatal DM with neuro (AD de novo) | LoF/dominant | Beta-cell development + ER stress | developmental `B0` down `[ASSUMED]` | B | `[SOURCED-SEARCH: De Franco neonatal-DM gene list]` |

---

## 9. ERAD / proteostasis / autophagy

| Gene | Protein / function | Disease evidence (inheritance) | Direction | Beta-cell consequence | Model parameter(s) & direction | Grade | Provenance |
|---|---|---|---|---|---|---|---|
| **SEL1L** | ERAD adaptor (with HRD1/SYVN1) | neurodev disorders (AR/AD) | LoF | ERAD failure -> misfolded-protein accumulation; proinsulin degradation impaired | ERAD flux down -> `f_misfold` effective up | B | `[SOURCED-FILE HPO]`; SEL1L-HRD1 beta cell `[RECALLED: Sun 2015]` |
| **SYVN1 (HRD1)** | ERAD E3 ligase; degrades ATF6 (with WFS1) | — | LoF | ERAD + ATF6 turnover | ERAD flux down; `ATF6n` up | C | `[RECALLED]` |
| **ATG7 / ATG5** | Core autophagy | ATG7: ataxia (AR, OMIM:619422) | LoF | Beta-cell autophagy clears damaged mito/aggregates; loss -> accumulation, death | `Aut` flux down -> `Md`/aggregate up -> apoptosis | B | `[SOURCED-FILE HPO]`; beta-Atg7-KO `[RECALLED: Ebato 2008; Jung 2008]` |
| **SQSTM1 (p62)** | Autophagy receptor | — | — | Selective autophagy/aggregate clearance | `Aut` selectivity `[ASSUMED]` | D | `[RECALLED]` |
| **CLEC16A** | Mitophagy regulator (binds NRDP1 -> Parkin) | **T1D GWAS** (and MS); islet-protective | Risk allele -> altered splicing / reduced function | Impaired mitophagy -> abnormal mito, low O2 consumption/ATP -> secretion defect | `Aut`(mitophagy) down -> `Md` up, `J_ATP` down | B | `[SOURCED-SEARCH: Soleimanpour 2014 Cell]` |
| **PINK1 / PRKN (Parkin)** | Mitophagy (damaged-mito tagging) | Parkinson (AR) | LoF | Mitophagy; Parkin is downstream of CLEC16A axis | `Aut`(mitophagy) down -> `Md` up | C | `[SOURCED-FILE HPO]` (PD, beta role inferred) |

---

## 10. Oxidative-stress defence (why beta cells are fragile)

| Gene | Protein / function | Disease evidence (inheritance) | Direction | Beta-cell consequence | Model parameter(s) & direction | Grade | Provenance |
|---|---|---|---|---|---|---|---|
| **TXNIP** | Thioredoxin-interacting protein; glucose-induced, pro-oxidant/pro-apoptotic | no monogenic DM; **mouse rescue node** | Induction (by glucose/ER stress) is pro-death | Glucotoxic apoptosis (mito pathway); **deletion raises beta-cell mass & protects** (ob/ob ~3x mass; STZ ~50x less apoptosis) | `TXNIP` node up with `G`/stress -> apoptosis up; **knockout = strong protective** | A(mech) | `[SOURCED-SEARCH: Chen 2008 FASEB; Shalev reviews; Masson 2009 caveat]` |
| **NFE2L2 (NRF2)** | Master antioxidant TF | immunodef/dev (AD gain, OMIM:617744) | Loss -> low antioxidant; constitutive gain also abnormal | Induces GPx/SOD/catalase; central to `AOX` | `AOX` capacity up-regulator; LoF -> `AOX` down | B | `[SOURCED-FILE HPO]`; beta NRF2 `[RECALLED]` |
| **GPX1** | Glutathione peroxidase 1 | GPx deficiency (AR, OMIM:614164) | LoF | Beta cells have very low GPx (already fragile) -> H2O2 handling | `AOX`(GPx) down | B | `[SOURCED-FILE HPO]` |
| **SOD2** | Mito superoxide dismutase | T2D polygenic entry | Reduced | Mito ROS detox | `AOX`(SOD2) down | C | `[SOURCED-FILE HPO polygenic]` |
| **SOD1 / CAT** | Cytosolic SOD / catalase | — | — | Beta cells have low catalase (fragility) | `AOX` components | C/D | `[RECALLED: Lenzen 1996 low antioxidant enzymes]` |
| **GLRX / TXN2 / PRDX** | Redox buffers | — | — | Redox buffering | `AOX` components `[ASSUMED]` | D | `[RECALLED]` |

---

## 11. Apoptosis regulators (the BCL-2 rheostat & effectors)

| Gene | Protein / function | Disease evidence | Direction | Beta-cell consequence | Model parameter(s) & direction | Grade | Provenance |
|---|---|---|---|---|---|---|---|
| **BCL2L11 (BIM)** | BH3-only pro-apoptotic activator | no monogenic DM; **rescue node** | Induction pro-death (downstream of ER+oxidative stress, JNK) | Executes glucotoxic/ER-stress/cytokine death; **deletion protects** islets; higher in human T2D islets | `BIM` in rheostat up -> apoptosis up; KO = protective | A(mech) | `[SOURCED-SEARCH: Wali 2014 Cell Death Dis; Ren 2014 (Pdx1) Diabetes]` |
| **BBC3 (PUMA)** | BH3-only pro-apoptotic | rescue node | Induction pro-death | With BIM mediates glucotoxic/oxidative death; **Bim+Puma KO** protects vs rotenone-ROS | `PUMA` up -> apoptosis up; KO protective | A(mech) | `[SOURCED-SEARCH: Wali 2014; Ren 2014]` |
| **HRK (DP5)** | BH3-only | — | Induction pro-death (cytokine/ER stress) | Beta-cell apoptosis contributor | `HRK` in rheostat up | C | `[RECALLED: Gurzov 2009]` |
| **BCL2** | Anti-apoptotic | — | Loss pro-death; overexpression protective | Buffers BH3-only; overexpression reduces glucotoxic death | `BCL2` buffer up = protective | B | `[SOURCED-SEARCH: Wali 2014 (Bcl2 overexpression protective)]` |
| **BCL2L1 (BCL-XL)** | Anti-apoptotic | — | — | Survival buffer (TXNIP-KO raises via Akt/Bcl-xL) | `BCL2L1` buffer | B | `[SOURCED-SEARCH: TXNIP mechanism]` |
| **MCL1** | Anti-apoptotic (short-lived; PERK-attenuation-sensitive) | — | Loss pro-death | **Links translational attenuation to survival**: PERK over-attenuation lowers MCL1 -> priming | `MCL1` buffer; falls when `J_syn`/translation attenuated | B | `[RECALLED: Allagnat 2011]` |
| **BAX / BAK1** | Pro-apoptotic effectors (MOMP) | — | — | Mitochondrial pore -> cytochrome c; Bax-KO reduces killing | effector gate: open -> apoptosis commit | B | `[SOURCED-SEARCH: Wali 2014 (Bax deficiency protective)]` |
| **CASP3 / CASP9 / CASP8** | Executioner / initiator caspases | — | — | Apoptosis execution (validation vs EARM/Legewie) | caspase switch (see stress file §7) | B | `[RECALLED]` |
| **XIAP / BIRC5** | Caspase inhibitors | — | — | Survival; XIAP overexpression protective in islet tx | caspase-inhibition buffer | C | `[RECALLED]` |
| **TP53** | Tumour suppressor; stress apoptosis/senescence | pancreatic cancer (AD) | — | Senescence/apoptosis under DNA damage/stress | couples `OxDamage` -> apoptosis/senescence | C | `[SOURCED-FILE HPO]` |

---

## 12. Cell-cycle / proliferation (mass regulation)

| Gene | Protein / function | Disease evidence (inheritance) | Direction | Beta-cell consequence | Model parameter(s) & direction | Grade | Provenance |
|---|---|---|---|---|---|---|---|
| **CDKN2A/CDKN2B (p16INK4a/p15)** | CDK inhibitors (locus **CDKN2A-B/ANRIL**) | strong T2D GWAS (9p21); melanoma (CDKN2A) | Risk allele -> altered expression -> reduced replicative capacity | Limits beta-cell proliferation/regeneration; ageing | `k_rep` ceiling down (risk allele) | B/C | `[SOURCED-FILE HPO]`; 9p21 beta proliferation `[RECALLED: Pal 2016]` |
| **CDK4** | Cyclin-dependent kinase | microcephaly (AR, OMIM:621507); mouse Cdk4-null | LoF -> insulin-deficient diabetes, beta-cell hypoplasia | Required to establish/maintain beta-cell number | `k_rep` down (strong) | A/B | `[SOURCED-SEARCH: Rane 1999 via later refs]`; HPO microcephaly `[SOURCED-FILE]` |
| **CDK6** | Cyclin-dependent kinase | microcephaly (AR, OMIM:616080) | LoF | Beta-cell replication (human-relevant) | `k_rep` down | B | `[SOURCED-FILE HPO]` |
| **CCND2 (cyclin D2)** | D-cyclin, partners CDK4 | megalencephaly (AD GoF, OMIM:615938) | Loss -> less proliferation (mouse); human beta-cell D-cyclin | Major beta-cell D-cyclin; IRS2-KO failure partly via loss of cyclin D2 | `k_rep` down (loss) | B | `[SOURCED-FILE HPO]`; beta role `[SOURCED-SEARCH: linked to IRS2/CDK4]` |
| **CDKN1C (p57KIP2)** | CDK inhibitor; **imprinted (11p15), linked to KCNQ1OT1** | Beckwith-Wiedemann (AD, neonatal hypoglycaemia); focal HI | Loss -> overgrowth/HI; gain -> restrained proliferation | Imprinted brake on beta-cell proliferation; focal HI from paternal-UPD | `k_rep` brake; couples to KCNQ1 imprinting | B | `[SOURCED-FILE HPO]` |
| **DYRK1A** | Kinase; NFAT pathway; beta-cell proliferation driver | ID (AD haploinsufficiency, OMIM:614104) | **Haploinsufficiency -> reduced beta-cell mass**; inhibition -> human beta proliferation | Dyrk1a+/- mice: glucose intolerance, low beta-cell mass/proliferation | `k_rep` down (haploinsufficient); DYRK1A inhibitors raise it | A/B | `[SOURCED-SEARCH: Rachdi 2014]`; HPO ID `[SOURCED-FILE]` |
| **MEN1 (menin)** | Tumour suppressor; restrains proliferation | MEN1 (AD, OMIM:131100, insulinoma/hypoglycaemia) | LoF -> insulinoma (hypersecretion/hyperplasia) | Brake on beta-cell proliferation; loss -> insulinoma | `k_rep` brake; LoF -> `k_rep` up (tumour) | A | `[SOURCED-FILE HPO]` |
| **CDK4 regulators: RB1, E2F1** | Rb/E2F axis | — | — | Cell-cycle gate | `k_rep` gate `[ASSUMED]` | D | `[RECALLED]` |

---

## 13. Transcription factors / beta-cell identity & development

| Gene | Protein / function | Disease evidence (inheritance) | Direction | Beta-cell consequence | Model parameter(s) & direction | Grade | Provenance |
|---|---|---|---|---|---|---|---|
| **HNF1A** | TF (MODY3) | MODY3 (AD, OMIM:600496); T2D (incl. E508K); rare hepatic adenoma | **Het LoF/dominant-negative -> progressive** beta-cell dysfunction | Declining secretory capacity with age; sulfonylurea-sensitive; low renal glucose threshold | `Id`/secretory-program term declining with time -> `J_syn`,`k_exo` down progressively | A | `[SOURCED-FILE HPO]`; penetrance ~63%@25,79%@35, SU-sensitive `[SOURCED-SEARCH]`; PRS modifies onset `[SOURCED-SEARCH: 2025 Nat Metab; Diabetologia 2021/2022]` |
| **HNF4A** | Nuclear receptor TF (MODY1) | MODY1 (AD, OMIM:125850); Fanconi+MODY (OMIM:616026); T2D | Het LoF; neonatal **macrosomia + transient hyperinsulinism** then later diabetes | Biphasic: fetal/neonatal hypersecretion -> progressive failure; SU-sensitive | `Id`/program term; early `k_exo` up then progressive down | A | `[SOURCED-FILE HPO]`; macrosomia/neonatal HI `[SOURCED-SEARCH]` |
| **HNF1B** | TF (MODY5) | RCAD / renal cysts + DM (AD, OMIM:137920; MODY 10/13; pancreatic hypoplasia 5/6) | Het LoF / 17q12 del | Pancreatic hypoplasia + beta-cell dysfunction (reduced mass + function) | `B0` (developmental mass) down + `Id` program down | A | `[SOURCED-FILE HPO]` |
| **PDX1** | Master beta-cell TF | Pancreatic agenesis (AR biallelic, OMIM:260370); MODY4 (AD het, OMIM:606392); T2D | Biallelic null -> agenesis; het -> MODY4/T2D risk | Dose-dependent: identity, insulin/GK transcription, survival; low Pdx1 -> BIM/PUMA/Nix death | `Id` + `J_syn` + (via BH3-only) survival; het ~0.5x program | A | `[SOURCED-FILE HPO]`; Pdx1-Irs2 & Pdx1-Bim/Puma/Nix crosses `[SOURCED-SEARCH: Kushner 2002; Ren 2014]` |
| **NEUROD1 (BETA2)** | bHLH TF | MODY6 (AD, OMIM:606394); PNDM (AR biallelic); T2D | Het LoF (MODY, reduced penetrance); biallelic -> PNDM+neuro | Insulin transcription + identity | `Id`/`J_syn` down | A | `[SOURCED-FILE HPO]`; ClinGen supports NEUROD1 on burden `[SOURCED-SEARCH]` |
| **PAX4** | Islet TF | MODY9 (AD, OMIM:612225) / ketosis-prone T2D; **ClinGen REFUTED as classic MODY** | Variants; disputed monogenic status | Endocrine specification; disputed causal weight | `Id`/`B0` modifier (low confidence) | C | `[SOURCED-FILE HPO]`; **REFUTED** `[SOURCED-SEARCH: ClinGen MDEP]` |
| **KLF11** | Krüppel-like TF | listed MODY7 (OMIM:610508); **ClinGen REFUTED** | — | Historically "MODY7"; evidence does not support | drop or `D`-grade modifier | D | `[SOURCED-FILE HPO]`; **REFUTED** `[SOURCED-SEARCH: ClinGen MDEP; Laver 2022]` |
| **BLK** | B-lymphocyte kinase | listed MODY11 (OMIM:613375); **ClinGen REFUTED** | — | Not supported as beta-cell MODY gene | drop / `D` | D | `[SOURCED-FILE HPO]`; **REFUTED** `[SOURCED-SEARCH]` |
| **APPL1** | Adaptor (adiponectin/Akt signalling) | listed MODY14 (OMIM:616511); **ClinGen questioned/limited** | — | Insulin-signalling adaptor; MODY status doubtful | `D` modifier | D | `[SOURCED-FILE HPO]`; limited/doubted `[SOURCED-SEARCH]` |
| **CEL** | Carboxyl-ester lipase (acinar; VNTR) | MODY8 + exocrine dysfunction (AD, OMIM:609812) | VNTR frameshift (protein misfolding/aggregation) -> acinar then endocrine | Primarily exocrine; secondary beta-cell effect | `B0`/exocrine-crosstalk `[ASSUMED]` | B | `[SOURCED-FILE HPO]` |
| **RFX6** | TF, endocrine development + incretin | Mitchell-Riley (AR, OMIM:615710, DM 10/10, pancreatic hypoplasia); **MODY (AD het PTV, reduced penetrance)** | Biallelic -> neonatal DM+intestinal atresia; het PTV -> low-penetrance MODY with reduced GIP | Endocrine specification; het reduces secretion/incretin | `B0` down (biallelic); `Id`/incretin (het) | A | `[SOURCED-FILE HPO]`; het-PTV MODY, low penetrance `[SOURCED-SEARCH]` |
| **GATA6** | TF | Pancreatic agenesis + CHD (AD, OMIM:600001, pancreatic hypoplasia) | Het LoF de novo -> agenesis spectrum (variable, to adult-onset) | Pancreas development; dosage-sensitive in human (not mouse het) | `B0` down (variable) | A | `[SOURCED-FILE HPO]`; het de novo 56% of agenesis `[SOURCED-SEARCH]` |
| **GATA4** | TF | mostly cardiac (AD); with GATA6 redundant in pancreas | Het; redundancy with GATA6 | Pancreas progenitor proliferation (double-KO -> agenesis in mouse) | `B0` down (with GATA6) | B | `[SOURCED-FILE HPO]`; Gata4/6 redundancy `[SOURCED-SEARCH: Xuan 2012]` |
| **PTF1A** | TF (+ distal enhancer) | Pancreatic+cerebellar agenesis (AR, OMIM:609069); enhancer variants -> isolated pancreatic agenesis (OMIM:615935) | Biallelic LoF (coding or enhancer) | Pancreas specification | `B0` -> ~0 (agenesis) | A | `[SOURCED-FILE HPO]` |
| **NKX2-2** | TF | Neonatal DM with neuro (AR) | Biallelic LoF | Beta-cell identity/specification | `Id`/`B0` down | A | `[SOURCED-SEARCH: neonatal-DM gene list]` (no HPO DM row in parse) |
| **NKX6-1** | Beta-cell identity TF | (model; rare human) | LoF | Maintains beta identity (vs delta) | `Id` maintenance | B | `[RECALLED: Taylor 2013]` |
| **MNX1 (HLXB9)** | TF | Currarino (AD); neonatal DM (AR biallelic) | Biallelic LoF -> PNDM | Beta-cell development | `B0`/`Id` down | A | `[SOURCED-FILE HPO]` (Currarino) + neonatal-DM list `[SOURCED-SEARCH]` |
| **NEUROG3 (NGN3)** | Pro-endocrine master TF | Congenital malabsorptive diarrhoea + DM (AR, OMIM:610370) | Biallelic LoF (hypomorphic) | Loss of all islet endocrine cells (dose-dependent) | `B0` -> near 0 (endocrine progenitors) | A | `[SOURCED-FILE HPO]` |
| **GLIS3** | TF | Neonatal DM + congenital hypothyroidism (AR, OMIM:610199); **T1D + T2D + fasting-glucose GWAS** | Biallelic -> NDM; common variants -> T1D/T2D | **Shared T1D/T2D beta-cell fragility node**; regulates insulin + modulates BIM splicing (apoptosis) | `B0`/`Id` down + apoptosis sensitivity up (BIM splicing) | A | `[SOURCED-FILE HPO]`; T1D/T2D fragility `[SOURCED-SEARCH: Dooley 2016; Eizirik GLIS3-Bim]` |
| **MAFA** | Mature-beta TF | Insulinomatosis + DM (AD, OMIM:147630, S64F) | **S64F GoF (protein stabilised)** -> insulinomatosis or diabetes (sex-biased) | Loss of phospho-degradation -> MAFA accumulation; paradoxical DM vs tumour | `Id`/`J_syn` dysregulation; GoF stabilised MAFA | A/B | `[SOURCED-FILE HPO]`; S64F stability `[SOURCED-SEARCH: Iacovazzo 2018 PNAS]` |
| **MAFB** | Islet TF (dev; alpha/beta) | Duane/osteolysis (AD) — not DM in HPO | — | Developmental islet TF (human beta uses MAFB longer) | `B0`/`Id` dev term | C | `[SOURCED-FILE HPO]` (no DM) |
| **FOXA2 (HNF3beta)** | Pioneer TF | (upstream of PDX1; HI in mouse) | LoF | Activates Pdx1; identity | `Id`/`J_syn` upstream term | C | `[RECALLED]` |
| **FOXA1** | Pioneer TF | — | — | Redundant with FOXA2 | `Id` upstream | D | `[RECALLED]` |
| **ISL1, INSM1, RFX3, PAX6, ARX, NKX2-2, ONECUT1, FOXO1, MYT1** | Islet developmental/identity TFs | ONECUT1: syndromic DM (AR) + T2D common variants; PAX6: aniridia (AD, glucose intolerance) | LoF (mostly developmental) | Specification, identity maintenance; ARX=alpha fate, PAX6=islet | `B0`/`Id` developmental terms | B-D | `[SOURCED-FILE HPO]`; ONECUT1 `[SOURCED-SEARCH: Philippi 2021]` |
| **FOXO1** | TF; stress-responsive; identity-protection vs dedifferentiation | (model) | Nuclear FOXO1 drives dedifferentiation under stress; Foxo1-KO worsens | **Dedifferentiation switch**; Foxo1 haploinsufficiency rescues Irs2-/- (via Pdx1) | `Id`<->`Id_dediff` switch; couples IRS2/Pdx1 | B | `[SOURCED-SEARCH: Kitamura 2002; Talchai 2012 recalled]` |

---

## 14. Incretin / GPCR signalling

| Gene | Protein / function | Disease evidence | Direction | Beta-cell consequence | Model parameter(s) & direction | Grade | Provenance |
|---|---|---|---|---|---|---|---|
| **GLP1R** | GLP-1 receptor (Gs) | T2D GWAS (missense effector); drug target | Risk missense -> reduced signalling | Potentiates GSIS (cAMP) + survival/proliferation | cAMP->`k_exo` amplification + `k_rep` up; risk -> down | B | `[RECALLED/SOURCED-SEARCH effector]`; HPO none |
| **GIPR** | GIP receptor | T2D GWAS effector | Risk allele altered signalling | Incretin potentiation | cAMP amplification modifier | B | `[RECALLED]` |
| **GCGR** | Glucagon receptor | Mahvash (AR, OMIM:619290, alpha-cell hyperplasia) | Biallelic LoF | Mostly alpha; islet feedback | paracrine modifier `[ASSUMED]` | C | `[SOURCED-FILE HPO]` |
| **ADCY5** | Adenylate cyclase 5 | T2D + birth-weight + fasting-glucose GWAS (islet effector) | Risk allele -> reduced islet ADCY5 expression | cAMP generation -> amplifying pathway/secretion | `cAMP`->`k_exo`; risk -> down | B | `[SOURCED-FILE HPO]`; islet effector `[SOURCED-SEARCH]` |
| **MTNR1B** | Melatonin receptor 1B (Gi) | strong T2D + fasting-glucose GWAS | **Risk (G) allele raises islet MTNR1B expression -> reduced insulin secretion** | Gi inhibition of cAMP; melatonin suppresses secretion | `cAMP` down / secretion down (risk allele up-expression) | B | `[SOURCED-SEARCH: MTNR1B rs10830963 raises islet expression, lowers secretion]` |
| **ADRA2A** | Alpha-2A adrenoceptor (Gi) | T2D-assoc (overexpression) | Risk -> overexpression -> suppressed secretion | Gi suppression of exocytosis | secretion suppression term | C | `[RECALLED: Rosengren 2010]` |
| **FFAR1 (GPR40) / GPR119** | Lipid/incretin GPCRs | drug targets | — | FA-amplified secretion | `k_exo` amplification `[ASSUMED]` | D | `[RECALLED]` |
| **CASR, SSTR2** | Ca-sensing / somatostatin receptors | — | — | Paracrine/autocrine tone | secretion modifiers | D | `[RECALLED]` |

---

## 15. Insulin/IGF signalling within the beta cell (survival & mass)

| Gene | Protein / function | Disease evidence (inheritance) | Direction | Beta-cell consequence | Model parameter(s) & direction | Grade | Provenance |
|---|---|---|---|---|---|---|---|
| **IRS2** | Insulin-receptor substrate 2 | T2D polygenic; mouse Irs2-KO | LoF -> beta-cell failure | **Key beta-cell survival/mass gene**; Irs2-KO -> beta-cell failure (via Pdx1 loss, FoxO1) | `k_rep` down + survival down; couples Pdx1/FoxO1 | B | `[SOURCED-FILE HPO]`; Irs2-Pdx1-FoxO1 axis `[SOURCED-SEARCH: Kushner 2002; Kitamura 2002]` |
| **IRS1** | Insulin-receptor substrate 1 | T2D GWAS | Risk | More peripheral; some beta-cell signalling | survival/secretion modifier | C | `[SOURCED-FILE HPO polygenic]` |
| **INSR** | Insulin receptor | Donohue/Rabson-Mendenhall (AR, OMIM:246200); type A IR (AD); familial HI-5 (AD, OMIM:609968) | Biallelic LoF -> severe IR + beta-cell stress; some GoF -> HI | Autocrine insulin signalling for survival/secretion; severe LoF drives compensatory hypersecretion then failure | beta `INSR` autocrine -> survival; plus organism `Si` down | B | `[SOURCED-FILE HPO]` |
| **AKT2** | Kinase, survival | Hypoinsulinaemic hypoglycaemia (AD GoF, OMIM:240900); T2D (LoF, IR) | GoF -> hypoglycaemia; LoF -> IR/diabetes | Survival/proliferation + peripheral IR | survival + `k_rep`; organism `Si` | B | `[SOURCED-FILE HPO]` |
| **PIK3R1** | PI3K regulatory subunit | SHORT syndrome (AD, OMIM:269880, IR) | LoF -> IR | PI3K signalling (survival) + peripheral IR | survival modifier + `Si` down | C | `[SOURCED-FILE HPO]` |
| **PTEN / TSC1 / TSC2 / MTOR / STK11** | PI3K-mTOR brakes/drivers | Cowden/TSC/Peutz-Jeghers; mTOR Smith-Kingsmore (hypoglycaemia) | Loss of brake -> proliferation/overgrowth (hypoglycaemia); mTOR hyperactivity | mTOR sets growth vs stress; chronic activation can exhaust | `k_rep` up (brake loss) but chronic stress; `J_syn` up | C | `[SOURCED-FILE HPO]` |
| **FOXO1** | (see §13 — dedifferentiation switch downstream of IRS2) | | | | | | |

---

## 16. tRNA modification / translation (proinsulin synthesis fidelity)

| Gene | Protein / function | Disease evidence (inheritance) | Direction | Beta-cell consequence | Model parameter(s) & direction | Grade | Provenance |
|---|---|---|---|---|---|---|---|
| **TRMT10A** | tRNA m1G9 methyltransferase | Microcephaly + impaired glucose metab-1 (AR, OMIM:616033, DM 3/3 + HI 3/3) | Biallelic LoF | tRNA hypomodification -> beta-cell dysfunction + apoptosis | translation fidelity -> `f_misfold` up / `J_syn` down | A | `[SOURCED-FILE HPO]` |
| **CDKAL1** | (see §2 — tRNA-Lys ms2t6A, proinsulin mistranslation) | | | | | | |
| **NARS2 / LARS2 / TARS2 / EEF1A2 / EIF2A** | Mt/cyto aminoacyl-tRNA synthetases & translation factors | NARS2/LARS2/TARS2 mito syndromes (AR); EEF1A2 neuro | LoF | Translation capacity; some with DM | `J_syn`/translation capacity down `[ASSUMED]` | C/D | `[SOURCED-FILE HPO]` |
| **ZNF808** | Primate-specific KRAB-ZnF; silences transposable elements in pancreas dev | Pancreatic agenesis-3 (AR, OMIM:620991, pancreas aplasia 15/15) | Biallelic LoF -> TE de-repression -> agenesis | Pancreas progenitor fate (exocrine+endocrine) | `B0` -> ~0 | A | `[SOURCED-FILE HPO]`; mechanism `[RECALLED: De Franco 2021]` |

---

## 17. Immune-interface / cytokine signalling in the beta cell (T1D genes acting in beta cell)

> Eizirik group: >60% of T1D candidate genes are expressed in islets/beta cells and act partly beta-cell-intrinsically (innate-immunity/antiviral + apoptosis). `[SOURCED-SEARCH: Santin & Eizirik reviews]`

| Gene | Protein / function | Disease evidence | Direction (risk allele) | Beta-cell consequence | Model parameter(s) & direction | Grade | Provenance |
|---|---|---|---|---|---|---|---|
| **PTPN2** | Phosphatase, negative regulator of IFN/JAK-STAT | T1D GWAS | Risk -> reduced PTPN2 | Knockdown **exacerbates IFN-induced apoptosis** (BAX, cyt c, caspase-3, JNK-BIM) | couples autoimmune knob `E`/IFN -> apoptosis sensitivity up | B | `[SOURCED-SEARCH: Santin/Moore]` |
| **TYK2** | JAK-family kinase, type-I IFN | T1D GWAS (+ risk from reduced antiviral) | Risk -> reduced TYK2 | Regulates beta-cell development + IFN-alpha responses; **TYK2 loss/inhibition blocks IFN-alpha MHC-I upregulation + CD8 killing** | IFN->MHC-I/antigen presentation term; TYK2 low -> less IFN-driven killing but altered dev | B | `[SOURCED-SEARCH: Chandra 2022 Nat Commun; Eizirik TYK2i]` |
| **BACH2** | TF | T1D GWAS | Risk | Regulates beta-cell apoptosis via JNK1 + crosstalk with PTPN2 | apoptosis sensitivity (with PTPN2) | B | `[SOURCED-SEARCH]` |
| **CTSH** | Cathepsin H | T1D GWAS | Risk -> reduced | Beta-cell function + apoptosis modulation | apoptosis/secretion modifier | C | `[SOURCED-SEARCH]` |
| **GLIS3** | (see §13 — shared T1D/T2D, BIM-splicing apoptosis) | | | | | | |
| **CLEC16A** | (see §9 — mitophagy) | T1D GWAS | | | | | |
| **IFIH1 (MDA5)** | dsRNA sensor, antiviral | T1D GWAS; rare LoF protective; Singleton-Merten (GoF) | Risk (common) enhances antiviral signalling; GoF -> interferonopathy | Beta-cell dsRNA response amplifies IFN/apoptosis | viral/IFN input -> apoptosis; GoF up | B | `[SOURCED-FILE HPO (GoF syndromes)]`; T1D `[SOURCED-SEARCH]` |
| **TNFAIP3 (A20)** | NF-kB negative regulator | T1D GWAS; Behcet-like (AD) | Risk -> reduced A20 | Less NF-kB brake -> more cytokine-induced death | NF-kB/`E`-input -> apoptosis up | B | `[SOURCED-FILE HPO]`; beta role `[SOURCED-SEARCH]` |
| **GSDMB / ORMDL3** | 17q21 locus (gasdermin B / sphingolipid) | T1D/autoimmune GWAS | Risk | ORMDL3 affects ER Ca/UPR; GSDMB pyroptosis | ER Ca/`UPR` + pyroptotic death `[ASSUMED]` | C/D | `[RECALLED]` (WebSearch did not return) |
| **ERBB3** | Receptor tyrosine kinase | T1D GWAS | Risk | Islet expression; antigen presentation/innate response | IFN/MHC modifier `[ASSUMED]` | C | `[SOURCED-FILE HPO (other)]` |
| **HLA class I (HLA-A/B/C), B2M, NLRC5, CIITA** | Antigen presentation machinery | T1D (HLA strongest) | Risk alleles / IFN-induced hyperexpression | **Beta-cell MHC-I hyperexpression -> CD8 recognition/killing** | IFN->MHC-I visibility term -> `E` killing efficiency | B | `[SOURCED-SEARCH: IFN/MHC-I beta cell]`; HPO immune rows `[SOURCED-FILE]` |
| **JAK1 / JAK2 / STAT1 / SOCS1 / IFNAR1 / IFNGR1** | Cytokine/IFN signalling | immune syndromes | — | IFN signal transduction in beta cell; SOCS1 brake | IFN-signal gain -> MHC-I/apoptosis; SOCS1 loss -> up | C | `[SOURCED-FILE HPO]` |
| **CXCL10, NFKB1, FAS, TNFRSF1A, IL1R1** | Chemokine/death-receptor/IL-1 | — | — | Cytokine-induced beta-cell death & immune recruitment | `E`/cytokine input -> apoptosis (IL-1 dose-response, Palmer 2014 in stress file) | C | `[RECALLED]` |
| **STAT3** | TF | Infantile multisystem autoimmunity incl. neonatal DM (AD **GoF de novo**, OMIM:615952) | GoF | Early-onset autoimmune diabetes; possible premature endocrine differentiation (mechanism uncertain) | `E` up + possible `B0` dysregulation | B | `[SOURCED-FILE HPO]`; mechanism unresolved `[SOURCED-SEARCH]` |

### 17b. Immune genes that act OUTSIDE the beta cell — flag as `out-of-cell` (do NOT map to beta-cell params)

| Gene | Why out-of-cell | Provenance |
|---|---|---|
| **FOXP3** | Treg master regulator; IPEX (XLR, OMIM:304790, T1DM). Immune-intrinsic. | `[SOURCED-FILE HPO]` |
| **LRBA** | Treg/CTLA4 trafficking; CVID+autoimmunity (AR, T1DM). | `[SOURCED-FILE HPO]` |
| **AIRE** | Thymic tolerance; APS-1 (AR/AD, T1DM). | `[SOURCED-FILE HPO]` |
| **CTLA4, PTPN22, IL2RA, ITCH, STAT5B** | T-cell tolerance/activation (T1D risk). | `[SOURCED-FILE HPO]` |

> These belong on the **organism-layer autoimmune knob `E(t)`** (set its strength), not on beta-cell state variables. The task explicitly asked to mark FOXP3 as out-of-cell; the same applies to the row above.

---

## 18. Imprinting / transient neonatal diabetes (6q24 and machinery)

| Gene | Protein / function | Disease evidence (inheritance) | Direction | Beta-cell consequence | Model parameter(s) & direction | Grade | Provenance |
|---|---|---|---|---|---|---|---|
| **PLAGL1 (ZAC) / HYMAI** | Imprinted 6q24 locus | Transient neonatal DM-1 (OMIM:601410) | Overexpression (paternal UPD/dup/hypometh) | Transient beta-cell secretory failure in infancy, remits, often relapses | transient `J_syn`/`k_exo` suppression (developmental window) | A | `[SOURCED-FILE HPO]` |
| **ZFP57** | Methylation maintenance (imprinting) | TNDM-1 with hypomethylation (AR, OMIM:601410) | Biallelic LoF -> multi-locus hypomethylation incl. 6q24 | Same TNDM phenotype via loss of imprinting control | as 6q24 | A | `[SOURCED-FILE HPO]` |

---

## 19. Syndromic / metabolic genes with beta-cell involvement (lower priority, include as scenario nodes)

| Gene | Syndrome (inheritance) | Beta-cell relevance | Map to | Grade | Provenance |
|---|---|---|---|---|---|
| **SLC19A2** | Thiamine-responsive megaloblastic anaemia (AR, OMIM:249270, DM 7/7) | Thiamine transport; beta-cell energetics | `J_ATP`/survival (thiamine-dependent) | A | `[SOURCED-FILE HPO]` |
| **SLC29A3** | Histiocytosis-lymphadenopathy (AR, T1DM 13/14) | Nucleoside transport; beta-cell loss | `B`/survival | B | `[SOURCED-FILE HPO]` |
| **DUT** | Bone-marrow failure + DM (AR, OMIM:620044, T1DM 4/4) | dUTPase; genome integrity | survival/`k_apo` | B | `[SOURCED-FILE HPO]` |
| **PCBD1** | BH4 metabolism (AR); HNF1A cofactor (dimerization cofactor) | Transient neonatal hyperphe + HNF1A-like diabetes risk | `Id`(HNF1A axis) | C | `[SOURCED-FILE HPO]` |
| **GLUD1** | Glutamate dehydrogenase | Hyperinsulinism-hyperammonaemia (AD GoF, OMIM:606762) | GoF -> leucine-sensitive HI | `J_ATP`/amplification up (GoF) | A | `[SOURCED-FILE HPO]` |
| **HADH** | 3-hydroxyacyl-CoA dehydrogenase | Hyperinsulinism (AR, OMIM:609975) | LoF -> HI (loss of GDH inhibition) | amplification up (LoF) | A | `[SOURCED-FILE HPO]` |
| **ALDOB / PGM1 / PMM2** | Fructose intolerance / CDG | AR; hypoglycaemia / CDG with hyperinsulinism (PMM2 promoter) | metabolic/secretion modifiers | C | `[SOURCED-FILE HPO]` |
| **KDM6A / KMT2D** | Kabuki syndrome (AD/XL) | Chromatin; neonatal hypoglycaemia/HI; beta-cell development | `B0`/`Id` epigenetic modifiers | C | `[SOURCED-FILE HPO]` |
| **TBC1D4** | AS160, GLUT4 trafficking | **Greenlandic p.R684Ter homozygous: T2D OR ~10**, postprandial hyperglycaemia (muscle IR) | organism `Si` down (muscle), minimal beta-cell | B | `[SOURCED-SEARCH: Moltke 2014 Nature]` |
| **PPARG, LMNA, PLIN1, AGPAT2, BSCL2, ZMPSTE24, PPP1R3A, CIDEC** | Lipodystrophy / insulin-resistance | AR/AD | organism `Si` down + lipotoxic load on beta cell | B/C | `[SOURCED-FILE HPO]` |
| **ALMS1, BBS1** | Alström / Bardet-Biedl (AR) | Ciliopathy; severe IR + beta-cell | `Si` down + secretion | C | `[SOURCED-FILE HPO]` |
| **HFE, SLC40A1, CP** | Haemochromatosis / aceruloplasminaemia | Iron overload -> beta-cell damage | `OxDamage`/survival | C | `[SOURCED-FILE HPO]` |
| **CFTR** | Cystic fibrosis (AR) | CF-related diabetes (exocrine + beta-cell) | `B0`/exocrine crosstalk | C | `[SOURCED-FILE HPO]` |
| **SIRT1** | NAD-dependent deacetylase | rare familial T2D (GoF/LoF debated); metabolic/UCP2 link | metabolic/secretion + stress-resistance modifier | C | `[RECALLED]` (no HPO DM row) |

---

## 20. T2D GWAS effector genes acting in the beta cell (secretion/mass; mostly grade C unless functional)

| Gene | Likely beta-cell role | Risk-allele direction (if known) | Map to | Grade | Provenance |
|---|---|---|---|---|---|
| **TCF7L2** | Wnt TF; strongest common T2D locus; incretin/proinsulin processing + secretion | Risk -> reduced secretion/impaired processing | `k_process`/`k_exo` down; incretin blunting | B/C | `[SOURCED-FILE HPO]`; proinsulin-processing `[SOURCED-SEARCH]` |
| **SLC30A8** | (see §6 — ZnT8, LoF protective) | | | | |
| **STARD10** | Lipid transfer; granule biogenesis/secretion | locus -> impaired secretion | `N_gran`/`k_exo` | B | `[SOURCED-SEARCH: STARD10 CRISPR impairs secretion]` |
| **ZMIZ1** | TF coactivator; exocytosis | perturbation alters exocytosis/secretion | `k_exo` | B | `[SOURCED-SEARCH]` |
| **RREB1** | Zinc-finger TF | protective allele impairs RREB1 -> **reduced insulin content** | `N_gran`/insulin content | B | `[SOURCED-SEARCH: Mattis 2023]` |
| **RBMS1** | RNA-binding; beta-cell eQTL | single-cell beta eQTL | secretion modifier | C | `[SOURCED-SEARCH: 2025 sc-eQTL]` |
| **HHEX** | TF (HHEX/IDE locus) | risk -> secretion defect | `Id`/secretion | C | `[SOURCED-FILE HPO none]`; `[RECALLED]` |
| **IGF2BP2** | RNA-binding (IMP2) | risk | translation/secretion | C | `[SOURCED-FILE HPO polygenic]` |
| **THADA** | unknown; ER-Ca/SERCA-linked | risk -> altered Ca/apoptosis | `s_SERCA`/survival | C | `[SOURCED-FILE HPO none]`; `[RECALLED: THADA-SERCA3]` |
| **CAMK1D, C2CD4A, C2CD4B** | Ca-signalling / islet | risk | Ca-signalling/secretion | C | `[RECALLED]` |
| **ARAP1/CENTD2, DGKB, ADCY5, PROX1, GIPR, GLP1R, FADS1, CRY2, MADD, SLC2A1, ANKH** | fasting-glucose / insulin-secretion loci | mixed | secretion/metabolism modifiers | C | `[RECALLED/SOURCED-SEARCH]` |
| **ISL1, PROX1, PDX1, HNF1A/B, HNF4A, NEUROD1** | (dual: monogenic + common T2D variants) | | see §13 | A/C | `[SOURCED-FILE HPO polygenic rows]` |
| **KCNQ1, KCNK16, SLC30A8, CDKAL1, TCF7L2, MTNR1B, ADCY5, G6PC2** | (dual: see their rows) | | | | |

> **Use the T2DKP tier (0.2) as the per-gene confidence weight for this whole section** once the portal table is reachable. For now these are grade C defaults with the functionally-validated ones (STARD10, ZMIZ1, RREB1, PAM) lifted to B.

---

## 21. KNOWN GENETIC INTERACTIONS / digenic / modifier evidence (validation set for the epistasis screen)

These are the empirical epistasis facts the combinatorial screen (sweep 5) should reproduce. Each is a testable constraint.

| Interaction | Observed effect | Mechanistic logic (which loop in stress-file §11) | Provenance |
|---|---|---|---|
| **INS-Akita (C96Y) + Chop(DDIT3) deletion** | Chop-KO **delays** diabetes in het Akita by ~8-10 wk | removing the CHOP apoptosis node buffers the ER loop | `[SOURCED-SEARCH: Oyadomari 2002]` |
| **Chop deletion + (db/db, HFD, eIF2alpha-S51A)** | Chop-KO improves beta-cell function, reduces oxidative damage, expands mass across models | CHOP removal breaks ER->ROS->death | `[SOURCED-SEARCH: Song 2008]` |
| **TXNIP deletion + (ob/ob, STZ)** | protects beta cells, ~3x mass (ob/ob), ~50x less apoptosis (STZ) | removes redox/mito death node | `[SOURCED-SEARCH: Chen 2008]` (caveat Masson 2009) |
| **Bim + Puma deletion (or Bcl2 OE, Bax KO) + glucotoxicity/ER stress** | marked protection from glucose/ribose/thapsigargin/rotenone killing | removes BH3-only executioners downstream of ER+oxidative stress | `[SOURCED-SEARCH: Wali 2014]` |
| **Pdx1 haploinsufficiency + Bim/Puma deletion** | Bim/Puma-KO rescues beta-cell death & glucose tolerance in Pdx1+/- HFD | low Pdx1 kills via BH3-only; remove them -> rescue | `[SOURCED-SEARCH: Ren 2014]` |
| **Pdx1 haploinsufficiency + Nix deletion** | Nix-KO normalises mass in Pdx1+/- | parallel death effector | `[SOURCED-SEARCH: 2010 JCI]` |
| **Irs2 -/- + Pdx1 transgene / Pdx1 haploinsufficiency** | Pdx1 transgene **rescues** Irs2-/- (20 mo no diabetes); Pdx1+/- **accelerates** (neonatal diabetes) | Irs2 sustains Pdx1; dose stacking | `[SOURCED-SEARCH: Kushner 2002]` |
| **Irs2 -/- + Foxo1 haploinsufficiency** | Foxo1+/- **rescues** Irs2-/- beta-cell failure (restores Pdx1, proliferation) | FoxO1 represses Pdx1; relieve it -> rescue | `[SOURCED-SEARCH: Kitamura 2002]` |
| **eIF2alpha-S51A (het) + high-fat diet** | obesity + diabetes, proinsulin ER retention, fewer granules | translational-attenuation buffer x folding load | `[SOURCED-SEARCH: Scheuner 2005]` |
| **KATP-GOF + GCK haploinsufficiency (GCK+/-)** | GCK+/- **rescues** KATP-GOF: lower glucose, delayed diabetes, preserved mass/identity | lowering glucose flux offsets excess K-ATP; workload loop | `[SOURCED-SEARCH: Yan 2022; Remedi 2005 nGK/Kir6.2]` |
| **PRS (T2D polygenic) x HNF1A / HNF4A MODY** | high T2D-PRS shifts MODY penetrance/age (HNF1A >90% clinic vs <30% population; ~3.2 yr earlier per SD) | polygenic secretory reserve modifies monogenic lesion | `[SOURCED-SEARCH: 2025 Nat Metab; Diabetologia 2021/2022]` |
| **GLIS3 / Xrcc4 x UPR load (NOD insHEL)** | beta-cell-intrinsic fragility genes worsen apoptosis/senescence under UPR stress — shared T1D/T2D | genetic fragility x stress load | `[SOURCED-SEARCH: Dooley 2016 Nat Genet]` |
| **WFS1 loss x ATF6/HRD1; x calpain-2/Ca** | WFS1 loss -> ATF6 hyperactivity + Ca/calpain-2 death (CISD2 modifies) | ER loop + Ca loop; CISD2 as modifier | `[SOURCED-SEARCH: Fonseca 2010; Lu 2014]` |
| **Digenic HNF1A + HNF4A** | double-het more severe than single in reported families (sparse, pathogenicity caveats) | two nodes of the same identity program | `[SOURCED-SEARCH: case reports]` |
| **Digenic GCK + HNF1A** | reported, phenotype not firmly established | sensor + identity | `[SOURCED-SEARCH: case reports]` |
| **PTPN2 x BACH2 (x JNK1)** | combined regulation of IFN-induced apoptosis in human beta cells | two brakes on the same IFN->apoptosis loop | `[SOURCED-SEARCH]` |

> **Why synergy is expected (from stress-file §11):** two variants hitting DIFFERENT buffers of the SAME loop (load x folding; flux x antioxidant; MCL1 x BIM; glucose x K-ATP) multiply because each buffer saturates (Hill / titration / Goldbeter-Koshland nonlinearity). Deleting a death node (CHOP, TXNIP, BIM/PUMA) is the mirror image: it rescues many independent upstream lesions, so these KO-rescues are the cleanest **negative-epistasis** validation targets.

---

## 22. Monogenic genotype -> phenotype statements quantitative enough to test the model against

(For calibrating single-gene runs before combinations. All numbers abstract-level unless `[SOURCED-FILE]`.)

| Gene / genotype | Quantitative phenotype to reproduce | Provenance |
|---|---|---|
| **GCK het LoF (MODY2)** | Stable mild fasting hyperglycaemia FPG ~5.4-8.3 mM, HbA1c ~5.8-7.6% (38-60 mmol/mol), **non-progressive**, small OGTT increment, few complications | `[SOURCED-SEARCH: Chakera 2015; Steele 2013; reviews]` |
| **GCK biallelic LoF** | Permanent neonatal diabetes (PNDM) | `[SOURCED-FILE HPO OMIM:606176]` |
| **GCK GoF** | Familial hyperinsulinaemic hypoglycaemia | `[SOURCED-FILE HPO OMIM:602485]` |
| **KCNJ11/ABCC8 activating** | PNDM, mostly transferable to sulfonylureas (~90%), success depends on mutation + diabetes duration | `[SOURCED-SEARCH: Pearson 2006; Bowman 2016]` |
| **KCNJ11/ABCC8 LoF** | Congenital hyperinsulinism (neonatal hypoglycaemia); dominant forms variable; some -> insulinopenic diabetes later (one case ~10 yr) | `[SOURCED-SEARCH]` + `[SOURCED-FILE HPO]` |
| **KCNK16 L114P (GoF)** | MODY / transient neonatal diabetes + adult glucose dyshomeostasis | `[SOURCED-SEARCH: Graff 2021; Nakhe 2024]` |
| **HNF1A het (MODY3)** | Progressive; penetrance ~63% by 25, ~79% by 35; SU-sensitive; low renal glucose threshold; PRS modifies onset | `[SOURCED-SEARCH]` |
| **HNF4A het (MODY1)** | Macrosomia + transient neonatal hyperinsulinism, later progressive diabetes; SU-sensitive; R114W lower penetrance | `[SOURCED-SEARCH]` |
| **HNF1B het (MODY5)** | Renal cysts + diabetes + pancreatic hypoplasia (reduced mass) | `[SOURCED-FILE HPO OMIM:137920]` |
| **INS C96Y/Akita (het, dominant)** | ER-stress beta-cell loss; mouse onset ~3-4 wk (males); Chop-KO delays ~8-10 wk | `[SOURCED-SEARCH]` |
| **INS human PNDM4** | median dx ~9 wk, 15/16 within first 6 mo | `[SOURCED-SEARCH: Stoy/Edghill 2007 PNAS]` |
| **EIF2AK3 biallelic (Wolcott-Rallison)** | Neonatal/early-infancy insulin-dependent diabetes + epiphyseal dysplasia; reduced beta cells | `[SOURCED-FILE HPO]` + `[SOURCED-SEARCH]` |
| **WFS1 biallelic (Wolfram 1)** | Juvenile DM (median onset ~6 yr, range 6-15) + optic atrophy (~11 yr); beta-cell loss; DM 20/20 in HPO | `[SOURCED-FILE HPO]` + `[SOURCED-SEARCH]` |
| **SLC30A8 rare LoF (PTV)** | **PROTECTIVE**: ~65% lower T2D risk in carriers | `[SOURCED-SEARCH: Flannick 2014]` |
| **TBC1D4 p.R684Ter homozygous (Greenland)** | T2D OR ~10.3; 2-h OGTT glucose +3.8 mM; muscle IR (beta-cell largely spared) | `[SOURCED-SEARCH: Moltke 2014]` |
| **m.3243A>G (MT-TL1)** | MIDD; onset ~32 yr mean; penetrance/severity rise with heteroplasmy | `[SOURCED-SEARCH]` |
| **NEUROG3 biallelic** | Loss of islet endocrine cells + congenital diarrhoea | `[SOURCED-FILE HPO OMIM:610370]` |
| **GATA6 het de novo** | Pancreatic agenesis spectrum (56% of agenesis), variable to adult-onset | `[SOURCED-SEARCH]` |
| **MAFA S64F** | Insulinomatosis OR diabetes, ~90% penetrance, sex-biased (M->DM, F->tumour) | `[SOURCED-SEARCH: Iacovazzo 2018]` |

---

## 23. Recommended machine-readable schema for the gene catalog (hand-off to code)

One row per (gene, variant-class). Suggested fields:
```
symbol, hgnc_id, module (enum from the 1-20 headings), evidence_grade (A-D),
disease (MODY#/PNDM/TNDM/syndrome/T2D-GWAS/T1D-GWAS/HI/protective),
inheritance (AD/AR/XL/Mito/polygenic/digenic),
dosage (het/hom/biallelic/compound), effect (LoF/GoF/partial/dominant-negative/de-repression/protective),
target_param (one of the param names in 0.4), direction (up/down/threshold-shift),
fold (point estimate + range), mechanism_text, out_of_cell (bool; True for FOXP3/LRBA/AIRE/CTLA4/PTPN22/IL2RA/STAT5B/ITCH),
provenance_tag, provenance_ref
```
- Keep `out_of_cell=True` genes mapped ONLY to organism-layer `E(t)` / `Si`, never to beta-cell state.
- Store `fold` as a prior (lognormal) so the screen can propagate uncertainty, not a single number.
- For dual monogenic+GWAS genes (GCK, HNF1A/B, HNF4A, PDX1, NEUROD1, KCNJ11, SLC30A8, KCNQ1, WFS1, GLIS3...), create **two rows** (A-grade monogenic + C-grade common variant) so the PRS x MODY interactions in §21 can be simulated.

---

## 24. Open uncertainties / verification to-do for this sweep

1. **No full-text paper and no OMIM/ClinGen page was opened in-container** (all blocked). Disease + inheritance come from the HPO file (genuinely sourced); all mechanism/number claims are WebSearch-summary level (`[SOURCED-SEARCH]`) or `[RECALLED]`. Before publishing any number as literature-derived, open the primary text (needs `pmc.ncbi.nlm.nih.gov`, `omim.org`, `clinicalgenome.org`, `nature.com`, `diabetesjournals.org` allowed in network settings).
2. **T2DKP effector per-gene tiers not obtained** — only the scheme (0.2). The portal gene table is unreachable; get it (`t2d.hugeamp.org` / `kp4cd.org`) to assign CAUSAL/STRONG/... per T2D gene in §20.
3. **ClinGen MDEP current classifications** — I have REFUTED (KLF11, BLK, PAX4) and limited/questioned (APPL1, and NEUROD1/PDX1 supported on burden) from WebSearch only. Pull the live ClinGen table to finalise which "MODY" genes to down-grade to D.
4. **Fold-change magnitudes in the param columns are mostly `[ASSUMED]`** priors — only a few are anchored (G6pc2-KO ~15% FBG; PAM knockdown -17.6% insulin content; TBC1D4 OGTT +3.8 mM; TXNIP-KO ~3x mass / ~50x apoptosis; SLC30A8 PTV 65% risk reduction). Everything else needs calibration against §22 phenotypes.
5. **HPO inheritance labels are per-disease and coarse** (e.g. tags T2D-susceptibility rows as "AD"). Do not read those as Mendelian dominant — I have footnoted this in 0.1.
6. **IAPP, SLC16A1, UCP2, GSDMB/ORMDL3, TFB1M, MCL1, NNT-strain** rows are `[RECALLED]` only — WebSearch did not return them this session; verify before relying on them.
7. **STAT3 GoF neonatal-diabetes mechanism** (premature differentiation vs autoimmunity) is unresolved in sources; keep as B with both hypotheses.
8. Gene count delivered: ~150 unique genes across modules (meets the 80-150 target), plus the interaction and genotype->phenotype validation sets.
