"""Gene layer (SPEC 6): schema and loader rules, the catalog of 6.6, panels, genotypes, composition, sampling.

Test N12 (SPEC 9.1): schema rejects missing provenance, unknown parameters, non-handle targets; composition is
order-independent; complex-min rule; clipping and extrapolation flags; compound heterozygotes; sign flips;
reference genotype returns the base set unchanged; common random numbers shared across genotypes of a member.
"""
from __future__ import annotations

import ast
import copy
import itertools
import math
import pickle
import re
import time
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.special import ndtr

import betacell
from betacell.engine.toy import ToyEvaluator
from betacell.genes import catalog as catalog_mod
from betacell.genes.catalog import Catalog, Locus, load_catalog
from betacell.genes.compose import ComposeReport, CompositionError, compose
from betacell.genes.genotype import Genotype, GenotypeError, parse_genotype
from betacell.genes.sampling import SCALE_FLOOR, EffectDraws, sample_effect_draws, sampled_values
from betacell.genes.schema import (ALLELE_CLASSES, MIN_GSD, MODULES, CatalogError, Gene, derive_dosage,
                                   weakest_confidence, weakest_evidence)
from betacell.params import ParamRegistry, data_path
from betacell.provenance import Tag

WORKED_EXAMPLE = "KCNJ11:KCNJ11_lof/+ | ABCC8:ABCC8_lof/+ | GCK:GCK_lof/+"

#: The 79 dagger alleles of SPEC 6.6 with their screen zygosity (panel `core`, SPEC 6.7), table by table.
CORE_SPEC = {
    # glucose sensing, mitochondria
    "GCK_lof": "het", "G6PC2_lof": "hom", "SLC2A2_lof": "hom", "HK1_derep": "het", "MTTL1_3243_h30": "het",
    "TFB1M_risk": "hom",
    # K(ATP), other ion channels, Ca handling
    "KCNJ11_gof_mild": "het", "KCNJ11_lof": "het", "KCNJ11_E23K": "hom", "ABCC8_lof": "het", "KCNK16_gof": "het",
    "KCNQ1_risk": "hom", "CACNA1D_lof": "het", "ATP2A2_lof": "het", "RYR2_leak": "het",
    # exocytosis, granule content, processing
    "STX1A_red": "het", "UNC13B_red": "het", "SYT7_lof": "het", "PCSK1_lof": "het", "PAM_risk": "hom",
    "RREB1_risk": "hom", "STARD10_risk": "hom", "SLC30A8_lof": "het", "TCF7L2_risk": "hom", "ZMIZ1_risk": "hom",
    # insulin gene, ER / UPR
    "INS_null": "het", "CDKAL1_risk": "hom", "TRMT10A_lof": "het", "EIF2AK3_lof": "het", "PPP1R15B_lof": "het",
    "DNAJC3_lof": "het", "HSPA5_red": "het", "ATF6_lof": "het", "ERN1_hyper": "het", "XBP1_red": "het",
    "DDIT3_null": "hom", "WFS1_lof": "het", "CISD2_lof": "het", "MANF_lof": "het", "YIPF5_lof": "het",
    "SEL1L_red": "het",
    # redox, mitophagy, autophagy; apoptosis
    "TXNIP_null": "hom", "NFE2L2_red": "het", "GPX1_lof": "het", "SOD2_risk": "hom", "CLEC16A_risk": "hom",
    "PINK1_lof": "het", "ATG7_red": "het", "BCL2L11_null": "hom", "BBC3_null": "hom", "BCL2_red": "het",
    "BCL2L1_red": "het", "MCL1_red": "het", "BAX_null": "hom",
    # cell cycle, transcription factors
    "CDKN2A_risk": "hom", "CDK4_lof": "het", "CCND2_red": "het", "DYRK1A_het": "het", "MEN1_lof": "het",
    "HNF1A_lof": "het", "HNF4A_lof": "het", "HNF1B_lof": "het", "PDX1_lof": "het", "NEUROD1_lof": "het",
    "NKX61_red": "het", "FOXO1_red": "het", "GLIS3_risk": "hom", "RFX6_het": "het",
    # incretin, insulin signalling, immune interface
    "GLP1R_risk": "hom", "GIPR_risk": "hom", "ADCY5_risk": "hom", "MTNR1B_risk": "hom", "ADRA2A_risk": "hom",
    "IRS2_red": "het", "PTPN2_risk": "hom", "TNFAIP3_risk": "hom", "BACH2_risk": "hom", "IFIH1_risk": "hom",
    "TYK2_red": "hom",
}

#: Genes per module file, counted row by row in the tables of SPEC 6.6 (identity_tf and insulin_signalling include
#: the three "kept with grade D and no effects" genes KLF11, BLK and APPL1).
GENES_PER_MODULE = {
    "glucose_sensing": 5, "mitochondria": 29, "katp_channels": 2, "ion_channels": 16, "ca_handling": 8,
    "exocytosis": 41, "insulin_gene": 6, "er_upr": 17, "redox": 9, "proteostasis_autophagy": 6, "apoptosis": 14,
    "cell_cycle": 12, "identity_tf": 23, "incretin_gpcr": 11, "insulin_signalling": 6, "immune_interface": 25,
    "amyloid": 1, "out_of_cell": 20, "developmental": 13,
}

#: Independent transcription of 71 alleles by the validation prototype (`proto/genes.py`, the catalog behind the
#: Appendix B numbers): allele -> {handle: (het, hom)}; a number is a multiplier, "=v" a set, "+v" a shift.
PROTO_CATALOG = {
    "GCK_lof": {"fast.v_GK": (0.70, 0.05)}, "GCK_gof": {"fast.K_GK": (0.60, 0.45)},
    "G6PC2_lof": {"fast.phi_G6PC2": (0.5, "=0")}, "SLC2A2_lof": {"fast.V_glut": (0.5, 0.05)},
    "HK1_derep": {"fast.v_HK": ("=0.15", "=0.30")},
    "MTTL1_3243_h30": {"fast.mt": (0.76, 0.52)}, "TFB1M_risk": {"fast.mt": (0.985, 0.97)},
    "KCNJ11_gof_strong": {"fast.f_ATP": (3.2, 12.0)}, "KCNJ11_gof_mild": {"fast.f_ATP": (1.7, 3.0)},
    "KCNJ11_lof": {"fast.gbar_KATP": (0.5, 0.05)}, "KCNJ11_E23K": {"fast.f_ATP": (1.02, 1.04)},
    "KCNK16_gof": {"fast.g_Kbg": (3.6, 6.0)}, "CACNA1D_lof": {"fast.g_Ca": (0.85, 0.6)},
    "ATP2A2_lof": {"fast.serca": (0.6, 0.15)}, "RYR2_leak": {"fast.leak": (1.3, 1.8)},
    "STX1A_red": {"fast.exo": (0.8, 0.5)}, "UNC13B_red": {"fast.prime": (0.8, 0.4)},
    "SYT7_lof": {"fast.ca_sens": (0.85, 0.6)}, "PCSK1_lof": {"fast.proc": (0.9, 0.3)},
    "PAM_risk": {"fast.q_ins": (0.91, 0.82)}, "SLC30A8_lof": {"fast.q_ins": (1.10, 1.20)},
    "TCF7L2_risk": {"fast.a_inc": (0.92, 0.85), "fast.proc": (0.975, 0.95), "fast.exo": (0.985, 0.97)},
    "INS_misfold": {"slow.m_frac": ("=0.5", "=1.0")}, "INS_null": {"slow.f_ins": (0.75, 0.02)},
    "CDKAL1_risk": {"slow.f_mis": (1.07, 1.15), "slow.f_ins": (1.0, 0.95)},
    "TRMT10A_lof": {"slow.f_mis": (1.1, 1.5), "slow.f_ins": (1.0, 0.8)},
    "EIF2AK3_lof": {"slow.perk": (0.81, 0.02), "init.B0": (1.0, 0.2)}, "PPP1R15B_lof": {"slow.K_att": (0.85, 0.3)},
    "DNAJC3_lof": {"slow.fold": (0.9, 0.6), "slow.erad": (1.0, 0.8)}, "HSPA5_red": {"slow.bip": (0.7, 0.7)},
    "ATF6_lof": {"slow.atf6": (0.7, 0.1)}, "ERN1_hyper": {"slow.ire1": (1.5, 1.5)},
    "XBP1_red": {"slow.xbp1": (0.7, 0.2)}, "DDIT3_null": {"slow.chop": (0.5, "=0")},
    "WFS1_lof": {"slow.wfs1": (0.5, "=0"), "fast.leak": (1.4, 5.0), "slow.calp": (1.0, 2.0)},
    "CISD2_lof": {"slow.calp": (1.2, 2.0), "slow.q_mph": (0.9, 0.7), "slow.aut": (1.0, 0.7)},
    "MANF_lof": {"slow.fold": (0.9, 0.7), "slow.export": (1.0, 0.8)}, "YIPF5_lof": {"slow.export": (0.85, 0.3)},
    "SEL1L_red": {"slow.erad": (0.6, 0.2)}, "TXNIP_null": {"slow.txnip": (0.5, "=0")},
    "NFE2L2_red": {"slow.nrf2": (0.5, 0.1)}, "GPX1_lof": {"slow.aox": (0.9, 0.8)},
    "SOD2_risk": {"slow.aox": (0.95, 0.9)}, "CLEC16A_risk": {"slow.q_mph": (0.92, 0.85)},
    "PINK1_lof": {"slow.q_mph": (0.9, 0.5)}, "ATG7_red": {"slow.aut": (0.7, 0.3), "slow.q_mph": (0.8, 0.5)},
    "BCL2L11_null": {"slow.bim": (0.5, "=0")}, "BBC3_null": {"slow.puma": (0.5, "=0")},
    "BCL2_red": {"slow.bcl2": (0.7, 0.7)}, "BCL2L1_red": {"slow.bclxl": (0.7, 0.7)},
    "MCL1_red": {"slow.mcl1": (0.7, 0.7)}, "BAX_null": {"slow.bax": (0.8, 0.5)},
    "CDKN2A_risk": {"slow.rep": (0.95, 0.9)}, "CDK4_lof": {"slow.rep": (0.8, 0.3), "init.B0": (1.0, 0.6)},
    "CCND2_red": {"slow.rep": (0.8, 0.5)}, "DYRK1A_het": {"slow.rep": (0.6, 0.6), "init.B0": (0.8, 0.8)},
    "MEN1_lof": {"slow.rep": (2.0, 2.0)},
    "HNF1A_lof": {"fast.mt": (0.85, 0.85), "fast.V_glut": (0.7, 0.7), "fast.v_GK": (0.9, 0.9),
                  "slow.f_ins": (0.85, 0.85), "slow.id_frag": (2.0, 2.0), "org.G_ren": (0.7, 0.7)},
    "HNF4A_lof": {"fast.mt": (0.88, 0.88), "slow.f_ins": (0.85, 0.85), "slow.id_frag": (1.5, 1.5)},
    "HNF1B_lof": {"init.B0": (0.6, 0.6), "slow.f_ins": (0.9, 0.9)},
    "NKX61_red": {"slow.id_frag": (2.0, 2.0)},
    "GLIS3_risk": {"slow.bim": (1.07, 1.15), "slow.cyt_sens": (1.15, 1.3), "slow.f_ins": (0.975, 0.95)},
    "GLP1R_risk": {"fast.a_inc": (0.95, 0.9)},
    "ADCY5_risk": {"fast.a_inc": (0.95, 0.9), "fast.amp_gain": (0.985, 0.97)},
    "MTNR1B_risk": {"fast.gi_tone": ("+0.025", "+0.05")},
    "PTPN2_risk": {"slow.cyt_sens": (1.15, 1.3)}, "TYK2_red": {"slow.vis": (0.85, 0.7)},
}
#: Prototype rows whose `hom` column omits terms that SPEC 6.6 states for homozygotes; only `het` is compared.
PROTO_HET_ONLY = {
    "PDX1_lof": {"slow.f_ins": 0.8, "fast.v_GK": 0.9, "slow.bim": 1.3, "slow.puma": 1.3, "slow.id_frag": 1.5},
    "NEUROD1_lof": {"slow.f_ins": 0.8, "slow.id_frag": 1.3},
    "RFX6_het": {"fast.a_inc": 0.8, "slow.f_ins": 0.9},
    "IRS2_red": {"slow.rep": 0.8, "slow.bclxl": 0.9},
}


# ---------------------------------------------------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cat_human(reg_human) -> Catalog:
    return load_catalog(registry=reg_human)


@pytest.fixture(scope="module")
def cat_mouse(reg_mouse) -> Catalog:
    return load_catalog(registry=reg_mouse)


@pytest.fixture
def cat(profile, cat_human, cat_mouse) -> Catalog:
    return cat_human if profile == "human" else cat_mouse


@pytest.fixture(scope="module")
def draws_human(cat_human) -> EffectDraws:
    return sample_effect_draws(cat_human, 64, 11, "human")


def _handle(name, default=1.0, bounds=(0.1, 3.0), **extra):
    return {"name": name, "default": default, "unit": "rel", "bounds": list(bounds), "role": "gene_handle",
            "provenance": {"tag": "ASSUMED", "ref": "test registry"}, **extra}


@pytest.fixture(scope="module")
def mini_reg() -> ParamRegistry:
    """A small registry: `fast.h1` has a calibrated domain narrower than its hard bounds."""
    return ParamRegistry.from_entries([
        _handle("fast.h1", domain=[0.5, 2.0]),
        _handle("fast.h2", default=0.0, bounds=(0.0, 0.7)),
        _handle("fast.h3"),
        _handle("env.S_mult", bounds=(0.1, 64.0)),
        _handle("init.B0", bounds=(0.0, 3.0)),
        {"name": "slow.base", "default": 2.0, "unit": "1", "bounds": [1.0, 4.0], "role": "baseline",
         "provenance": {"tag": "ASSUMED", "ref": "test registry"}},
    ], "human")


def effect(param="fast.h1", kind="scale", het=0.5, hom=0.1, gsd=1.5, flip=0.0, tag="ASSUMED", **extra):
    def mag(value):
        return None if value is None else {"median": value, "gsd": 1.0 if kind == "set" else gsd}
    return {"param": param, "kind": kind, "het": mag(het), "hom": mag(hom), "sign_flip_prob": flip,
            "calibrated_by": [], "provenance": {"tag": tag, "ref": "test"}, **extra}


def allele(allele_id, effects, cls="LoF", conf="medium", **extra):
    return {"id": allele_id, "class": cls, "screen": False, "screen_zygosity": "het",
            "species_of_evidence": ["human", "mouse"], "mapping_confidence": conf, "requires_module": None,
            "mechanism": "test", "effects": effects, **extra}


def gene(name, alleles, module="glucose_sensing", acts_in="beta_cell", grade="B", **extra):
    return {"gene": name, "hgnc_id": None, "module": module, "acts_in": acts_in, "evidence_grade": grade,
            "disease": [], "inheritance": [], "provenance_gene": {"tag": "RECALLED", "ref": "test"},
            "alleles": alleles, **extra}


def write_catalog(tmp_path: Path, genes, panels=None, name="glucose_sensing.yaml") -> list[Path]:
    paths = [tmp_path / name]
    paths[0].write_text(yaml.safe_dump(genes, sort_keys=False))
    if panels is not None:
        paths.append(tmp_path / "panels.yaml")
        paths[1].write_text(yaml.safe_dump(panels, sort_keys=False))
    return paths


def mini_genes():
    """Two genes of one obligate complex (A1 has two loss alleles), one free gene, shifts and sets."""
    return [
        gene("A1", [allele("A1_lof", [effect(het=0.5, hom=0.05)]),
                    allele("A1_hyp", [effect(het=0.8, hom=0.6)], cls="hypomorph"),
                    allele("A1_gof", [effect(het=1.6, hom=2.5)], cls="GoF")], complex="CX"),
        gene("A2", [allele("A2_lof", [effect(het=0.6, hom=0.2)])], complex="CX"),
        gene("B1", [allele("B1_lof", [effect(het=0.7, hom=0.3), effect("fast.h2", "shift", het=0.1, hom=0.2)]),
                    allele("B1_set", [effect("fast.h3", "set", het=0.4, hom=0.2)], cls="derepression"),
                    allele("B1_set2", [effect("fast.h3", "set", het=0.4, hom=0.9)], cls="derepression")]),
        gene("C1", [allele("C1_set", [effect("fast.h3", "set", het=0.25, hom=0.25)], cls="derepression"),
                    allele("C1_big", [effect(het=4.0, hom=9.0), effect("fast.h2", "shift", het=0.5, hom=0.9)],
                           cls="GoF"),
                    allele("C1_flip", [effect("fast.h2", "shift", het=0.1, hom=0.2, gsd=2.0, flip=1.0),
                                       effect("fast.h3", het=0.5, hom=0.25, gsd=2.0, flip=1.0)], conf="low")]),
    ]


@pytest.fixture(scope="module")
def mini_cat(mini_reg, tmp_path_factory) -> Catalog:
    return load_catalog(write_catalog(tmp_path_factory.mktemp("mini"), mini_genes()), mini_reg)


def one(mini_cat, text, **kw):
    p, rep = compose(mini_cat.registry.defaults(), [text], mini_cat, **kw)
    return p, rep


# ---------------------------------------------------------------------------------------------------------------------
# the packaged catalog: completeness against SPEC 6.6
# ---------------------------------------------------------------------------------------------------------------------
def test_packaged_catalog_has_the_19_module_files_and_panels():
    names = sorted(e.name for e in data_path("genes").iterdir() if e.name.endswith(".yaml"))
    assert names == sorted([f"{m}.yaml" for m in MODULES] + ["panels.yaml"])
    assert len(MODULES) == 19


def test_catalog_loads_and_lints_clean_for_both_profiles(cat):
    assert cat.lint() == []
    assert cat.profile in ("human", "mouse") and len(cat.sources) == 20 and len(cat.sha256) == 64


def test_every_row_of_spec_6_6_is_present(cat_human):
    per_module = {m: len(cat_human.genes_in_module(m)) for m in MODULES}
    assert per_module == GENES_PER_MODULE
    genes = [g for g in cat_human.genes.values() if not g.is_control]
    assert len(genes) == 264
    without_effects = sorted(g.gene for g in genes if not g.alleles)
    assert without_effects == ["APPL1", "BLK", "KLF11"]                 # kept with grade D and no effects
    assert all(cat_human.gene(g).evidence_grade == "D" and cat_human.gene(g).excluded for g in without_effects)
    alleles = [a for g in genes for a in g.alleles]
    assert len(alleles) == 287 and len(cat_human.alleles) == 297        # + 5 sham + 5 decoy
    # a sample of rows from every table of SPEC 6.6, including multi-gene rows
    for name in ("SLC2A1", "MT-TE", "ATP5F1A", "SLC25A12", "KCNMA1", "CACNA2D1", "SEC61A1", "IGF2BP2", "SCG2",
                 "EIF2S3", "IER3IP1", "SYVN1", "PRDX3", "SQSTM1", "BIRC5", "RB1", "PCBD1", "PAX4", "GPR119",
                 "PIK3R1", "ERBB3", "CIITA", "IAPP", "CIDEC", "ITCH", "IL2RA", "ZNF808", "CNOT1", "ARX"):
        assert name in cat_human, name


def test_every_gene_and_effect_carries_provenance_and_confidence(cat_human):
    frame = cat_human.to_frame()
    assert len(frame) == sum(len(a.effects) for a in cat_human.alleles.values())
    tags = {t.value for t in Tag}
    assert set(frame["tag"]) <= tags and set(frame["gene_tag"]) <= tags
    assert frame["mapping_confidence"].isin(MIN_GSD).all()
    for g in cat_human.genes.values():
        assert isinstance(g.provenance.tag, Tag), g.gene
        for a in g.alleles:
            assert a.mechanism and (a.cls in ALLELE_CLASSES or g.is_control), a.id
            for e in a.effects:
                assert isinstance(e.provenance.tag, Tag) and e.provenance.ref, a.id
    # epistemic rule: only magnitudes with a named CAL anchor or SNIPPET fold are not ASSUMED
    sourced = set(frame.loc[~frame["tag"].isin(["ASSUMED"]), "allele"])
    assert sourced == {"GCK_lof", "KCNJ11_gof_strong", "KCNK16_gof", "PAM_risk", "INS_misfold", "EIF2AK3_lof",
                       "WFS1_lof"}
    # no identifier was looked up: only the HGNC id printed in SPEC 6.2 is present
    assert {g.gene: g.hgnc_id for g in cat_human.genes.values() if g.hgnc_id} == {"KCNJ11": "HGNC:6257"}


def test_core_panel_is_the_79_dagger_alleles(cat):
    core = cat.panel("core")
    assert all(isinstance(loc, Locus) and loc.kind == "gene" for loc in core)
    assert {loc.id: loc.zygosity for loc in core} == CORE_SPEC
    assert len(core) == 79 and len({loc.gene for loc in core}) == 77
    pairs = [(a, b) for a, b in itertools.combinations(core, 2) if a.gene != b.gene]
    assert len(pairs) == 3078                                           # SPEC 7.1
    assert {a.id for a in cat.alleles.values() if a.screen} == set(CORE_SPEC)
    assert all(loc.evidence_grade in ("A", "B", "C") and loc.module in MODULES for loc in core)
    assert core[0].genotype == Genotype({core[0].gene: (core[0].allele, "+")})
    by_id = {loc.id: loc for loc in core}
    wfs1 = by_id["WFS1_lof"]                                            # median effects at the screen zygosity
    assert (wfs1.gene, wfs1.allele, wfs1.allele_class, wfs1.flip_prob) == ("WFS1", "WFS1_lof", "LoF", 0.0)
    assert {(e.param, e.kind, e.value) for e in wfs1.effects} == {("slow.wfs1", "scale", 0.5),
                                                                   ("fast.leak", "scale", 1.4)}
    assert {(e.param, e.kind, e.value) for e in cat.locus("WFS1_lof", "hom").effects} == {
        ("slow.wfs1", "set", 0.0), ("fast.leak", "scale", 5.0), ("slow.calp", "scale", 2.0)}
    assert by_id["FOXO1_red"].flip_prob == 0.3 and by_id["SLC30A8_lof"].allele_class == "protective"


def test_catalog_matches_the_validation_prototype_table(cat_human):
    def mine(allele_id, zygosity):
        out = {}
        for eff, mag in cat_human.allele(allele_id).effects_at(zygosity):
            if eff.kind == "scale" and mag.median == 1.0:
                continue                                                # an explicit x1 is the same as no effect
            out[eff.param] = {"scale": mag.median, "set": f"={mag.median:g}", "shift": f"+{mag.median:g}"}[eff.kind]
        return out

    def theirs(table, column):
        out = {}
        for param, pair in table.items():
            value = pair[column]
            if value == 1.0:
                continue
            out[param] = f"{value[0]}{float(value[1:]):g}" if isinstance(value, str) else value
        return out

    assert len(PROTO_CATALOG) + len(PROTO_HET_ONLY) == 71
    for allele_id, table in PROTO_CATALOG.items():
        assert mine(allele_id, "het") == theirs(table, 0), allele_id
        assert mine(allele_id, "hom") == theirs(table, 1), allele_id
    for allele_id, het in PROTO_HET_ONLY.items():
        assert mine(allele_id, "het") == het, allele_id


def test_worked_example_entry_of_spec_6_2(cat_human):
    g = cat_human.gene("KCNJ11")
    assert (g.hgnc_id, g.module, g.complex, g.acts_in, g.evidence_grade) == \
        ("HGNC:6257", "katp_channels", "KATP", "beta_cell", "A")
    assert g.disease == ("PNDM2", "TNDM3", "MODY13", "HHF2", "T2D-GWAS") and g.inheritance == ("AD", "AR")
    assert g.provenance.tag is Tag.HPO
    strong = g.allele("KCNJ11_gof_strong")
    (eff,) = strong.effects
    assert (strong.cls, strong.screen, strong.screen_zygosity, strong.mapping_confidence) == \
        ("GoF", False, "het", "high")
    assert strong.species_of_evidence == ("human", "mouse") and strong.requires_module is None
    assert (eff.param, eff.kind, eff.het.median, eff.het.gsd, eff.hom.median, eff.hom.gsd) == \
        ("fast.f_ATP", "scale", 3.2, 1.3, 12.0, 1.5)
    assert eff.calibrated_by == ("G05",) and eff.provenance.tag is Tag.SNIPPET and eff.sign_flip_prob == 0.0
    assert "x0.02" in strong.notes                                      # sulfonylurea clamp after Appendix B.1 item 9
    (lof,) = g.allele("KCNJ11_lof").effects
    assert (lof.param, lof.het.median, lof.het.gsd, lof.hom.median, lof.hom.gsd) == \
        ("fast.gbar_KATP", 0.5, 1.5, 0.05, 2.0)
    assert lof.calibrated_by == ("G08",) and lof.provenance.tag is Tag.ASSUMED
    e23k = g.allele("KCNJ11_E23K")
    (eff,) = e23k.effects
    assert (e23k.cls, e23k.screen_zygosity, e23k.mapping_confidence, e23k.species_of_evidence) == \
        ("risk_common", "hom", "low", ("human",))
    assert (eff.het.median, eff.hom.median, eff.het.gsd, eff.sign_flip_prob, eff.calibrated_by) == \
        (1.02, 1.04, 2.0, 0.1, ("G30",))
    assert e23k.odds_ratio.value == 1.15 and e23k.odds_ratio.provenance.tag is Tag.RECALLED


def test_appendix_b_catalog_changes_are_applied(cat_human, cat_mouse):
    wfs1 = cat_human.allele("WFS1_lof")
    leak = next(e for e in wfs1.effects if e.param == "fast.leak")
    assert (leak.het.median, leak.hom.median) == (1.4, 5.0)             # B.1 item 7: hom leak x2.5 -> x5
    assert leak.provenance.tag is Tag.CALIBRATED and "G13" in leak.calibrated_by
    assert {e.param: m.median for e, m in wfs1.effects_at("hom")} == \
        {"slow.wfs1": 0.0, "fast.leak": 5.0, "slow.calp": 2.0}
    assert {e.param: m.median for e, m in wfs1.effects_at("het")} == {"slow.wfs1": 0.5, "fast.leak": 1.4}
    assert "calibrated_severity" in cat_human.labels("WFS1_lof")
    perk = cat_human.allele("EIF2AK3_lof")                              # B.1 item 8: hom init.B0 x0.2
    b0 = next(e for e in perk.effects if e.param == "init.B0")
    assert (b0.het.median, b0.hom.median) == (1.0, 0.2) and b0.developmental
    assert b0.provenance.tag is Tag.CALIBRATED and b0.calibrated_by == ("G12",)
    assert "Caveat" in perk.notes and "opposite sign" in perk.notes
    assert cat_human.is_quarantined("EIF2AK3_lof") and "calibrated_severity" in cat_human.labels("EIF2AK3_lof")
    # species-specific values: mouse Ins2 carries half the mutant share; SLC2A2 confidence differs by species
    assert [m.median for _, m in cat_human.allele("INS_misfold").effects_at("het")] == [0.5]
    assert [m.median for _, m in cat_mouse.allele("INS_misfold").effects_at("het")] == [0.25]
    assert [m.median for _, m in cat_mouse.allele("INS_misfold").effects_at("hom")] == [0.5]
    assert cat_human.allele("SLC2A2_lof").mapping_confidence == "low"
    assert cat_mouse.allele("SLC2A2_lof").mapping_confidence == "medium"


def test_out_of_cell_developmental_and_excluded_lists(cat_human):
    ooc = cat_human.genes_in_module("out_of_cell")
    assert {g.acts_in for g in ooc} == {"organism_insulin_action", "organism_immune"}
    assert all(e.param.startswith("env.") for g in ooc for a in g.alleles for e in a.effects)
    assert sum(g.acts_in == "organism_immune" for g in ooc) == 9        # 7 monogenic autoimmunity + PTPN22, IL2RA
    dev = cat_human.genes_in_module("developmental")
    assert all(g.acts_in == "developmental" and g.evidence_grade is None for g in dev)
    assert all(e.param == "init.B0" and a.developmental for g in dev for a in g.alleles for e in a.effects)
    assert not any(loc.module in ("out_of_cell", "developmental") for name in ("core", "extended", "anchors")
                   for loc in cat_human.panel(name))
    # biallelic developmental components of genes that are listed for their adult handles
    for allele_id, start in (("PDX1_lof", 0.0), ("GLIS3_lof", 0.5), ("RFX6_het", 0.2), ("NEUROD1_lof", 0.1),
                             ("NKX22_lof", 0.1)):
        hom = {e.param: m.median for e, m in cat_human.allele(allele_id).effects_at("hom")}
        het = {e.param for e, _ in cat_human.allele(allele_id).effects_at("het")}
        assert hom["init.B0"] == start and "init.B0" not in het, allele_id
    assert len(cat_human.excluded) == 13
    items = [i for entry in cat_human.excluded for i in entry.items]
    assert len(items) == 44 and {"GCKR", "TRPM5", "PFKP", "KLF11", "SIRT1", "INS VNTR"} <= set(items)
    assert all(entry.reason for entry in cat_human.excluded)
    assert not {i for i in items if i in cat_human.genes} - {"KLF11", "BLK", "APPL1"}


def test_no_single_allele_is_clipped_and_widths_follow_rule_3(cat):
    reg = cat.registry
    for g in cat.genes.values():
        for a in g.alleles:
            for zygosity in ("het", "hom"):
                for eff, mag in a.effects_at(zygosity):
                    spec = reg[eff.param]
                    assert spec.is_gene_handle
                    value = {"scale": spec.default * mag.median, "shift": spec.default + mag.median,
                             "set": mag.median}[eff.kind]
                    assert spec.lo <= value <= spec.hi, (a.id, zygosity, eff.param)
                    if eff.kind != "set":
                        assert mag.gsd >= MIN_GSD[a.mapping_confidence] - 1e-12, a.id
                        if eff.provenance.tag in (Tag.ASSUMED, Tag.RECALLED):
                            assert mag.gsd >= 1.5, a.id
            if a.mapping_confidence == "unknown":
                assert all(e.sign_flip_prob >= 0.3 for e in a.effects if e.kind != "set"), a.id
            if a.cls == "risk_common":
                assert all("G30" in e.calibrated_by for e in a.effects), a.id
    stated_flips = {a.id: a.max_flip_prob for a in cat.alleles.values() if a.max_flip_prob > 0}
    assert stated_flips["G6PC2_raising"] == 0.3 and stated_flips["UCP2_lof"] == 0.2
    assert stated_flips["SLC30A8_lof"] == 0.4 and stated_flips["FOXO1_red"] == 0.3
    assert stated_flips["KCNJ11_E23K"] == 0.1 and len(stated_flips) == 25      # counted in the SPEC 6.6 tables


def test_python_code_of_the_gene_layer_contains_no_gene_name(cat_human):
    """SPEC 6.1: data, not code. Checks identifiers and string constants outside docstrings."""
    names = {g for g in cat_human.genes} | set(cat_human.alleles) | {a for g in cat_human.genes.values()
                                                                    for a in g.aliases}
    for path in Path(catalog_mod.__file__).parent.glob("*.py"):
        tree = ast.parse(path.read_text())
        docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                      if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and node.body
                      and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
        tokens: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
                tokens |= set(re.findall(r"[A-Za-z0-9_\-]+", node.value))
            elif isinstance(node, ast.Name):
                tokens.add(node.id)
            elif isinstance(node, ast.Attribute):
                tokens.add(node.attr)
        assert not tokens & names, (path.name, sorted(tokens & names))


# ---------------------------------------------------------------------------------------------------------------------
# panels, quarantine, labels (SPEC 6.7, 9.6)
# ---------------------------------------------------------------------------------------------------------------------
def test_anchor_extended_environment_and_control_panels(cat_human):
    anchors = {(loc.id, loc.zygosity) for loc in cat_human.panel("anchors")}
    assert {("GCK_lof", "hom"), ("KCNJ11_gof_strong", "het"), ("INS_misfold", "het"), ("WFS1_lof", "hom")} <= anchors
    assert not anchors & set(CORE_SPEC.items())
    extended = cat_human.panel("extended")
    ext_ids = {loc.id for loc in extended}
    assert len(ext_ids) == len(extended) > 79
    assert all(loc.evidence_grade in ("A", "B", "C") and not loc.quarantined for loc in extended)
    assert all(cat_human.gene(loc.gene).acts_in == "beta_cell" for loc in extended)
    assert "IAPP_S20G" not in ext_ids and "PAX4_var" not in ext_ids     # disabled module; grade D for panels
    assert "RBMS1_risk" in ext_ids and "GCK_gof" in ext_ids             # "extended panel only" row
    assert set(CORE_SPEC) - ext_ids == {"EIF2AK3_lof", "PPP1R15B_lof", "KCNJ11_lof", "ABCC8_lof"}
    env = cat_human.panel("environment")
    assert [loc.id for loc in env][0] == "OB" and env[-1].id == "PX50" and len(env) == 9
    assert all(loc.kind == "environment" and not loc.is_genetic and loc.genotype.is_reference for loc in env)
    assert [loc.gene for loc in env] == ["OB"] + ["IMM"] * 7 + ["PX50"] and env[1].zygosity is None
    assert [loc.environment["log2_E"] for loc in env if loc.environment["scenario"] == "IMM"] == \
        [-6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0]
    scenarios = betacell.types.load_environments()["scenario"]
    assert all(loc.environment["scenario"] in scenarios for loc in env)
    with pytest.raises(CatalogError, match="unknown panel"):
        cat_human.panel("nope")


def test_controls_are_five_shams_and_five_decoys(cat_human, reg_human, draws_human):
    sham, decoy = cat_human.panel("sham"), cat_human.panel("decoy")
    assert len(sham) == len(decoy) == 5 and cat_human.panel("controls") == sham + decoy
    core_params = {p for a in CORE_SPEC for p in cat_human.allele(a).params}
    for loc in sham:                                                    # all multipliers exactly 1
        effects = cat_human.allele(loc.id).effects
        assert all(e.kind == "scale" and e.het.median == 1.0 and e.hom.median == 1.0 for e in effects)
        assert not {e.param for e in effects} & core_params             # never a same-parameter pair with a locus
    assert sorted(p for loc in decoy for p in cat_human.allele(loc.id).params) == \
        [f"num.decoy_{i}" for i in range(1, 6)]
    assert not any(p.startswith("num.decoy_") for g in cat_human.genes.values() if not g.is_control
                   for a in g.alleles for p in a.params)
    base = reg_human.defaults()
    members = np.arange(64)
    wt_key = base.row_keys()[0]
    for loc in sham:                                                    # bit-identical under every draw (C01)
        for zygosity in ("het", "hom"):
            g = cat_human.single(loc.id, zygosity)
            p, rep = compose(base, [g] * 64, cat_human, draws=draws_human, member_index=members)
            assert set(p.row_keys()) == {wt_key} and not rep.n_shared.any() and not rep.clipped.any()
    p, rep = compose(base, [loc.genotype for loc in decoy], cat_human)
    changed = {n for n in reg_human.names if not np.all(p[n] == base[n])}
    assert changed == {f"num.decoy_{i}" for i in range(1, 6)}
    # on the toy kernel sham and decoy loci are exactly the wild type; they survive pairing with a real locus
    toy = ToyEvaluator()
    wt = toy(base).margin.M11[0]
    gck = cat_human.single("GCK_lof")
    genos = [loc.genotype for loc in sham + decoy] + [gck] + [gck.combine(loc.genotype) for loc in sham + decoy]
    m11 = toy(compose(base, genos, cat_human)[0]).margin.M11
    assert np.all(m11[:10] == wt) and np.all(m11[11:] == m11[10]) and m11[10] != wt


def test_quarantine_and_labels(cat_human, cat_mouse):
    perk_arm = ("EIF2AK3_lof", "EIF2S1_S51A", "EIF2B1_dn", "PPP1R15B_lof")
    for c in (cat_human, cat_mouse):
        assert all(c.is_quarantined(a) and c.locus(a).quarantined for a in perk_arm)
        assert c.quarantine_ids(["GCK_lof", "PPP1R15B_lof"]) == ("perk_arm",)
        assert c.quarantine_ids(["GCK_lof", "WFS1_lof"]) == ()
    # human severity of K(ATP) loss: direction only (G08), human profile
    for a in ("KCNJ11_lof", "ABCC8_lof"):
        assert cat_human.labels(a) == ("quarantined", "direction_only") and cat_mouse.labels(a) == ()
    assert not cat_human.is_quarantined("KCNJ11_gof_mild")
    # dominant INS misfolding x CHOP: quarantined as a pair, in the mouse profile only
    pair = ["INS_misfold", "DDIT3_null"]
    assert cat_mouse.quarantine_ids(pair) == ("ins_misfold_x_chop_mouse",)
    assert cat_human.quarantine_ids(pair) == () and cat_mouse.quarantine_ids(pair[:1]) == ()
    assert cat_human.labels("HNF1A_lof") == ("direction_only",) and cat_mouse.labels("HNF1A_lof") == ()
    assert cat_human.labels("INS_misfold") == ("direction_only",)
    assert cat_human.locus("HNF1A_lof").labels == ("direction_only",)
    assert {g.gene for g in cat_human.genes_targeting(["slow.perk"])} == {"EIF2AK3"}
    assert weakest_confidence(["high", "low", "medium"]) == "low"
    assert weakest_evidence(["A", "C", "B"]) == "C" and weakest_evidence(["A", None]) is None


def test_catalog_lookup_helpers(cat_human):
    assert cat_human.gene_of("CDKN2A_risk").gene == "CDKN2A"
    assert cat_human.find_gene("CDKN2B").gene == "CDKN2A" and cat_human.find_gene("BIM").gene == "BCL2L11"
    assert cat_human.single("G6PC2_lof").id == "G6PC2:G6PC2_lof/G6PC2_lof"
    assert cat_human.single("G6PC2_lof", "het").id == "G6PC2:G6PC2_lof/+"
    assert cat_human.module_enabled(None) and not cat_human.module_enabled("iapp")
    assert cat_human.set_values("fast.v_HK") == (0.15, 0.30) and cat_human.set_values("slow.m_frac") == (0.5, 1.0)
    assert cat_human.set_values("slow.chop") == (0.0,) and cat_human.set_values("fast.v_GK") == ()
    targeted = cat_human.targeted_params()
    assert set(targeted) <= set(cat_human.registry.gene_handles()) and "slow.redif" in targeted   # a sham handle
    assert set(cat_human.registry.gene_handles()) - set(targeted) == set()
    for bad in (lambda: cat_human.gene("NOPE"), lambda: cat_human.allele("NOPE_lof"),
                lambda: cat_human.find_gene("NOPE"), lambda: cat_human.locus("GCK_lof", "hemi")):
        with pytest.raises(CatalogError):
            bad()
    assert pickle.loads(pickle.dumps(cat_human)).panel("core") == cat_human.panel("core")


def test_public_api_resolves(cat_human):
    assert betacell.load_catalog is load_catalog and betacell.parse_genotype is parse_genotype
    assert betacell.compose is compose and betacell.sample_effect_draws is sample_effect_draws


# ---------------------------------------------------------------------------------------------------------------------
# schema and loader rules (SPEC 6.2)
# ---------------------------------------------------------------------------------------------------------------------
def _load_one(tmp_path, mini_reg, entry, **kw):
    return load_catalog(write_catalog(tmp_path, [entry]), mini_reg, **kw)


def _mutated(mutate):
    entry = gene("G1", [allele("G1_lof", [effect()])])
    mutate(entry)
    return entry


def test_valid_minimal_entry_loads(tmp_path, mini_reg):
    cat = _load_one(tmp_path, mini_reg, gene("G1", [allele("G1_lof", [effect()])]))
    assert list(cat.genes) == ["G1"] and cat.lint() == [] and cat.panel("core") == []
    assert isinstance(cat.gene("G1"), Gene) and cat.allele("G1_lof").effects[0].het.median == 0.5


REJECTED = {
    "missing gene provenance": (lambda g: g.pop("provenance_gene"), "provenance_gene"),
    "null gene provenance": (lambda g: g.update(provenance_gene=None), "provenance"),
    "unknown gene tag": (lambda g: g.update(provenance_gene={"tag": "TEXTBOOK"}), "unknown provenance tag"),
    "missing effect provenance": (lambda g: g["alleles"][0]["effects"][0].pop("provenance"), "provenance"),
    "null effect provenance": (lambda g: g["alleles"][0]["effects"][0].update(provenance=None), "provenance"),
    "effect provenance without tag": (lambda g: g["alleles"][0]["effects"][0].update(provenance={"ref": "x"}),
                                      "without a tag"),
    "unknown parameter": (lambda g: g["alleles"][0]["effects"][0].update(param="fast.nope"), "unknown parameter"),
    "non-handle target": (lambda g: g["alleles"][0]["effects"][0].update(param="slow.base"), "not gene_handle"),
    "scale median zero": (lambda g: g["alleles"][0]["effects"][0]["het"].update(median=0.0), "must be > 0"),
    "gsd below one": (lambda g: g["alleles"][0]["effects"][0]["het"].update(gsd=0.9), "gsd must be >= 1"),
    "medium needs gsd 1.5": (lambda g: (g["alleles"][0]["effects"][0]["het"].update(gsd=1.3),
                                        g["alleles"][0]["effects"][0].update(provenance={"tag": "SNIPPET"})),
                             "below the minimum 1.5 for mapping_confidence medium"),
    "low needs gsd 2": (lambda g: g["alleles"][0].update(mapping_confidence="low"), "below the minimum 2.0"),
    "unknown needs gsd 3": (lambda g: (g["alleles"][0].update(mapping_confidence="unknown"),
                                       g["alleles"][0]["effects"][0].update(sign_flip_prob=0.3)),
                            "below the minimum 3.0"),
    "unknown needs a flip prior": (lambda g: (g["alleles"][0].update(mapping_confidence="unknown"),
                                              g["alleles"][0]["effects"][0]["het"].update(gsd=3.0),
                                              g["alleles"][0]["effects"][0]["hom"].update(gsd=3.0)),
                                   "sign_flip_prob >= 0.3"),
    "assumed needs gsd 1.5": (lambda g: (g["alleles"][0].update(mapping_confidence="high"),
                                         g["alleles"][0]["effects"][0]["het"].update(gsd=1.2)),
                              "tagged ASSUMED"),
    "out-of-cell gene on a cell handle": (lambda g: g.update(acts_in="organism_insulin_action"), "loader rule 2"),
    "developmental gene on a cell handle": (lambda g: g.update(acts_in="developmental"), "loader rule 2"),
    "unknown gene key": (lambda g: g.update(color="red"), "unknown gene keys"),
    "unknown effect key": (lambda g: g["alleles"][0]["effects"][0].update(size=1), "unknown effect keys"),
    "missing allele key": (lambda g: g["alleles"][0].pop("mapping_confidence"), "missing"),
    "bad class": (lambda g: g["alleles"][0].update({"class": "weird"}), "class"),
    "control class outside controls": (lambda g: g["alleles"][0].update({"class": "control"}), "class"),
    "bad kind": (lambda g: g["alleles"][0]["effects"][0].update(kind="power"), "kind"),
    "bad acts_in": (lambda g: g.update(acts_in="liver"), "acts_in"),
    "bad grade": (lambda g: g.update(evidence_grade="E"), "evidence_grade"),
    "bad module": (lambda g: g.update(module="controls"), "module"),
    "bad zygosity": (lambda g: g["alleles"][0].update(screen_zygosity="hemi"), "screen_zygosity"),
    "bad species": (lambda g: g["alleles"][0].update(species_of_evidence=["rat"]), "species_of_evidence"),
    "both magnitudes null": (lambda g: g["alleles"][0]["effects"][0].update(het=None, hom=None), "both null"),
    "flip out of range": (lambda g: g["alleles"][0]["effects"][0].update(sign_flip_prob=1.5), "sign_flip_prob"),
    "no effects": (lambda g: g["alleles"][0].update(effects=[]), "non-empty"),
    "two effects on one parameter": (lambda g: g["alleles"][0]["effects"].append(effect()), "two effects act"),
    "duplicate allele id": (lambda g: g["alleles"].append(copy.deepcopy(g["alleles"][0])), "duplicate allele"),
    "allele id not a symbol": (lambda g: g["alleles"][0].update(id="G1 lof"), "not a valid id"),
    "gene name not a symbol": (lambda g: g.update(gene="G1/G2"), "not a valid symbol"),
    "non-numeric median": (lambda g: g["alleles"][0]["effects"][0]["het"].update(median="big"), "must be a number"),
    "module does not match the file": (lambda g: g.update(module="redox"), "does not match the file"),
}


@pytest.mark.parametrize("case", sorted(REJECTED))
def test_loader_rejects(case, tmp_path, mini_reg):
    mutate, message = REJECTED[case]
    with pytest.raises(CatalogError, match=message) as err:
        _load_one(tmp_path, mini_reg, _mutated(mutate))
    assert "glucose_sensing.yaml" in str(err.value)                     # violations name the file ...
    if case != "gene name not a symbol":
        assert "G1" in str(err.value)                                   # ... and the gene


def test_loader_rules_on_the_real_registry(tmp_path, reg_human):
    """Rule 1 against the real registry: a baseline constant and an unregistered name are not legal targets."""
    for param, message in (("slow.K_P", "not gene_handle"), ("fast.D_s", "unknown parameter"),
                           ("slow.k_W", "not gene_handle")):
        entry = gene("G1", [allele("G1_lof", [effect(param)])])
        with pytest.raises(CatalogError, match=message):
            load_catalog(write_catalog(tmp_path, [entry]), reg_human)
    ok = gene("G1", [allele("G1_lof", [effect("env.S_mult", het=2.0, hom=4.0), effect("init.B0"),
                                       effect("org.G_ren", het=0.9, hom=0.8)])],
              acts_in="organism_insulin_action", module="out_of_cell")
    cat = load_catalog(write_catalog(tmp_path, [ok], name="out_of_cell.yaml"), reg_human)
    assert cat.gene("G1").acts_in == "organism_insulin_action"
    assert any(m.startswith("L03") for m in cat.lint())                 # the table header is stricter: env.* only


def test_rule_3_width_floor_is_relaxed_by_a_passing_calibration_test(tmp_path, mini_reg):
    entry = gene("G1", [allele("G1_lof", [effect(gsd=1.2, calibrated_by=["G01"])], conf="high")])
    with pytest.raises(CatalogError, match="tagged ASSUMED"):
        _load_one(tmp_path, mini_reg, entry)
    with pytest.raises(CatalogError, match="tagged ASSUMED"):
        _load_one(tmp_path, mini_reg, entry, passing_tests={"G05"})
    cat = _load_one(tmp_path, mini_reg, entry, passing_tests={"G01"})
    assert cat.allele("G1_lof").effects[0].het.gsd == 1.2
    # set effects are not sampled and carry no width
    _load_one(tmp_path, mini_reg, gene("G1", [allele("G1_lof", [effect("fast.h3", "set", 0.5, 0.2)], conf="low")]))


def test_catalog_level_errors(tmp_path, mini_reg):
    two = [gene("G1", [allele("X_lof", [effect()])]), gene("G2", [allele("X_lof", [effect()])])]
    with pytest.raises(CatalogError, match="already used by gene G1"):
        load_catalog(write_catalog(tmp_path, two), mini_reg)
    with pytest.raises(CatalogError, match="listed twice"):
        load_catalog(write_catalog(tmp_path, [two[0], gene("G1", [allele("Y_lof", [effect()])])]), mini_reg)
    good = [gene("G1", [allele("G1_lof", [effect()])])]
    for panels, message in (({"core": ["NOPE_lof"]}, "unknown allele"),
                            ({"core": ["G1_lof", "G1_lof"]}, "duplicate"),
                            ({"anchors": [{"allele": "NOPE"}]}, "unknown allele"),
                            ({"quarantined_sets": [{"id": "q", "alleles": ["NOPE"]}]}, "unknown allele"),
                            ({"weird": []}, "unknown panel keys"),
                            ({"excluded": [{"items": ["X"]}]}, "items, reason"),
                            ({"environment": [{"id": "OB"}]}, "id and scenario")):
        with pytest.raises(CatalogError, match=message):
            load_catalog(write_catalog(tmp_path, good, panels), mini_reg)
    with pytest.raises(CatalogError, match="cannot read"):
        load_catalog([tmp_path / "missing.yaml"], mini_reg)
    (tmp_path / "broken.yaml").write_text("- gene: [unclosed")
    with pytest.raises(CatalogError, match="not valid YAML"):
        load_catalog([tmp_path / "broken.yaml"], mini_reg)


def test_lint_reports_soft_problems_and_honours_waivers(tmp_path, mini_reg):
    genes = [
        gene("BIG", [allele("BIG_gof", [effect(het=2.0, hom=9.0)], cls="GoF", screen=True)], complex="LONELY"),
        gene("DEV", [allele("DEV_lof", [effect("init.B0"), effect("env.S_mult", het=2.0, hom=3.0)])],
             acts_in="developmental", module="glucose_sensing"),
        gene("COMMON", [allele("COMMON_risk", [effect(het=0.99, hom=0.98, calibrated_by=["nonsense"])],
                               cls="risk_common")]),
        gene("EMPTY", []),
        gene("WEAK", [allele("WEAK_red", [effect(het=0.9, hom=None)], screen=True, screen_zygosity="hom")],
             grade="D"),
    ]
    panels = {"core": ["WEAK_red", "COMMON_risk"], "anchors": [{"allele": "WEAK_red", "zygosity": "hom"}],
              "controls": {"genes": [
                  gene("SHAM", [allele("SHAM_sham", [effect(het=1.0, hom=1.2)], cls="control")], module="controls",
                       grade=None),
                  gene("DECOY", [allele("DECOY_decoy", [effect("fast.h3")], cls="control")], module="controls",
                       grade=None)]}}
    cat = load_catalog(write_catalog(tmp_path, genes, panels), mini_reg)
    codes = sorted({m.split()[0] for m in cat.lint()})
    assert codes == ["L01", "L02", "L03", "L04", "L05", "L06", "L07", "L08", "L10"]
    text = "\n".join(cat.lint())
    assert "BIG_gof hom: fast.h1 = 9 leaves the hard bounds" in text and "evidence grade D" in text
    assert "screen is true but the allele is not in panel core" in text
    genes[0]["lint_waive"] = ["L01", "L02", "L05"]
    cat = load_catalog(write_catalog(tmp_path, genes, panels), mini_reg)
    assert not any("gene BIG" in m for m in cat.lint())
    # without a panels file the core panel is the set of alleles flagged `screen`
    cat = load_catalog(write_catalog(tmp_path, genes)[:1], mini_reg)
    assert [loc.id for loc in cat.panel("core")] == ["BIG_gof", "WEAK_red"] and cat.panel("controls") == []


def test_derive_dosage_defaults_of_spec_6_3():
    assert derive_dosage(0.0, "additive") == (0.5, 0.0)
    het, hom = derive_dosage(0.0, "haplosufficient")
    assert het == pytest.approx(0.5 ** 0.3) and round(het, 2) == 0.81 and hom == 0.0
    assert derive_dosage(0.0, "haplosufficient", 1.0) == (0.5, 0.0)
    assert derive_dosage(0.0, "dominant_negative", 2) == (0.25, 0.0)
    assert derive_dosage(0.0, "dominant_negative", 4)[0] == pytest.approx(0.5 ** 4)
    assert derive_dosage(0.4, "additive") == (0.7, 0.4)
    assert derive_dosage(1.0, "dominant_negative", 4) == (1.0, 1.0)
    for bad in (lambda: derive_dosage(0.0, "calibrated"), lambda: derive_dosage(1.5), lambda: derive_dosage(-0.1),
                lambda: derive_dosage(0.0, "haplosufficient", 0.0), lambda: derive_dosage(0.0, "dominant_negative", 0)):
        with pytest.raises(ValueError):
            bad()


# ---------------------------------------------------------------------------------------------------------------------
# genotypes (SPEC 6.3, 3.2)
# ---------------------------------------------------------------------------------------------------------------------
def test_parse_genotype_and_canonical_id():
    g = parse_genotype("  WFS1:WFS1_lof/WFS1_lof |GCK: + / GCK_lof ")
    assert g.id == "GCK:GCK_lof/+ | WFS1:WFS1_lof/WFS1_lof"            # genes sorted, reference allele last
    assert parse_genotype(g.id) == g and hash(parse_genotype(g.id)) == hash(g) and str(g) == g.id
    assert dict(g) == {"GCK": ("GCK_lof", "+"), "WFS1": ("WFS1_lof", "WFS1_lof")}
    assert (g.zygosity("GCK"), g.zygosity("WFS1"), g.zygosity("INS")) == ("het", "hom", "ref")
    assert g.order == 2 and g.genes == ("GCK", "WFS1") and g.alleles == ("GCK_lof", "WFS1_lof")
    compound = parse_genotype("GCK:GCK_lof/GCK_common")
    assert compound.id == "GCK:GCK_common/GCK_lof" and compound.zygosity("GCK") == "compound"
    assert parse_genotype("NKX6-1:NKX61_red/+ | MT-TL1:MTTL1_3243_h30/+").genes == ("MT-TL1", "NKX6-1")
    for text in ("", "WT", "wt", "+", "GCK:+/+"):
        ref = parse_genotype(text)
        assert ref.is_reference and ref.id == "wt" and len(ref) == 0 and ref == Genotype()
    assert pickle.loads(pickle.dumps(g)) == g and parse_genotype(g) is g
    assert len({g, parse_genotype(g.id), compound}) == 2


def test_genotype_construction_and_errors():
    het = Genotype.single("GCK", "GCK_lof")
    hom = Genotype.single("WFS1", "WFS1_lof", "hom")
    assert het.combine(hom).id == "GCK:GCK_lof/+ | WFS1:WFS1_lof/WFS1_lof"
    assert het.combine(Genotype()) == het and Genotype({"GCK": ["+", "GCK_lof"]}) == het
    with pytest.raises(GenotypeError, match="more than one"):
        het.combine(Genotype.single("GCK", "GCK_gof"))
    for bad in ("GCK", "GCK:GCK_lof", "GCK:a/b/c", ":a/+", "GCK:GCK lof/+", "GCK:a/+ | GCK:b/+", "GCK:a/+ |",
                "G CK:a/+", "GCK:/+"):
        with pytest.raises(GenotypeError):
            parse_genotype(bad)
    with pytest.raises(GenotypeError):
        parse_genotype(None)
    with pytest.raises(GenotypeError):
        Genotype.single("GCK", "GCK_lof", "hemi")
    with pytest.raises(GenotypeError):
        Genotype({"GCK": ("a", "b", "c")})


# ---------------------------------------------------------------------------------------------------------------------
# composition (SPEC 6.4) - N12
# ---------------------------------------------------------------------------------------------------------------------
def test_worked_composition_of_spec_6_2(cat_human, reg_human):
    base = reg_human.defaults()
    p, rep = compose(base, [WORKED_EXAMPLE], cat_human)
    assert isinstance(rep, ComposeReport) and p.n == 1
    assert p["fast.gbar_KATP"][0, 0] == 0.5                             # min(0.5, 0.5), not 0.25
    assert p["fast.v_GK"][0, 0] == 0.70                                 # 1 * 0.70, exactly
    for name in reg_human.names:
        if name not in ("fast.gbar_KATP", "fast.v_GK"):
            assert p[name][0, 0] == base[name][0, 0], name
    applied = rep.applied(0)
    assert len(applied) == 3 and rep.n_effects.tolist() == [3]
    assert {(a.allele, a.zygosity, a.param, a.kind, a.value) for a in applied} == {
        ("KCNJ11_lof", "het", "fast.gbar_KATP", "scale", 0.5), ("ABCC8_lof", "het", "fast.gbar_KATP", "scale", 0.5),
        ("GCK_lof", "het", "fast.v_GK", "scale", 0.70)}
    (event,) = rep.complex_events
    assert (event.row, event.param, event.complex, event.n_genes, event.value) == (0, "fast.gbar_KATP", "KATP", 2, 0.5)
    assert rep.n_complex_min.tolist() == [1] and rep.n_shared.tolist() == [0]
    assert not rep.clipped[0] and not rep.extrapolated[0] and not rep.unstated[0] and not rep.developmental[0]
    assert set(rep.flags) == {"clipped", "extrapolated"} and rep.genotype_ids == (parse_genotype(WORKED_EXAMPLE).id,)
    assert rep.clip_events == [] and len(rep.effects_frame()) == 3 and len(rep.to_frame()) == 1


def test_reference_genotype_returns_the_base_set_unchanged(cat_human, reg_human, draws_human):
    base = reg_human.defaults()
    p, rep = compose(base, ["WT"], cat_human)
    assert p is base and rep.n_effects.tolist() == [0] and rep.applied() == []
    tiled = base.replace({"slow.K_P": np.linspace(3.0, 4.5, 5), "fast.v_GK": np.linspace(0.8, 1.2, 5)})
    p, rep = compose(tiled, [Genotype()] * 5, cat_human, draws=draws_human, member_index=np.arange(5))
    assert p is tiled and not rep.clipped.any() and not rep.extrapolated.any()
    # reference rows inside a batch keep their base values bit for bit
    p, _ = compose(tiled, ["WT", "GCK:GCK_lof/+", "WT", "INS:INS_null/+", "WT"], cat_human)
    for name in reg_human.names:
        assert np.array_equal(p[name][[0, 2, 4]], tiled[name][[0, 2, 4]]), name
    assert p["fast.v_GK"][1, 0] == tiled["fast.v_GK"][1, 0] * 0.70      # the member's own base value is scaled
    p, _ = compose(base, ["WT", "WT", "WT"], cat_human)                 # a one-row base is broadcast
    assert p.n == 3 and np.array_equal(p.to_matrix(), base.tile(3).to_matrix())


def test_composition_is_order_independent_and_batch_independent(cat_human, reg_human, draws_human, rng):
    core = cat_human.panel("core")
    names = reg_human.names
    for trial in range(12):
        picks = [core[i] for i in rng.choice(len(core), size=5, replace=False)]
        picks = list({loc.gene: loc for loc in picks}.values())
        terms = [f"{loc.gene}:{loc.allele}/{loc.allele if loc.zygosity == 'hom' else '+'}" for loc in picks]
        texts = [" | ".join(terms[i] for i in rng.permutation(len(terms))) for _ in range(6)]
        flipped = [t.replace("/+", "/@").replace(":", ":+/").replace("/@", "") if "/+" in t else t for t in terms]
        texts.append(" | ".join(reversed(flipped)))                     # also "GENE:+/allele"
        for kw in ({}, {"draws": draws_human, "member_index": np.full(len(texts), trial)}):
            p, rep = compose(reg_human.defaults(), texts, cat_human, **kw)
            mat = p.to_matrix(names)
            assert all(np.array_equal(mat[0], mat[i]) for i in range(1, len(texts)))        # bitwise
            assert len(set(p.row_keys())) == 1 and len(set(rep.genotype_ids)) == 1
            assert len(set(rep.n_effects.tolist())) == 1
    # a row does not depend on the other rows of its batch (N07 at the composition level)
    genos = [loc.genotype for loc in core] + [a.genotype.combine(b.genotype) for a, b in zip(core[:-1:3], core[1::3])
                                              if a.gene != b.gene]
    members = np.arange(len(genos)) % 64
    full, full_rep = compose(reg_human.defaults(), genos, cat_human, draws=draws_human, member_index=members)
    order = rng.permutation(len(genos))
    perm, perm_rep = compose(reg_human.defaults(), [genos[i] for i in order], cat_human, draws=draws_human,
                             member_index=members[order])
    assert np.array_equal(perm.to_matrix(names), full.to_matrix(names)[order])
    assert np.array_equal(perm_rep.clipped, full_rep.clipped[order])
    for i in (0, 17, 60, len(genos) - 1):
        alone, _ = compose(reg_human.defaults(), [genos[i]], cat_human, draws=draws_human, member_index=members[[i]])
        assert np.array_equal(alone.to_matrix(names)[0], full.to_matrix(names)[i])


def test_complex_min_rule(cat_human, reg_human, mini_cat):
    base = reg_human.defaults()
    genos = ["KCNJ11:KCNJ11_lof/+ | ABCC8:ABCC8_lof/+",                 # min(0.5, 0.5)
             "KCNJ11:KCNJ11_lof/KCNJ11_lof | ABCC8:ABCC8_lof/+",        # min(0.05, 0.5)
             "KCNJ11:KCNJ11_lof/+",
             "KCNJ11:KCNJ11_gof_mild/+ | ABCC8:ABCC8_gof/+",            # gains are not reduced: they multiply
             "KCNJ11:KCNJ11_gof_mild/+ | ABCC8:ABCC8_lof/+"]
    p, rep = compose(base, genos, cat_human)
    assert p["fast.gbar_KATP"][:, 0].tolist() == [0.5, 0.05, 0.5, 1.0, 0.5]
    assert p["fast.f_ATP"][:, 0].tolist() == pytest.approx([1.0, 1.0, 1.0, 1.7 * 2.2, 1.7])
    assert rep.n_complex_min.tolist() == [1, 1, 0, 0, 0]
    assert [(e.row, e.n_genes, e.value) for e in rep.complex_events] == [(0, 2, 0.5), (1, 2, 0.05)]
    assert rep.n_shared.tolist() == [0, 0, 0, 1, 0]                     # dose-response pair on fast.f_ATP
    assert [(s.row, s.param, s.n_units) for s in rep.shared_params] == [(3, "fast.f_ATP", 2)]
    # KCNJ11 and ABCC8 heterozygous loss compose to the same vector and are simulated once (SPEC 7.5)
    keys = compose(base, ["KCNJ11:KCNJ11_lof/+", "ABCC8:ABCC8_lof/+", genos[0]], cat_human)[0].row_keys()
    assert keys[0] == keys[1] == keys[2]
    # within a gene of a complex a compound heterozygote multiplies first, then the minimum is taken across genes
    p, rep = one(mini_cat, "A1:A1_lof/A1_hyp | A2:A2_lof/+")
    assert p["fast.h1"][0, 0] == pytest.approx(min(0.5 * 0.8, 0.6)) and rep.n_complex_min.tolist() == [1]
    p, rep = one(mini_cat, "A1:A1_hyp/+ | A2:A2_lof/+ | B1:B1_lof/+")   # the free gene multiplies the complex factor
    assert p["fast.h1"][0, 0] == pytest.approx(min(0.8, 0.6) * 0.7) and rep.n_shared.tolist() == [1]
    p, rep = one(mini_cat, "A1:A1_gof/+ | A2:A2_lof/+")                 # a gain in a complex gene is a free factor
    assert p["fast.h1"][0, 0] == pytest.approx(1.6 * 0.6) and rep.n_complex_min.tolist() == [0]


def test_scale_shift_set_and_zygosity(cat_human, reg_human, mini_cat):
    base = reg_human.defaults()
    genos = ["MTNR1B:MTNR1B_risk/MTNR1B_risk | ADRA2A:ADRA2A_risk/ADRA2A_risk",   # shifts add: 0.05 + 0.05
             "MTNR1B:MTNR1B_risk/+",
             "G6PC2:G6PC2_lof/+", "G6PC2:G6PC2_lof/G6PC2_lof",                    # x0.5 ; =0
             "HK1:HK1_derep/+", "HK1:HK1_derep/HK1_derep",                        # =0.15 ; =0.30
             "GCK:GCK_lof/GCK_lof", "GCK:GCK_lof/GCK_common",                     # hom; compound het = product
             "TXNIP:TXNIP_null/TXNIP_null | BCL2L11:BCL2L11_null/+"]
    p, rep = compose(base, genos, cat_human)
    assert p["fast.gi_tone"][:2, 0].tolist() == pytest.approx([0.10, 0.025])
    assert p["fast.phi_G6PC2"][2:4, 0].tolist() == [0.06, 0.0]
    assert p["fast.v_HK"][4:6, 0].tolist() == [0.15, 0.30]
    assert p["fast.v_GK"][6:8, 0].tolist() == pytest.approx([0.05, 0.70 * 0.99])
    assert (p["slow.txnip"][8, 0], p["slow.bim"][8, 0]) == (0.0, 0.5)
    assert rep.n_shared.tolist() == [1, 0, 0, 0, 0, 0, 0, 0, 0]         # two genes on fast.gi_tone
    assert rep.n_effects.tolist() == [2, 1, 1, 1, 1, 1, 1, 2, 2]
    # mini catalog: scale and shift of one allele; het / hom magnitudes
    p, _ = one(mini_cat, "B1:B1_lof/+")
    assert (p["fast.h1"][0, 0], p["fast.h2"][0, 0]) == (0.7, 0.1)
    p, _ = one(mini_cat, "B1:B1_lof/B1_lof")
    assert (p["fast.h1"][0, 0], p["fast.h2"][0, 0]) == (0.3, 0.2)
    # theta = theta0 * m + d on the member's own base value
    base2 = mini_cat.registry.defaults().replace({"fast.h1": [1.0, 2.0], "fast.h2": [0.0, 0.3]})
    p, _ = compose(base2, ["B1:B1_lof/+", "B1:B1_lof/+"], mini_cat)
    assert p["fast.h1"][:, 0].tolist() == [0.7, 1.4] and p["fast.h2"][:, 0].tolist() == pytest.approx([0.1, 0.4])
    assert np.array_equal(p["slow.base"], base2["slow.base"])


def test_set_effects_and_conflicts(mini_cat):
    p, rep = one(mini_cat, "B1:B1_set/+")
    assert p["fast.h3"][0, 0] == 0.4
    p, rep = one(mini_cat, "B1:B1_set/B1_set2")                         # compound het: equal sets are fine
    assert p["fast.h3"][0, 0] == 0.4 and rep.n_effects.tolist() == [2]
    with pytest.raises(CompositionError, match="two different set effects on fast.h3"):
        one(mini_cat, "B1:B1_set/+ | C1:C1_set/+")                      # loader rule 6
    with pytest.raises(CompositionError, match="B1:B1_set/B1_set | C1:C1_set/C1_set"):
        compose(mini_cat.registry.defaults(), ["WT", "B1:B1_set/B1_set | C1:C1_set/C1_set"], mini_cat)
    assert issubclass(CompositionError, CatalogError)
    p, _ = one(mini_cat, "B1:B1_set/+ | C1:C1_flip/+")                  # a set effect replaces: scale is ignored
    assert p["fast.h3"][0, 0] == 0.4


def test_compound_heterozygotes(mini_cat, cat_human, reg_human):
    p, rep = one(mini_cat, "A1:A1_lof/A1_gof")                          # product of the two het effects
    assert p["fast.h1"][0, 0] == pytest.approx(0.5 * 1.6)
    assert sorted((a.allele, a.zygosity) for a in rep.applied(0)) == [("A1_gof", "het"), ("A1_lof", "het")]
    assert rep.n_shared.tolist() == [0]                                 # one gene: not a dose-response pair
    p, _ = one(mini_cat, "B1:B1_lof/B1_set")
    assert (p["fast.h1"][0, 0], p["fast.h2"][0, 0], p["fast.h3"][0, 0]) == (0.7, 0.1, 0.4)
    p, _ = compose(reg_human.defaults(), ["KCNJ11:KCNJ11_gof_mild/KCNJ11_E23K"], cat_human)
    assert p["fast.f_ATP"][0, 0] == pytest.approx(1.7 * 1.02)


def test_clipping_and_extrapolation_flags(mini_cat, cat_human, reg_human):
    base = mini_cat.registry.defaults()
    genos = ["A1:A1_lof/+",                 # 0.5: inside the domain [0.5, 2] and the bounds [0.1, 3]
             "B1:B1_lof/B1_lof",            # 0.3: inside the bounds, outside the domain -> extrapolated only
             "A1:A1_lof/A1_lof",            # 0.05: below the hard bound 0.1 -> clipped (and extrapolated)
             "C1:C1_big/C1_big",            # 9.0 -> 3.0 ; shift 0.9 -> 0.7
             "A1:A1_gof/A1_gof",            # 2.5: extrapolated only
             "WT"]
    p, rep = compose(base, genos, mini_cat)
    assert p["fast.h1"][:, 0].tolist() == [0.5, 0.3, 0.1, 3.0, 2.5, 1.0]
    assert p["fast.h2"][:, 0].tolist() == [0.0, 0.2, 0.0, 0.7, 0.0, 0.0]
    assert rep.clipped.tolist() == [False, False, True, True, False, False]
    assert rep.extrapolated.tolist() == [False, True, True, True, True, False]
    assert not p.out_of_bounds().any()
    events = {(e.row, e.param): (e.raw, e.value) for e in rep.clip_events}
    assert events == {(2, "fast.h1"): (0.05, 0.1), (3, "fast.h1"): (9.0, 3.0), (3, "fast.h2"): (0.9, 0.7)}
    # real catalog: three mitochondrial lesions leave the hard bound of fast.mt together
    g = "MT-TL1:MTTL1_3243_h30/MTTL1_3243_h30 | POLG:POLG_lof/POLG_lof | SLC19A2:SLC19A2_lof/SLC19A2_lof"
    p, rep = compose(reg_human.defaults(), [g, "POLG:POLG_lof/POLG_lof"], cat_human)
    assert p["fast.mt"][:, 0].tolist() == [reg_human["fast.mt"].lo, 0.6]
    assert rep.clipped.tolist() == [True, False] and rep.extrapolated.tolist() == [True, False]
    assert rep.n_shared.tolist() == [1, 0]


def test_unstated_and_developmental_flags(cat_human, reg_human):
    genos = ["HNF1A:HNF1A_lof/+", "HNF1A:HNF1A_lof/HNF1A_lof",          # SPEC 6.6 states the het values only
             "EIF2AK3:EIF2AK3_lof/+", "EIF2AK3:EIF2AK3_lof/EIF2AK3_lof",  # start value only in homozygotes
             "PDX1:PDX1_lof/PDX1_lof", "DYRK1A:DYRK1A_het/+", "IRS2:IRS2_red/IRS2_red"]
    p, rep = compose(reg_human.defaults(), genos, cat_human)
    assert rep.unstated.tolist() == [False, True, False, False, True, False, False]
    assert rep.developmental.tolist() == [False, False, False, True, True, True, False]
    assert p["init.B0"][:, 0].tolist() == [1.0, 1.0, 1.0, 0.2, 0.0, 0.8, 1.0]
    assert p["slow.perk"][2:4, 0].tolist() == [0.81, 0.02]
    assert p["org.G_ren"][:2, 0].tolist() == pytest.approx([7.0, 7.0])
    assert (p["env.S_mult"][6, 0], p["slow.rep"][6, 0], p["slow.id_frag"][6, 0]) == (1.5, 0.5, 1.3)
    assert not any(any(not m.stated for _, m in cat_human.allele(a).effects_at(z)) for a, z in CORE_SPEC.items())


def test_compose_matches_a_naive_reference_implementation(cat_human, reg_human, rng):
    """Random multi-locus genotypes over the whole catalog at random zygosities against a per-genotype loop."""
    reg = reg_human
    genes = [g for g in cat_human.genes.values() if g.alleles]
    genos = []
    while len(genos) < 300:
        loci = {}
        for i in rng.choice(len(genes), size=int(rng.integers(1, 6)), replace=False):
            g = genes[i]
            a = g.alleles[int(rng.integers(len(g.alleles)))].id
            mode = int(rng.integers(3))
            b = "+" if mode == 0 else a if mode == 1 else g.alleles[int(rng.integers(len(g.alleles)))].id
            loci[g.gene] = (a, b)
        genos.append(Genotype(loci))
    genos += [parse_genotype("MT-TL1:MTTL1_3243_h30/MTTL1_3243_h30 | POLG:POLG_lof/POLG_lof | "
                            "SLC19A2:SLC19A2_lof/SLC19A2_lof"),                    # fast.mt below its bound
              parse_genotype("INSR:INSR_lof/INSR_lof | PPARG:PPARG_lof/+ | TBC1D4:TBC1D4_lof/TBC1D4_lof | "
                            "AKT2:AKT2_lof/+ | PIK3R1:PIK3R1_lof/+")]             # env.S_mult above 64
    base = reg.defaults()

    def naive(genotype):
        scale, shift, sets, complex_ = {}, {}, {}, {}
        for gene_name, a, b in genotype.loci:
            g = cat_human.gene(gene_name)
            doses = [(a, "het")] if b == "+" else [(a, "hom")] if a == b else [(a, "het"), (b, "het")]
            per_gene = {}
            for allele_id, zyg in doses:
                al = g.allele(allele_id)
                for eff, mag in al.effects_at(zyg):
                    if eff.kind == "shift":
                        shift[eff.param] = shift.get(eff.param, 0.0) + mag.median
                    elif eff.kind == "set":
                        sets.setdefault(eff.param, set()).add(mag.median)
                    elif g.complex and al.cls in ("LoF", "hypomorph"):
                        per_gene[eff.param] = per_gene.get(eff.param, 1.0) * mag.median
                    else:
                        scale[eff.param] = scale.get(eff.param, 1.0) * mag.median
            for param, value in per_gene.items():
                key = (param, g.complex)
                complex_[key] = min(complex_.get(key, np.inf), value)
        for (param, _), value in complex_.items():
            scale[param] = scale.get(param, 1.0) * value
        out, clipped = {}, False
        for param in set(scale) | set(shift) | set(sets):
            if param in sets:
                if len(sets[param]) > 1:
                    return None, None
                raw = next(iter(sets[param]))
            else:
                raw = reg[param].default * scale.get(param, 1.0) + shift.get(param, 0.0)
            out[param] = min(max(raw, reg[param].lo), reg[param].hi)
            clipped |= out[param] != raw
        return out, clipped

    expected = [naive(g) for g in genos]
    keep = [i for i, (out, _) in enumerate(expected) if out is not None]
    assert len(keep) > 250
    p, rep = compose(base, [genos[i] for i in keep], cat_human)
    assert rep.clipped.tolist() == [bool(expected[i][1]) for i in keep] and rep.clipped[-2:].all()
    for row, i in enumerate(keep):
        out = expected[i][0]
        for name in cat_human.table.params:
            want = out.get(name, reg[name].default)
            assert p[name][row, 0] == pytest.approx(want, rel=1e-12, abs=1e-15), (genos[i].id, name)


def test_compose_input_errors(cat_human, cat_mouse, reg_human, reg_mouse, draws_human):
    base = reg_human.defaults()
    for text, message in (("NOPE:NOPE_lof/+", "unknown gene"), ("GCK:WFS1_lof/+", "has no allele"),
                          ("GCK:GCK_nope/+", "has no allele")):
        with pytest.raises(CatalogError, match=message):
            compose(base, [text], cat_human)
    with pytest.raises(ValueError, match="at least one genotype"):
        compose(base, [], cat_human)
    with pytest.raises(ValueError, match="rows"):
        compose(base.tile(3), ["WT", "WT"], cat_human)
    with pytest.raises(ValueError, match="mouse"):
        compose(reg_mouse.defaults(), ["WT"], cat_human)
    with pytest.raises(ValueError, match="member_index is required"):
        compose(base, ["GCK:GCK_lof/+"], cat_human, draws=draws_human)
    for bad in (np.array([64]), np.array([-1]), np.array([0.0]), np.array([0, 1])):
        with pytest.raises(ValueError, match="member_index"):
            compose(base, ["GCK:GCK_lof/+"], cat_human, draws=draws_human, member_index=bad)
    with pytest.raises(ValueError, match="profile"):
        compose(reg_mouse.defaults(), ["GCK:GCK_lof/+"], cat_mouse, draws=draws_human, member_index=np.array([0]))
    with pytest.raises(ValueError, match="different catalog"):
        partial = EffectDraws(("GCK_lof",), np.zeros((1, 1)), np.ones((1, 1)), np.zeros(1), 0, "human")
        compose(base, ["GCK:GCK_lof/+"], cat_human, draws=partial)
    with pytest.raises(ValueError, match="n_members, n_alleles"):
        EffectDraws(("GCK_lof",), np.zeros((1, 2)), np.ones((1, 2)), np.zeros(1), 0, "human")


def test_composing_100000_genotypes_is_fast(cat_human, reg_human):
    core = cat_human.panel("core")
    pairs = [a.genotype.combine(b.genotype) for a, b in itertools.combinations(core, 2) if a.gene != b.gene]
    genos = (pairs * 33)[:100_000]
    t0 = time.perf_counter()
    p, rep = compose(reg_human.defaults(), genos, cat_human)
    elapsed = time.perf_counter() - t0
    assert p.n == 100_000 and not rep.clipped.any() and elapsed < 10.0, elapsed
    shared = int((rep.n_shared[:3078] > 0).sum())                       # same-parameter (dose-response) core pairs
    assert shared == sum(_non_neutral_overlap(cat_human, a, b) for a, b in itertools.combinations(core, 2)
                         if a.gene != b.gene)
    assert 50 < shared < 400


def _non_neutral_overlap(catalog, a, b) -> bool:
    """True if two loci have a non-neutral effect on a common parameter at their screen zygosity."""
    def live(locus):
        return {e.param for e, m in catalog.allele(locus.id).effects_at(locus.zygosity)
                if not (e.kind == "scale" and m.median == 1.0)}
    shared = live(a) & live(b)
    same_complex = (catalog.gene(a.gene).complex is not None
                    and catalog.gene(a.gene).complex == catalog.gene(b.gene).complex)
    return bool(shared) and not same_complex


# ---------------------------------------------------------------------------------------------------------------------
# effect-size sampling (SPEC 6.5) - N12
# ---------------------------------------------------------------------------------------------------------------------
def test_draws_are_deterministic_stratified_and_standard_normal(cat_human):
    d = sample_effect_draws(cat_human, 256, 3, "human")
    assert d.z.shape == d.u.shape == (256, len(cat_human.alleles)) and d.n_members == 256
    assert d.allele_ids == tuple(sorted(cat_human.alleles)) and d.profile == "human" and d.seed == 3
    again = sample_effect_draws(cat_human, 256, 3, "human")
    assert np.array_equal(d.z, again.z) and np.array_equal(d.u, again.u)
    other = sample_effect_draws(cat_human, 256, 4, "human")
    assert not np.array_equal(d.z, other.z)
    assert np.all(np.isfinite(d.z)) and np.all((d.u >= 0) & (d.u < 1))
    assert np.abs(d.z.mean(axis=0)).max() < 0.05 and np.abs(d.z.std(axis=0) - 1.0).max() < 0.08
    # every allele's scores are stratified: one member per stratum of width 1 / n_members (n a power of two)
    d64 = sample_effect_draws(cat_human, 64, 3, "human")
    for col in (d64.index("GCK_lof"), d64.index("WFS1_lof"), 0, d64.n_alleles - 1):
        assert np.array_equal(np.sort(np.floor(ndtr(d64.z[:, col]) * 64)), np.arange(64))
        assert np.array_equal(np.sort(np.floor(d64.u[:, col] * 64)), np.arange(64))


def _max_abs_corr(z: np.ndarray) -> tuple[float, float]:
    corr = np.abs(np.corrcoef(z, rowvar=False)[np.triu_indices(z.shape[1], 1)])
    return float(corr.max()), float(np.mean(corr > 0.5))


def test_effect_scores_of_different_alleles_are_not_correlated(cat_human):
    """SPEC 11.1 assumption 11 (independent effect-size uncertainty). The raw scrambled Sobol design in about 600
    dimensions has strongly correlated allele pairs at ensemble size; the default pairing removes them."""
    d = sample_effect_draws(cat_human, 64, 3, "human")
    worst, share = _max_abs_corr(np.hstack([d.z, d.u]))
    assert worst < 0.65 and share < 2e-4                                # independent draws: about 0.55 and 5e-5
    assert _max_abs_corr(sample_effect_draws(cat_human, 256, 3, "human").z)[0] < 0.4
    raw = sample_effect_draws(cat_human, 64, 3, "human", decorrelate=False)
    raw_worst, raw_share = _max_abs_corr(raw.z)
    assert raw_worst > 0.8 and raw_share > 0.01                         # measured 0.91 and 0.029: why it is not used
    # the raw design is extensible (member i does not depend on n_members); the default pairing is not
    more = sample_effect_draws(cat_human, 256, 3, "human", decorrelate=False)
    assert np.array_equal(raw.z, more.z[:64]) and np.array_equal(raw.u, more.u[:64])
    assert not np.array_equal(d.z, sample_effect_draws(cat_human, 256, 3, "human").z[:64])
    assert np.array_equal(np.sort(raw.z, axis=0), np.sort(d.z, axis=0))  # same Sobol points, re-paired


@pytest.mark.parametrize("n_members", [32, 64, 128])
def test_default_pairing_gives_the_pair_statistics_of_independent_draws(cat_human, n_members):
    """The property ``decorrelate=True`` is there for (SPEC 6.5, 11.1 assumption 11): across the ensemble the
    scores of two different alleles are as uncorrelated as independent draws, so that the effect sizes of a pair
    do not move together and bias its per-pair summary (``P_syn``, quantiles of ``eps``). For independent scores
    the pairwise correlation ``r`` over ``n`` members has root mean square ``1/sqrt(n - 1)``; the raw Sobol rows
    are 11-17% above it and carry a heavy tail (measured on the packaged catalog, 43,956 allele pairs)."""
    n_pairs = len(cat_human.alleles) * (len(cat_human.alleles) - 1) // 2
    independent = 1.0 / math.sqrt(n_members - 1)
    for seed in (0, 1, 2, 11):
        raw = sample_effect_draws(cat_human, n_members, seed, "human", decorrelate=False)
        paired = sample_effect_draws(cat_human, n_members, seed, "human")
        # the same stratified scores per allele (a permutation of each column), only re-paired with the members
        assert np.array_equal(np.sort(raw.z, axis=0), np.sort(paired.z, axis=0))
        assert np.array_equal(np.sort(raw.u, axis=0), np.sort(paired.u, axis=0))
        r = np.corrcoef(paired.z, rowvar=False)[np.triu_indices(paired.n_alleles, 1)]
        r_raw = np.corrcoef(raw.z, rowvar=False)[np.triu_indices(raw.n_alleles, 1)]
        assert r.shape == (n_pairs,)
        rms = float(np.sqrt(np.mean(r ** 2)))
        assert rms == pytest.approx(independent, rel=0.02), (seed, rms)                 # measured within 0.8%
        assert abs(float(r.mean())) < 0.02 * independent                                # no common drift
        assert float(np.sqrt(np.mean(r_raw ** 2))) > 1.10 * independent                 # raw: 11-17% above
        # tails at 4 standard deviations of r: independent normal scores give about 6e-5 of the pairs (3 pairs)
        beyond = lambda x: int(np.sum(np.abs(x) > 4.0 * independent))
        assert beyond(r) <= 12 and beyond(r_raw) > 200, (seed, beyond(r), beyond(r_raw))    # measured 0-2, 258-1282
        if n_members == 64:                                                             # the default ensemble
            assert int(np.sum(np.abs(r) > 0.5)) <= 5 and float(np.abs(r).max()) < 0.6   # measured 0-2, 0.48-0.55
            assert int(np.sum(np.abs(r_raw) > 0.5)) > 1000 and float(np.abs(r_raw).max()) > 0.85   # 1273-1286, 0.88-0.94
        # the flip score of an allele is not tied to the size score of any allele either
        cross = np.corrcoef(np.hstack([paired.z, paired.u]), rowvar=False)[:paired.n_alleles, paired.n_alleles:]
        assert float(np.sqrt(np.mean(cross ** 2))) == pytest.approx(independent, rel=0.02)


def test_draws_table_and_errors(cat_human):
    d = sample_effect_draws(cat_human, 16, 3, "human")
    frame = d.to_frame()
    assert list(frame.columns) == ["member_id", "allele_id", "z", "flipped"] and len(frame) == d.z.size
    assert frame["flipped"].dtype == bool and d.index("GCK_lof") == d.allele_ids.index("GCK_lof")
    with pytest.raises(KeyError):
        d.index("NOPE")
    with pytest.raises(ValueError, match="profile"):
        sample_effect_draws(cat_human, 8, 0, "mouse")
    with pytest.raises(ValueError):
        sample_effect_draws(cat_human, 0, 0, "human")
    assert pickle.loads(pickle.dumps(d)).index("GCK_lof") == d.index("GCK_lof")


def test_sampled_magnitudes_follow_spec_6_5(cat_human, reg_human, draws_human):
    base = reg_human.defaults()
    members = np.arange(64)

    def z_of(allele_id):
        return draws_human.z[:, draws_human.index(allele_id)]

    # lognormal draw: ln m ~ N(ln median, (ln gsd)^2), truncated so that a loss stays a loss
    p, _ = compose(base, ["GCK:GCK_lof/+"] * 64, cat_human, draws=draws_human, member_index=members)
    want = np.minimum(0.70 * np.exp(np.log(1.15) * z_of("GCK_lof")), 1.0)
    assert np.allclose(p["fast.v_GK"][:, 0], want, rtol=1e-12) and np.all(p["fast.v_GK"] <= 1.0)
    assert np.unique(p["fast.v_GK"]).size == 64
    # het and hom forms share the score; the hom magnitude is an assumed prior and carries the ASSUMED floor
    # gsd 1.5 of loader rule 3 (only the het value 0.70 is the G01 anchor with gsd 1.15)
    p_hom, _ = compose(base, ["GCK:GCK_lof/GCK_lof"] * 64, cat_human, draws=draws_human, member_index=members)
    assert np.allclose(p_hom["fast.v_GK"][:, 0], np.minimum(0.05 * np.exp(np.log(1.5) * z_of("GCK_lof")), 1.0))
    gck = cat_human.alleles["GCK_lof"].effects[0]
    assert (gck.het.gsd, gck.hom.gsd) == (1.15, 1.5)
    # near-neutral median (|ln median| < 0.1): the draw is on the deviation from 1
    p, _ = compose(base, ["TFB1M:TFB1M_risk/TFB1M_risk"] * 64, cat_human, draws=draws_human, member_index=members)
    want = np.maximum(1.0 + (0.97 - 1.0) * np.exp(np.log(2.0) * z_of("TFB1M_risk")), SCALE_FLOOR)
    assert np.allclose(p["fast.mt"][:, 0], want, rtol=1e-12) and np.all(p["fast.mt"] < 1.0)
    # all effects of one allele share the score (three near-neutral effects of one common allele)
    p, _ = compose(base, ["TCF7L2:TCF7L2_risk/TCF7L2_risk"] * 64, cat_human, draws=draws_human, member_index=members)
    growth = np.exp(np.log(2.0) * z_of("TCF7L2_risk"))
    assert np.allclose(p["fast.exo"][:, 0], 1.0 - 0.03 * growth)
    assert np.allclose(p["fast.proc"][:, 0], 1.0 - 0.05 * growth)
    assert np.allclose(p["fast.a_inc"][:, 0], 0.8 * np.minimum(0.85 * growth, 1.0))        # |ln 0.85| > 0.1: lognormal
    # shifts scale with the same factor; set effects are not sampled
    p, _ = compose(base, ["MTNR1B:MTNR1B_risk/MTNR1B_risk | HK1:HK1_derep/+"] * 64, cat_human, draws=draws_human,
                   member_index=members)
    assert np.allclose(p["fast.gi_tone"][:, 0], np.clip(0.05 * np.exp(np.log(2.0) * z_of("MTNR1B_risk")), 0, 0.7))
    assert np.all(p["fast.v_HK"] == 0.15)
    # gains stay gains
    p, _ = compose(base, ["MEN1:MEN1_lof/+"] * 64, cat_human, draws=draws_human, member_index=members)
    assert np.all(p["slow.rep"] >= 1.0) and np.unique(p["slow.rep"]).size > 32


def test_sampled_values_edge_cases():
    kind = np.array([0, 0, 0, 0, 1, 2, 0])
    median = np.array([0.5, 2.0, 0.95, 1.0, 0.1, 0.3, 0.92])
    ln_gsd = np.log(np.array([2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 3.0]))
    zero, never, always = np.zeros(7), np.ones(7), np.zeros(7)
    assert np.array_equal(sampled_values(kind, median, ln_gsd, zero, zero, never), median)   # z = 0: the median
    big = sampled_values(kind, median, ln_gsd, zero, np.full(7, 4.0), never)
    assert big[0] == 1.0 and big[3] == 1.0 and big[5] == 0.3                               # loss truncated at 1
    assert big[1] == pytest.approx(32.0)
    assert big[2] == pytest.approx(1 - 0.05 * 16) and big[4] == pytest.approx(1.6)
    assert big[6] == SCALE_FLOOR                                                           # deviation below -1
    low = sampled_values(kind, median, ln_gsd, zero, np.full(7, -4.0), never)
    assert low[0] == pytest.approx(0.5 / 16) and low[1] == 1.0 and low[2] == pytest.approx(1 - 0.05 / 16)
    flipped = sampled_values(kind, median, ln_gsd, np.ones(7), zero, always)               # m -> 1/m, d -> -d
    assert np.allclose(flipped, [2.0, 0.5, 1 / 0.95, 1.0, -0.1, 0.3, 1 / 0.92])


def test_sign_flips(cat_human, reg_human, mini_cat):
    d = sample_effect_draws(cat_human, 1024, 5, "human")
    base = reg_human.defaults()
    members = np.arange(1024)
    col = d.index("SLC30A8_lof")
    flipped = d.flipped[:, col]
    assert 0.36 < flipped.mean() < 0.44                                 # sign_flip_prob 0.4
    assert np.array_equal(flipped, d.u[:, col] < 0.4)
    p, _ = compose(base, ["SLC30A8:SLC30A8_lof/+"] * 1024, cat_human, draws=d, member_index=members)
    q_ins = p["fast.q_ins"][:, 0]
    assert np.all(q_ins[flipped] <= 1.0) and np.all(q_ins[~flipped] >= 1.0)   # the direction is reversed
    unflipped = 1.0 + 0.10 * np.exp(np.log(3.0) * d.z[:, col])
    assert np.allclose(q_ins[~flipped], np.minimum(unflipped[~flipped], 2.0))
    assert np.allclose(q_ins[flipped], np.maximum(1.0 / unflipped[flipped], 0.1))
    # alleles without a flip prior never flip; the flip is one draw per allele and member
    assert not d.flipped[:, d.index("GCK_lof")].any() and d.flip_prob[d.index("GCK_lof")] == 0.0
    fox = d.flipped[:, d.index("FOXO1_red")]
    p, _ = compose(base, ["FOXO1:FOXO1_red/+"] * 1024, cat_human, draws=d, member_index=members)
    assert np.all((p["slow.f_ins"][:, 0] < 1.0) == fox) and 0.26 < fox.mean() < 0.34      # near-neutral x1.1
    for name in ("slow.id_frag", "slow.rep"):                           # a truncated gain sits at exactly 1
        assert np.all(p[name][fox, 0] <= 1.0) and np.all(p[name][~fox, 0] >= 1.0)
    # a flipped shift changes sign (and is then clipped at the lower bound of the handle, flagged)
    md = sample_effect_draws(mini_cat, 16, 1, "human")
    assert md.flipped[:, md.index("C1_flip")].all()
    p, rep = compose(mini_cat.registry.defaults(), ["C1:C1_flip/+"] * 16, mini_cat, draws=md,
                     member_index=np.arange(16))
    growth = np.exp(np.log(2.0) * md.z[:, md.index("C1_flip")])
    assert np.all(p["fast.h2"] == 0.0) and rep.clipped.all()
    assert np.allclose([e.raw for e in rep.clip_events if e.param == "fast.h2"], -0.1 * growth)
    assert np.allclose(p["fast.h3"][:, 0], np.clip(1.0 / np.minimum(0.5 * growth, 1.0), 0.1, 3.0))


def test_common_random_numbers_across_genotypes_of_a_member(cat_human, reg_human, draws_human):
    base = reg_human.defaults()
    genos = ["NFE2L2:NFE2L2_red/+", "NFE2L2:NFE2L2_red/+ | INS:INS_null/+",
             "NFE2L2:NFE2L2_red/+ | KCNJ11:KCNJ11_gof_mild/+ | WFS1:WFS1_lof/+", "INS:INS_null/+", "WT"]
    n_members = 8
    members = np.repeat(np.arange(n_members), len(genos))
    p, rep = compose(base.tile(len(members)), genos * n_members, cat_human, draws=draws_human, member_index=members)
    nrf2 = p["slow.nrf2"][:, 0].reshape(n_members, len(genos))
    f_ins = p["slow.f_ins"][:, 0].reshape(n_members, len(genos))
    assert np.array_equal(nrf2[:, 0], nrf2[:, 1]) and np.array_equal(nrf2[:, 0], nrf2[:, 2])   # bitwise, per member
    assert np.array_equal(f_ins[:, 1], f_ins[:, 3]) and np.all(nrf2[:, 3:] == 1.0) and np.all(f_ins[:, 4] == 1.0)
    assert np.unique(nrf2[:, 0]).size == n_members                      # but different between members
    # the same member gives the same parameters in a different batch and row order
    q, _ = compose(base, [genos[2]], cat_human, draws=draws_human, member_index=np.array([5]))
    assert np.array_equal(q.to_matrix()[0], p.to_matrix()[5 * len(genos) + 2])
    # paired draws make a pair of independent handles exactly additive in log-multipliers
    logs = np.log(p.to_matrix(["slow.nrf2", "slow.f_ins"]).reshape(n_members, len(genos), 2))
    assert np.array_equal(logs[:, 1], logs[:, 0] + logs[:, 3])


def test_median_draws_and_species_transfer(cat_human, cat_mouse, reg_human):
    genos = [loc.genotype for loc in cat_human.panel("core")] + [loc.genotype for loc in cat_human.panel("anchors")]
    nominal, _ = compose(reg_human.defaults(), genos, cat_human)
    med = EffectDraws.median(cat_human, n_members=2)
    assert not med.flipped.any() and med.n_members == 2
    sampled, _ = compose(reg_human.defaults(), genos, cat_human, draws=med, member_index=np.ones(len(genos), dtype=int))
    assert np.array_equal(sampled.to_matrix(), nominal.to_matrix())     # bitwise
    # loader rule 4: ln(gsd) x 1.5 when the profile is not in species_of_evidence
    th, tm = cat_human.table, cat_mouse.table
    assert th.allele_ids == tm.allele_ids and np.array_equal(th.param, tm.param)
    for allele_id, human_factor, mouse_factor in (("KCNJ11_E23K", 1.0, 1.5), ("GCK_lof", 1.0, 1.0),
                                                  ("DDIT3_null", 1.5, 1.0), ("HSPA5_red", 1.5, 1.5)):
        a = th.allele_index[allele_id]
        rec = np.flatnonzero((th.allele == a) & (th.kind == 0))
        gsd = np.array([m.gsd for z in ("het", "hom") for e, m in cat_human.allele(allele_id).effects_at(z)
                        if e.kind == "scale"])
        assert np.allclose(th.ln_gsd[rec], human_factor * np.log(gsd)), allele_id
        assert np.allclose(tm.ln_gsd[rec], mouse_factor * np.log(gsd)), allele_id
        assert cat_human.allele(allele_id).species_factor("human") == human_factor
