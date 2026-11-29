"""Screen core (U6): search space, runner, store, epistasis, controls - on the toy kernel.

SPEC test ids covered here: N08 (determinism and resume), N13 (epistasis formulas on planted interactions),
C01 (sham alleles give eps = 0 exactly), C02 (decoy loci never appear in a ranked table), plus the numbers of
SPEC 7.1 (set counts) and Appendix B.5 (classes of the six tabulated pairs).
"""
from __future__ import annotations

import itertools
import json
import math
import os
import pickle

import numpy as np
import pandas as pd
import pytest

from betacell.config import ConfigError, config_from_mapping, config_hash, run_dir
from betacell.engine.toy import TOY_F_WT, TOY_M0, ToyEvaluator, ToyModel, toy_evaluate
from betacell.params import ParamRegistry
from betacell.screen import controls, epistasis, runner, space, store
from betacell.screen.runner import EffectBackend, ScreenError, ToyBackend, run_chunk, run_screen, screen_status
from betacell.screen.space import NOMINAL_MEMBER, ParamEffect, ScreenLocus
from betacell.screen.store import RunStore, frame_hash, read_table, write_table

LN07 = math.log(0.7)
NAMES = ("slow.aox", "slow.q_mph", "slow.f_mis", "slow.fold", "fast.serca", "slow.chop", "fast.v_GK", "slow.bim")


def locus(gene: str, param: str, value: float = 0.7, *, kind: str = "scale", allele: str | None = None,
          zygosity: str = "het", module: str = "m", gsd: float = 1.0, **extra) -> ScreenLocus:
    return ScreenLocus(gene=gene, allele=allele or f"{gene}_lof", zygosity=zygosity,
                       effects=(ParamEffect(param, kind, value, gsd),), module=module, **extra)


def make_cfg(tmp_path, name: str = "t", *, ensemble: dict | None = None, seed: int = 11, **screen):
    table = {"kernel": "toy", "panel": "toy", "stages": ["N"], "chunk_rows": 4}
    table.update(screen)
    return config_from_mapping({"run": {"name": name, "out_dir": str(tmp_path), "seed": seed, "calibrated": False},
                                "ensemble": ensemble or {"n_members": 3}, "screen": table})


def planted_model(pairs=None, triples=None, linear=None) -> ToyModel:
    return ToyModel.planted(NAMES, pairs=pairs or {}, triples=triples or {},
                            linear=linear or {n: 0.3 for n in NAMES})


def result_hash(root) -> str:
    return RunStore(root).read_manifest()["result_hash"]


# =====================================================================================================================
# space: loci, enumeration, composition
# =====================================================================================================================
def _panel(n_alleles: int, three_allele_gene: bool = True) -> list[ScreenLocus]:
    """``n_alleles`` loci; one gene carries three alleles (as KCNJ11 in the core panel), all others one."""
    loci = [locus("G000", "slow.aox", allele=f"G000_a{i}") for i in range(3 if three_allele_gene else 1)]
    loci += [locus(f"G{i:03d}", "slow.aox") for i in range(1, n_alleles - len(loci) + 1)]
    return loci


def test_set_counts_of_the_core_panel_spec_7_1():
    core = _panel(79)                       # 79 dagger alleles in 77 genes
    assert len({l.gene for l in core}) == 77
    assert [space.count_sets(core, k) for k in (0, 1, 2)] == [1, 79, 3078]
    assert sum(1 for _ in space.enumerate_sets(core, 2)) == 3078
    prototype = _panel(68)                  # Appendix B.5: 68 loci, 2275 pairs (same-gene pairs excluded)
    assert sum(1 for _ in space.enumerate_sets(prototype, 2)) == space.count_sets(prototype, 2) == 2275


def test_enumerate_sets_order_exclusivity_and_triples():
    loci = _panel(9)
    assert list(space.enumerate_sets(loci, 0)) == [()]
    assert [s[0].id for s in space.enumerate_sets(loci, 1)] == [l.id for l in loci]
    triples = list(space.enumerate_sets(loci, 3))
    assert len(triples) == space.count_sets(loci, 3) == math.comb(9, 3) - (1 + 3 * 6)
    assert all(len({l.gene for l in t}) == 3 for t in triples)
    assert len(set(map(frozenset, ([l.id for l in t] for t in triples)))) == len(triples)
    with pytest.raises(ValueError):
        list(space.enumerate_sets(loci, -1))


def test_genotype_id_is_the_canonical_string_of_spec_3_2():
    gck = ScreenLocus("GCK", "GCK_lof", "het")
    wfs = ScreenLocus("WFS1", "WFS1_lof", "hom")
    assert space.genotype_id((wfs, gck)) == "GCK:GCK_lof/+ | WFS1:WFS1_lof/WFS1_lof"
    assert space.genotype_id(()) == "WT"
    assert space.genotype_id((ScreenLocus("fast.v_GK", "fast.v_GK*0.7", kind="param"),)) == "fast.v_GK:fast.v_GK*0.7"
    with pytest.raises(ValueError, match="mutually exclusive"):
        space.canonical_set((gck, ScreenLocus("GCK", "GCK_gof", "het")))


def test_zygosity_states_are_mutually_exclusive_states_of_one_allele():
    het = ScreenLocus("KCNJ11", "KCNJ11_lof", "het", effects=(ParamEffect("fast.gbar_KATP", "scale", 0.5),),
                      alt_effects=(ParamEffect("fast.gbar_KATP", "scale", 0.05),))
    other = locus("GCK", "fast.v_GK")
    states = space.zygosity_states([het, other])
    assert [l.id for l in states] == ["KCNJ11_lof@het", "KCNJ11_lof@hom", "GCK_lof@het"]
    assert states[1].effects[0].value == 0.05 and states[1].other_state() == het
    assert sum(1 for _ in space.enumerate_sets(states, 2)) == 2          # never het with hom of the same allele


def test_shared_params_count_only_effects_that_change_the_parameter():
    """SPEC 6.4 / 7.6: a set is a dose-response combination on a parameter only if two loci CHANGE it. A neutral
    effect (multiplier exactly 1 at this zygosity, as the catalog states for alleles whose homozygote alone acts,
    and as sham alleles are built) shares nothing."""
    gck = locus("GCK", "fast.v_GK", 0.7)
    pdx1 = ScreenLocus("PDX1", "PDX1_lof", "het", effects=(ParamEffect("fast.v_GK", "scale", 0.9),
                                                            ParamEffect("slow.f_ins", "scale", 0.8)))
    trmt = ScreenLocus("TRMT10A", "TRMT10A_lof", "het", effects=(ParamEffect("slow.f_mis", "scale", 1.1),
                                                                  ParamEffect("slow.f_ins", "scale", 1.0)),
                       alt_effects=(ParamEffect("slow.f_mis", "scale", 1.5), ParamEffect("slow.f_ins", "scale", 0.8)))
    sham = ScreenLocus("SHAM1", "SHAM1_null", "het", effects=(ParamEffect("fast.v_GK", "scale", 1.0),), kind="sham")
    tone = locus("MTNR1B", "fast.gi_tone", 0.05, kind="shift")
    no_tone = locus("ADRA2A", "fast.gi_tone", 0.0, kind="shift")
    setter = locus("INS", "slow.f_ins", 1.0, kind="set")
    assert ParamEffect("slow.f_ins", "scale", 1.0).is_neutral and ParamEffect("fast.gi_tone", "shift", 0.0).is_neutral
    assert not ParamEffect("slow.f_ins", "set", 1.0).is_neutral and not ParamEffect("slow.f_ins", "scale", 0.999).is_neutral
    assert trmt.params == ("slow.f_ins", "slow.f_mis") and trmt.active_params == ("slow.f_mis",)
    assert sham.params == ("fast.v_GK",) and sham.active_params == ()
    assert space.shared_params((gck, pdx1)) == ("fast.v_GK",)
    assert space.shared_params((pdx1, trmt)) == ()                 # TRMT10A het leaves slow.f_ins alone ...
    assert space.shared_params((pdx1, trmt.other_state())) == ("slow.f_ins",)      # ... its homozygote does not
    assert space.shared_params((gck, sham)) == () and space.shared_params((tone, no_tone)) == ()
    assert space.shared_params((pdx1, setter)) == ("slow.f_ins",)  # a set effect always acts
    assert space.shared_params((gck, pdx1, trmt, sham)) == ("fast.v_GK",)


def test_dose_response_flags_of_the_core_panel_agree_with_the_gene_layer(tmp_path):
    """The screen's same-parameter flag and ``genes.compose`` (``ComposeReport.n_shared`` plus the complex-minimum
    pairs) name the same core pairs: 135 of 3078 (15 more were flagged while neutral effects were counted)."""
    from betacell.genes.catalog import load_catalog
    from betacell.genes.compose import compose

    registry = ParamRegistry.load("human", calibrated=False)
    catalog = load_catalog(registry=registry)
    core = runner.CatalogBackend(catalog, "core", ToyEvaluator()).loci(make_cfg(tmp_path))
    pairs = list(space.enumerate_sets(core, 2))
    flagged = np.array([bool(space.shared_params(pair)) for pair in pairs])
    _, report = compose(registry.defaults(), [a.source.genotype.combine(b.source.genotype) for a, b in pairs], catalog)
    np.testing.assert_array_equal(flagged, (report.n_shared > 0) | (report.n_complex_min > 0))
    assert len(pairs) == 3078 and int(flagged.sum()) == 135
    by_id = {l.id: l for l in core}
    assert space.shared_params((by_id["TRMT10A_lof@het"], by_id["INS_null@het"])) == ()
    assert space.shared_params((by_id["EIF2AK3_lof@het"], by_id["CDK4_lof@het"])) == ()
    assert space.shared_params((by_id["KCNJ11_lof@het"], by_id["ABCC8_lof@het"])) == ("fast.gbar_KATP",)
    # start-value (developmental) loci of the core panel: the ones that change init.B0 at their screen zygosity
    assert {l.id for l in core if "init.B0" in l.active_params} == {"DYRK1A_het@het", "HNF1B_lof@het"}
    assert {l.id for l in core if "init.B0" in l.params} >= {"EIF2AK3_lof@het", "CDK4_lof@het"}        # x1 as het


def test_as_locus_adapts_a_duck_typed_catalog_locus():
    class Fake:
        id = allele = "GCK_lof"
        gene, zygosity, module, kind = "GCK", "het", "glucose_sensing", "gene"
        evidence_grade, mapping_confidence = "A", "high"

    adapted = space.as_locus(Fake)
    assert (adapted.gene, adapted.allele, adapted.zygosity, adapted.module) == ("GCK", "GCK_lof", "het",
                                                                               "glucose_sensing")
    assert adapted.evidence == "A" and adapted.mapping_confidence == "high" and adapted.source is Fake
    assert space.locus_gene(Fake) == "GCK" and space.as_locus(adapted) is adapted
    with pytest.raises(TypeError):
        space.as_locus(object())


def test_parameter_loci_of_the_map_spec_7_4(reg_human):
    loci = space.parameter_loci(reg_human, (0.7, 1.4))
    scalable = [h for h in reg_human.gene_handles() if not h.startswith("num.decoy_") and reg_human[h].default > 0]
    assert len(loci) == 2 * len(scalable) and all(l.kind == "param" for l in loci)
    assert not any(e.param.startswith("num.decoy_") for l in loci for e in l.effects)
    # the two levels of a handle exclude each other: pairs = C(2H, 2) - H, about the 6,100 evaluations of 7.5
    n_pairs = space.count_sets(loci, 2)
    assert n_pairs == math.comb(len(loci), 2) - len(scalable)
    assert 5000 < 1 + len(loci) + n_pairs < 7000
    with_sets = space.parameter_loci(reg_human, (0.7, 1.4), set_values={"slow.m_frac": (0.5, 1.0)})
    added = [l for l in with_sets if l.gene == "slow.m_frac"]
    assert [e.kind for l in added for e in l.effects] == ["set", "set"]


def test_compose_effects_rule_of_spec_6_4(p_human):
    a = locus("A", "slow.aox", 0.5)
    b = locus("B", "slow.aox", 0.8)
    c = locus("C", "slow.m_frac", 0.2, kind="shift")
    d = locus("D", "slow.m_frac", 0.3, kind="shift")
    e = locus("E", "slow.chop", 0.0, kind="set")
    out = space.compose_effects(p_human, [(), (a,), (a, b), (c, d), (e,), (a, c, e)])
    p = out.params
    assert p.n == 6
    np.testing.assert_array_equal(p["slow.aox"][:, 0], [1.0, 0.5, 0.5 * 0.8, 1.0, 1.0, 0.5])
    np.testing.assert_allclose(p["slow.m_frac"][:, 0], [0.0, 0.0, 0.0, 0.5, 0.0, 0.2], atol=1e-15)
    np.testing.assert_array_equal(p["slow.chop"][:, 0], [1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    assert not out.clipped.any() and not out.extrapolated.any()
    assert p.row_keys()[0] == p_human.row_keys()[0]                       # reference genotype = base row


def test_compose_effects_is_order_and_batch_independent(p_human, rng):
    loci = [locus(f"G{i}", name, 0.6 + 0.1 * i) for i, name in enumerate(NAMES[:5])]
    sets = [tuple(s) for k in (1, 2, 3) for s in itertools.combinations(loci, k)]
    keys = space.compose_effects(p_human, sets).params.row_keys()
    shuffled = [tuple(rng.permutation(np.array(s, dtype=object))) for s in sets]
    np.testing.assert_array_equal(space.compose_effects(p_human, shuffled).params.row_keys(), keys)
    for i in (0, 7, len(sets) - 1):                                       # alone = in the batch, bitwise
        assert space.compose_effects(p_human, [sets[i]]).params.row_keys()[0] == keys[i]


def test_compose_effects_clips_and_flags(p_human, reg_human):
    lo = reg_human["slow.aox"].lo
    out = space.compose_effects(p_human, [(locus("A", "slow.aox", 0.01),), (locus("B", "slow.aox", 0.9),)])
    np.testing.assert_array_equal(out.params["slow.aox"][:, 0], [lo, 0.9])
    np.testing.assert_array_equal(out.clipped, [True, False])
    np.testing.assert_array_equal(out.extrapolated, [True, False])
    dom = space.compose_effects(p_human, [(locus("K", "slow.K_P", 1.8),)])          # 3.8 * 1.8 > domain hi 6.0
    assert dom.extrapolated[0] and not dom.clipped[0]


def test_compose_effects_rejects_two_different_set_effects(p_human):
    a = locus("A", "slow.chop", 0.0, kind="set")
    b = locus("B", "slow.chop", 0.5, kind="set")
    with pytest.raises(ValueError, match="two different set effects"):
        space.compose_effects(p_human, [(a, b)])
    same = space.compose_effects(p_human, [(a, locus("C", "slow.chop", 0.0, kind="set"))])
    assert same.params["slow.chop"][0, 0] == 0.0


def test_effect_draws_follow_spec_6_5():
    z = np.array([-2.0, 0.0, 1.0, 3.0])
    no = np.zeros(4, dtype=bool)
    loss = space.sample_effect(ParamEffect("slow.aox", "scale", 0.5, 1.5), z, no)
    np.testing.assert_allclose(loss, np.minimum(0.5 * 1.5 ** z, 1.0))                # a loss stays <= 1
    assert loss[-1] == 1.0
    gain = space.sample_effect(ParamEffect("slow.aox", "scale", 2.0, 1.5), z, no)
    assert (gain >= 1.0).all() and gain[1] == 2.0
    near = space.sample_effect(ParamEffect("fast.f_ATP", "scale", 1.04, 2.0), z, no)  # draw on the deviation
    np.testing.assert_allclose(near, 1.0 + 0.04 * 2.0 ** z)
    flipped = space.sample_effect(ParamEffect("slow.aox", "scale", 0.5, 1.5), z, ~no)
    np.testing.assert_allclose(flipped, 1.0 / loss)
    shift = space.sample_effect(ParamEffect("slow.m_frac", "shift", 0.2, 1.5), z, np.array([0, 0, 1, 0], bool))
    np.testing.assert_allclose(shift, 0.2 * 1.5 ** z * np.array([1, 1, -1, 1]))
    assert (space.sample_effect(ParamEffect("slow.chop", "set", 0.0, 3.0), z, ~no) == 0.0).all()
    sham = space.sample_effect(ParamEffect("slow.aox", "scale", 1.0, 2.0), z, ~no)
    assert (sham == 1.0).all()                                                      # exactly, in every member


def test_common_random_numbers_and_stream_stability(p_human):
    het = ScreenLocus("A", "A_lof", "het", effects=(ParamEffect("slow.f_ins", "scale", 0.5, 1.5),
                                                    ParamEffect("slow.fold", "scale", 0.6, 1.5)),
                      alt_effects=(ParamEffect("slow.f_ins", "scale", 0.1, 1.5),))
    b = locus("B", "slow.q_mph", 0.7, gsd=1.3)
    draws = space.sample_locus_draws([het, b], 6, seed=5)
    assert set(draws.z) == {"A_lof", "B_lof"} and draws.z["A_lof"].shape == (6,)
    # independent of the rest of the panel and of the number of members
    alone = space.sample_locus_draws([het], 4, seed=5)
    np.testing.assert_array_equal(alone.z["A_lof"], draws.z["A_lof"][:4])
    assert not np.array_equal(space.sample_locus_draws([het], 4, seed=6).z["A_lof"], alone.z["A_lof"])
    members = np.array([2, 2, 2, NOMINAL_MEMBER])
    out = space.compose_effects(p_human, [(het,), (het, b), (het.other_state(),), (het,)], draws=draws,
                                member_ids=members).params
    z = draws.z["A_lof"][2]
    assert out["slow.f_ins"][0, 0] == out["slow.f_ins"][1, 0] == pytest.approx(min(0.5 * 1.5 ** z, 1.0))
    assert out["slow.fold"][0, 0] == pytest.approx(min(0.6 * 1.5 ** z, 1.0))     # one score for all effects
    assert out["slow.f_ins"][2, 0] == pytest.approx(min(0.1 * 1.5 ** z, 1.0))      # ... and for het and hom
    assert out["slow.f_ins"][3, 0] == 0.5                                          # nominal row: the median exactly
    frame = draws.frame()
    assert list(frame.columns) == ["member_id", "allele_id", "z", "flipped"] and len(frame) == 12


def test_sign_flip_is_one_bernoulli_per_allele_and_member():
    sure = locus("A", "slow.aox", 0.5, gsd=1.2, flip_prob=1.0)
    never = locus("B", "slow.aox", 0.5, gsd=1.2)
    draws = space.sample_locus_draws([sure, never], 50, seed=1)
    assert draws.flipped["A_lof"].all() and not draws.flipped["B_lof"].any()


# =====================================================================================================================
# space: pruning rules and beam
# =====================================================================================================================
def test_select_pairs_reasons_and_random_share():
    eps = np.array([0.05, 0.3, np.nan, 0.02, 0.0, 0.01, 0.0, 0.09, 0.0, 0.0, 0.0, 0.0])
    synthetic = np.zeros(12, dtype=bool)
    synthetic[3] = True
    censored = np.zeros(12, dtype=bool)
    censored[2] = True
    listed = np.zeros(12, dtype=bool)
    listed[4] = True
    pick = lambda seed: space.select_pairs(eps, threshold=0.1, synthetic=synthetic, censored=censored, listed=listed,
                                           random_frac=0.25, generator=np.random.default_rng(seed))
    reason = pick(0)
    assert list(reason[[1, 2, 3, 4]]) == ["eps", "censored", "synthetic", "listed"]
    assert (reason == "random").sum() == math.ceil(0.25 * 8) and reason[7] in ("", "random")
    np.testing.assert_array_equal(reason, pick(0))
    assert (space.select_pairs(eps, threshold=0.1, random_frac=0.0) != "").sum() == 1
    with pytest.raises(ValueError):
        space.select_pairs(eps, threshold=0.1, random_frac=0.5)


def test_select_triples_rules_of_spec_7_3():
    mods = ["er", "er", "redox", "redox", "apoptosis", "ion", "ion", "ion"]
    loci = [locus(f"G{i}", "slow.aox", module=m) for i, m in enumerate(mods)]
    hit = frozenset((loci[0].id, loci[1].id))
    means = {frozenset(("er", "redox")): 0.4, frozenset(("er", "apoptosis")): 0.3,
             frozenset(("redox", "apoptosis")): 0.2, frozenset(("er", "ion")): 0.5}
    chosen = space.select_triples(loci, hit_pairs=[hit], module_mean_abs=means, tau=0.15, random_frac=0.0)
    by_reason = {}
    for triple, reason in chosen:
        by_reason.setdefault(reason, []).append({l.id for l in triple})
    assert len(by_reason["pair"]) == 6 and all(hit <= t for t in by_reason["pair"])
    # (b): three modules whose three module-pair means all exceed tau: er x redox x apoptosis only
    expected = [{a.id, b.id, loci[4].id} for a in loci[:2] for b in loci[2:4]]
    assert sorted(map(sorted, by_reason["modules"])) == sorted(map(sorted, expected))
    total = space.count_sets(loci, 3)
    with_random = space.select_triples(loci, hit_pairs=[hit], module_mean_abs=means, tau=0.15, random_frac=0.1,
                                       generator=np.random.default_rng(3))
    n_random = sum(r == "random" for _, r in with_random)
    assert n_random == math.ceil(0.1 * (total - 10)) and len(with_random) == 10 + n_random


def test_beam_children_select_and_minimal_failing_sets():
    loci = [locus(f"G{i}", "slow.aox") for i in range(5)] + [locus("G0", "slow.fold", allele="G0_alt")]
    parents = [(loci[0], loci[1]), (loci[1], loci[2])]
    children = space.beam_children(parents, loci)
    ids = [frozenset(l.id for l in c) for c in children]
    assert len(ids) == len(set(ids)) == 6                 # {0,1,2} reached from both parents counts once
    assert all(len({l.gene for l in c}) == 3 for c in children)
    assert not any({"G0_lof@het", "G0_alt@het"} <= i for i in ids)
    assert len(space.beam_children(parents, loci, exclude=[ids[0]])) == 5

    keep = space.beam_select(["c", "a", "b", "d", "e"], np.array([1.0, 2.0, 1.0, 0.1, np.nan]),
                             np.array([False, False, False, True, False]), width=2)
    assert list(keep) == [2, 0]                           # lowest M11 among the non-failing; ties by id

    f = frozenset
    failing = {f(): False, f("a"): False, f("b"): False, f("c"): False, f("d"): True,
               f("ab"): True, f("ac"): False, f("bc"): False, f("abc"): True, f("cde"): True, f("ce"): False}
    minimal = space.minimal_failing_sets(failing)
    assert [m["loci"] for m in minimal] == [("d",), ("a", "b")]      # abc and cde contain a failing subset
    assert [m["complete"] for m in minimal] == [True, True]
    partial = space.minimal_failing_sets({f(): False, f("a"): False, f("b"): False, f("abc"): True})
    assert partial[0]["loci"] == ("a", "b", "c") and not partial[0]["complete"]
    assert (partial[0]["n_evaluated"], partial[0]["n_subsets"]) == (3, 7)


# =====================================================================================================================
# store
# =====================================================================================================================
def _mixed_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "genotype_id": ["WT", "A:A_lof/+ | B:B_lof/B_lof", 'odd,"name"'], "member_id": np.array([-1, 0, 7]),
        "M11": [2.23, 0.1 + 0.2, np.nan], "c11": np.array([0, -1, 1], dtype=np.int8),
        "hypo": [False, True, False], "class": np.array(["normal", "cell_loss", ""]),
        "loci": pd.Series([[], ["A_lof@het", "B_lof@hom"], ["x"]], dtype=object)})


@pytest.mark.parametrize("fmt", store.FORMATS)
def test_table_round_trip_is_exact_in_both_formats(tmp_path, fmt):
    frame = _mixed_frame()
    path = write_table(frame, tmp_path / "t", fmt=fmt)
    assert path.name == ("t.parquet" if fmt == "parquet" else "t.csv.gz") and store.table_exists(tmp_path / "t")
    back = read_table(tmp_path / "t")
    assert list(back.columns) == list(frame.columns)
    assert back["M11"].to_numpy()[1] == 0.1 + 0.2 and np.isnan(back["M11"].to_numpy()[2])     # bitwise floats
    assert back["member_id"].dtype == np.int64 and back["c11"].dtype == np.int64 and back["hypo"].dtype == bool
    assert back["loci"].tolist() == [[], ["A_lof@het", "B_lof@hom"], ["x"]]
    assert back["genotype_id"].tolist() == frame["genotype_id"].tolist() and back["class"].tolist()[2] == ""
    assert frame_hash(back) == frame_hash(frame)
    assert not list(tmp_path.glob("*.tmp"))


def test_frame_hash_is_format_independent_and_sensitive(tmp_path):
    frame = _mixed_frame()
    write_table(frame, tmp_path / "a", fmt="parquet")
    write_table(frame, tmp_path / "b", fmt="csv")
    assert frame_hash(read_table(tmp_path / "a")) == frame_hash(read_table(tmp_path / "b"))
    changed = frame.copy()
    changed.loc[0, "M11"] = np.nextafter(2.23, 3.0)
    assert frame_hash(changed) != frame_hash(frame)
    assert frame_hash(frame.assign(wall_ms=[1.0, 2.0, 3.0]), exclude=("wall_ms",)) == frame_hash(frame)
    write_table(frame, tmp_path / "a", fmt="csv")                 # a stem names one table: the other format goes
    assert [p.name for p in tmp_path.glob("a.*")] == ["a.csv.gz"]
    with pytest.raises(FileNotFoundError):
        read_table(tmp_path / "missing")
    with pytest.raises(ValueError):
        write_table(frame, tmp_path / "c", fmt="feather")


def test_run_store_parts_tmp_and_manifest(tmp_path, reg_human):
    st = RunStore(tmp_path / "run")
    assert st.read_manifest() is None and st.missing_parts("N", 3) == [0, 1, 2]
    st.write_part("N", 1, _mixed_frame())
    assert st.has_part("N", 1) and st.missing_parts("N", 3) == [0, 2]
    stale = st.part_stem("N", 0).with_name("part-00000.parquet.123.tmp")
    stale.write_bytes(b"partial")
    assert st.missing_parts("N", 3) == [0, 2] and st.clean_tmp() == 1 and not stale.exists()
    cfg = make_cfg(tmp_path)
    manifest = store.build_manifest(cfg, reg_human, status="running")
    st.write_manifest(manifest)
    back = st.read_manifest()
    assert back["config_hash"] == config_hash(cfg) and back["run_id"].endswith("-t")
    assert config_from_mapping(back["config"]) == cfg                              # the config verbatim
    assert back["model_version"] and back["seeds"]["run"] == 11 and "numpy" in back["versions"]
    assert set(back["sha256"]["registry"]) >= {"registry.yaml", "profile_human.yaml"}
    assert set(back["git"]) == {"commit", "dirty"} and back["scoreboard"] is None
    assert st.update_manifest(scoreboard={"N01": "pass"})["scoreboard"] == {"N01": "pass"}


# =====================================================================================================================
# epistasis formulas (N13)
# =====================================================================================================================
def toy_tables(model: ToyModel, sets: dict[str, dict[str, float]], member: int = NOMINAL_MEMBER):
    """evals and genotypes frames of ``toy_evaluate`` rows: ``sets[id] = {handle: log multiplier}``."""
    names = model.names
    x = np.array([[s.get(n, 0.0) for n in names] for s in sets.values()])
    evals = toy_evaluate(x, names, model=model).to_frame(list(sets))
    evals["member_id"] = member
    genotypes = pd.DataFrame({"genotype_id": list(sets),
                              "loci": pd.Series([sorted(s) for s in sets.values()], dtype=object)})
    return evals, genotypes


def all_subsets(x: dict[str, float], order: int) -> dict[str, dict[str, float]]:
    out = {"WT": {}}
    for k in range(1, order + 1):
        for combo in itertools.combinations(sorted(x), k):
            out["+".join(combo)] = {n: x[n] for n in combo}
    return out


def test_n13_planted_pair_interactions_are_recovered_exactly():
    beta = {("slow.aox", "slow.q_mph"): -6.0, ("slow.f_mis", "slow.fold"): 2.5, ("fast.serca", "slow.chop"): -4.0}
    model = planted_model(pairs=beta, linear={n: 0.1 * (i + 1) for i, n in enumerate(NAMES)})
    x = {n: v for n, v in zip(NAMES, (-0.36, -0.2, 0.41, -0.3, -0.25, 0.3, -0.1, 0.15))}
    evals, genotypes = toy_tables(model, all_subsets(x, 2))
    eps = epistasis.epistasis_table(evals, genotypes, tau=0.15)
    pairs = eps[eps["phenotype"] == "M11"].set_index("set_id")
    assert len(pairs) == math.comb(8, 2) and (pairs["censored"] == 0).all() and pairs["complete"].all()
    for a, b in itertools.combinations(sorted(x), 2):
        truth = model.beta(a, b) * x[a] * x[b]
        assert pairs.at[f"{a}+{b}", "eps_M"] == pytest.approx(truth, abs=1e-12)
        assert pairs.at[f"{a}+{b}", "eps_add"] == pairs.at[f"{a}+{b}", "eps_M"]
    planted = [f"{min(k)}+{max(k)}" for k in beta]
    assert (pairs.loc[planted, "class"] != "additive").all()
    assert (pairs.drop(index=planted)["class"] == "additive").all()
    assert set(eps["phenotype"]) == {"M11", "M7", "M_imm"}             # the same interaction on all three margins
    m7 = eps[eps["phenotype"] == "M7"].set_index("set_id")
    np.testing.assert_allclose(m7["eps_M"], pairs["eps_M"].reindex(m7.index), atol=1e-12)


def test_n13_purely_additive_toy_gives_zero():
    model = ToyModel.additive(NAMES)
    x = {n: v for n, v in zip(NAMES, (-0.36, -0.2, 0.41, -0.3, -0.25, 0.3, -0.1, 0.15))}
    evals, genotypes = toy_tables(model, all_subsets(x, 3))
    eps = epistasis.epistasis_table(evals, genotypes)
    assert len(eps) == 3 * (math.comb(8, 2) + math.comb(8, 3))
    assert np.abs(eps["eps_M"]).max() < 1e-12 and np.abs(eps["eps_add"]).max() < 1e-12
    assert (eps["class"] == "additive").all() and not eps["sign_epistasis"].any()


def test_n13_trigenic_formula_against_hand_computed_cases():
    m = dict(wt=2.0, a=1.5, b=1.75, c=2.25, ab=1.0, ac=1.75, bc=2.5, abc=0.5)
    # tau_abc = M_abc - M_ab - M_ac - M_bc + M_a + M_b + M_c - M_wt = 0.5 - 5.25 + 5.5 - 2.0 = -1.25
    assert float(epistasis.trigenic(m["abc"], m["ab"], m["ac"], m["bc"], m["a"], m["b"], m["c"], m["wt"])) == -1.25
    assert float(epistasis.eps_pair(m["ab"], m["a"], m["b"], m["wt"])) == -0.25
    # purely pairwise model: the third-order term vanishes, whatever the pair terms are
    assert float(epistasis.trigenic(2 + 1 + 2 + 3 - 0.5 + 0.25 + 1, 2 + 1 + 2 - 0.5, 2 + 1 + 3 + 0.25,
                                    2 + 2 + 3 + 1, 3, 4, 5, 2)) == 0.0
    # planted third-order term on top of planted pairs, through the table
    tau = {("slow.aox", "slow.q_mph", "slow.fold"): 4.0}
    beta = {("slow.aox", "slow.q_mph"): -6.0, ("slow.q_mph", "slow.fold"): 1.5}
    model = planted_model(pairs=beta, triples=tau)
    x = {"slow.aox": -0.36, "slow.q_mph": -0.5, "slow.fold": 0.3, "slow.chop": -0.2}
    evals, genotypes = toy_tables(model, all_subsets(x, 3))
    eps = epistasis.epistasis_table(evals, genotypes)
    tri = eps[(eps["order"] == 3) & (eps["phenotype"] == "M11")].set_index("set_id")
    for combo in itertools.combinations(sorted(x), 3):
        truth = model.tau(*combo) * math.prod(x[n] for n in combo)
        assert tri.at["+".join(combo), "eps_M"] == pytest.approx(truth, abs=1e-12)
    assert tri["tau"].eq(0.3).all()                         # noise floor of 8 terms = 2 x the floor of 4
    # eps_add of the triple = everything beyond the singles: three pair terms + the third-order term
    full = tri.loc["slow.aox+slow.fold+slow.q_mph"]
    pair_sum = sum(model.beta(a, b) * x[a] * x[b]
                   for a, b in itertools.combinations(("slow.aox", "slow.q_mph", "slow.fold"), 2))
    assert full["eps_add"] == pytest.approx(pair_sum + full["eps_M"], abs=1e-12)


def test_interaction_equals_inclusion_exclusion_at_any_order(rng):
    for order in (1, 2, 3, 4, 5):
        values = rng.normal(size=(2,) * order + (7,))
        direct = sum((-1) ** (order - sum(bits)) * values[bits] for bits in itertools.product((0, 1), repeat=order))
        np.testing.assert_allclose(epistasis.interaction(values, order), direct, atol=1e-12)
    with pytest.raises(ValueError):
        epistasis.interaction(np.zeros((2, 3)), 2)


def test_order_four_interaction_through_the_table_and_incomplete_sets():
    model = planted_model(pairs={("slow.aox", "slow.q_mph"): -3.0})
    x = {"slow.aox": -0.3, "slow.q_mph": -0.3, "slow.fold": -0.2, "slow.chop": 0.2}
    sets = all_subsets(x, 4)
    evals, genotypes = toy_tables(model, sets)
    eps = epistasis.epistasis_table(evals, genotypes)
    quad = eps[(eps["order"] == 4) & (eps["phenotype"] == "M11")].iloc[0]
    assert quad["eps_M"] == pytest.approx(0.0, abs=1e-12) and quad["complete"] and quad["tau"] == 0.6
    assert quad["eps_add"] == pytest.approx(-3.0 * 0.09, abs=1e-12)
    # a beam set whose triples were not evaluated: no pure fourth-order term, but the additive deviation stays
    kept = {k: v for k, v in sets.items() if len(v) != 3}
    evals, genotypes = toy_tables(model, kept)
    eps = epistasis.epistasis_table(evals, genotypes)
    quad = eps[(eps["order"] == 4) & (eps["phenotype"] == "M11")].iloc[0]
    assert np.isnan(quad["eps_M"]) and quad["class"] == "incomplete" and not quad["complete"]
    assert quad["eps_add"] == pytest.approx(-3.0 * 0.09, abs=1e-12)


def test_classes_of_spec_7_6_and_appendix_b1_item_11():
    wt = 2.23
    cls = lambda a, b, ab, tau=0.15: str(epistasis.classify(epistasis.eps_pair(ab, a, b, wt), ab, a, b, wt, tau))
    assert cls(1.9, 1.9, 1.57) == "additive"
    assert cls(1.95, 1.98, 1.02) == "synergistic"            # worse than the worse single
    assert cls(3.11, 3.17, 3.17) == "diminishing"            # two protective alleles under one ceiling
    assert cls(3.30, 2.86, 3.30) == "diminishing"            # one set-point allele masks the other
    assert cls(1.5, 1.6, 1.5) == "buffering"                 # same pathway: the pair equals its worse single
    assert cls(2.86, 3.36, 4.27) == "suppressive"            # SLC2A2 x MEN1 of B.5: eps +0.28, better than both
    assert cls(1.5, 2.5, 2.2) == "suppressive"               # b rescues a
    assert cls(1.5, 1.5, 1.9) == "sign_protective"           # each harmful alone, beneficial with the partner
    assert cls(2.0, 2.0, 1.9, tau=0.25) == "additive" and cls(2.0, 2.0, 1.9, tau=0.1) == "buffering"


def test_decision_table_of_spec_7_6_row_by_row():
    """Every row of the decision table of SPEC 7.6, with each boundary on the side the table puts it. Margins are
    binary fractions (wild type 2.0, tau = 0.25), so every comparison is exact."""
    wt, tau = 2.0, 0.25
    cls = lambda a, b, ab: str(epistasis.classify(epistasis.eps_pair(ab, a, b, wt), ab, a, b, wt, tau))
    flag = lambda a, b, ab: bool(epistasis.sign_epistasis(ab, a, b, wt, tau))
    # row 1: eps < -tau with sign epistasis - a protective allele (+0.5 alone) costs 0.5 in the partner background
    assert cls(2.5, 1.5, 1.0) == "sign_harmful" and flag(2.5, 1.5, 1.0)           # also below the worse single
    assert cls(2.5, 3.0, 2.5) == "sign_harmful" and flag(2.5, 3.0, 2.5)           # NOT below the worse single: the
    #                                                          earlier precedence filed this pair as "diminishing"
    # row 2: eps < -tau, no sign epistasis, below the worse single by more than tau
    assert cls(1.5, 1.5, 0.5) == "synergistic" and not flag(1.5, 1.5, 0.5)
    # row 3: eps < -tau, no sign epistasis, not below the worse single (M_ab = M_min - tau is "not below")
    assert cls(3.0, 3.0, 3.0) == "diminishing" and not flag(3.0, 3.0, 3.0)        # one ceiling
    assert cls(3.0, 3.0, 2.75) == "diminishing" and not flag(3.0, 3.0, 2.75)      # effect in background = -tau: no flip
    assert cls(3.0, 3.0, 2.5) == "sign_harmful"                                   # ... beyond -tau: row 1
    # row 4: |eps| <= tau (eps = +tau and eps = -tau are additive)
    assert cls(1.5, 1.5, 1.0) == "additive"
    assert cls(1.25, 1.5, 1.0) == "additive" and float(epistasis.eps_pair(1.0, 1.25, 1.5, wt)) == tau
    assert cls(1.25, 1.5, 0.5) == "additive" and float(epistasis.eps_pair(0.5, 1.25, 1.5, wt)) == -tau
    # row 5: eps > tau with sign epistasis - a harmful allele (-0.5 alone) gains 0.5 in the partner background
    assert cls(1.5, 1.5, 2.0) == "sign_protective" and flag(1.5, 1.5, 2.0)
    # row 6: eps > tau, no sign epistasis, above the worse single by more than tau
    assert cls(1.5, 2.5, 2.5) == "suppressive" and not flag(1.5, 2.5, 2.5)        # b masks the lesion a
    # row 7: eps > tau, no sign epistasis, not above the worse single (M_ab = M_min + tau is "not above")
    assert cls(1.0, 1.0, 1.0) == "buffering" and not flag(1.0, 1.0, 1.0)          # same pathway
    assert cls(1.0, 1.0, 1.25) == "buffering" and cls(1.0, 1.0, 1.5) == "sign_protective"


def test_decision_table_is_exclusive_and_exhaustive_and_sign_is_never_hidden(rng):
    """Random margins: exactly one class per pair, taken from the seven of the table; sign epistasis implies
    |eps| > 2 tau and always shows in the class; the old precedence (sign only for eps > tau) is told apart."""
    n, tau = 20000, 0.15
    wt = rng.uniform(1.5, 3.0, n)
    a, b, ab = (rng.uniform(-1.0, 4.5, n) for _ in range(3))
    eps = epistasis.eps_pair(ab, a, b, wt)
    klass = epistasis.classify(eps, ab, a, b, wt, tau)
    table = {"additive", "synergistic", "diminishing", "sign_harmful", "buffering", "suppressive", "sign_protective"}
    assert set(klass) == table                                # every row of the table occurs
    sign = epistasis.sign_epistasis(ab, a, b, wt, tau)
    worst = np.minimum(a, b)
    expected = np.select(
        [(eps < -tau) & sign, (eps < -tau) & (ab < worst - tau), eps < -tau,
         (eps > tau) & sign, (eps > tau) & (ab > worst + tau), eps > tau],
        ["sign_harmful", "synergistic", "diminishing", "sign_protective", "suppressive", "buffering"], "additive")
    np.testing.assert_array_equal(klass, expected)
    assert np.all(np.abs(eps[sign]) > 2.0 * tau)
    np.testing.assert_array_equal(sign, np.isin(klass, ("sign_harmful", "sign_protective")))
    # the flipping allele of a sign_harmful pair is protective alone and harmful in the partner background
    harmful = klass == "sign_harmful"
    flip_a = ((a - wt) > tau) & ((ab - b) < -tau)
    flip_b = ((b - wt) > tau) & ((ab - a) < -tau)
    np.testing.assert_array_equal(harmful, flip_a | flip_b)
    # under the earlier precedence these pairs were filed as synergistic or diminishing: both kinds exist
    assert (harmful & (ab < worst - tau)).sum() > 100 and (harmful & (ab >= worst - tau)).sum() > 100


@pytest.mark.parametrize("a, b, ab, eps, klass, synthetic", [
    # Appendix B.5 table (human, K = 1, wild type 2.23): M11 singles -> pair, eps_M, class, synthetic dx11
    (1.95, 1.98, 1.02, -0.69, "synergistic", False),         # KCNJ11_gof_mild x NFE2L2_red (dx7 only at STD)
    (2.27, 1.95, 1.17, -0.81, "synergistic", False),         # MTTL1_3243_h30 x KCNJ11_gof_mild
    (1.95, 2.08, 1.30, -0.50, "synergistic", False),         # KCNJ11_gof_mild x WFS1_lof (fails from S = 2.5)
    (1.95, 2.05, 1.36, -0.41, "synergistic", False),         # KCNJ11_gof_mild x ATP2A2_lof
    (1.14, 2.02, 0.23, -0.69, "synergistic", True),          # DYRK1A_het x HNF1A_lof
    (1.98, 2.02, 0.67, -1.09, "synergistic", True),          # NFE2L2_red x HNF1A_lof
])
def test_appendix_b5_pairs_are_scored_and_classified_as_printed(a, b, ab, eps, klass, synthetic):
    wt = 2.23
    t_fail = lambda m: 5.0 if m < 1.0 else np.nan              # STD is ladder level log2 S = 1
    evals = pd.DataFrame({"genotype_id": ["WT", "a", "b", "ab"], "member_id": NOMINAL_MEMBER,
                          "M11": [wt, a, b, ab], "c11": 0, "t_dx11": [t_fail(m) for m in (wt, a, b, ab)],
                          "t_dx7": np.nan, "F_end": 1.0, "invalid": False})
    genotypes = pd.DataFrame({"genotype_id": ["WT", "a", "b", "ab"],
                              "loci": pd.Series([[], ["a"], ["b"], ["a", "b"]], dtype=object)})
    row = epistasis.epistasis_table(evals, genotypes, tau=0.25, phenotypes=("M11",)).iloc[0]
    assert row["eps_M"] == pytest.approx(eps, abs=0.02)        # printed to two decimals from unrounded margins
    assert row["class"] == klass and bool(row["synthetic"]) == synthetic
    assert row["eps_min"] == pytest.approx(ab - min(a, b)) and -1.0 <= row["eps_scaled"] < 0.0


#: Appendix B.5, K = 1: M11 of the wild type, the 68 singles and the C(68, 2) pairs of the validation prototype's
#: nominal screen (int16 of 64 x M11; -32768 = same-gene pair, not run), then the censor flags (int8), then
#: "dx11 at STD" (uint8). zlib + base85. Source: proto/screen_K1_table.pkl of the validation run (RUN-V).
_B5_K1 = (
    "c-rk)&ubf35FSxVkEQg~LytX$Qc5YMgd9pJ!I)4?38okmj0wRAA%qZ%5R0-bi&(_62qT0r#uyV!2*wy=j4{SBLKtI$F~)>aLMb`*"
    "Q2Hmh-+b>$kz`q+aZ`sxJLv81`!O?b=9`(fiseLn*_4!2Bo<d9+$%DRzA~O;P)UkX!<#1oTBQQ##!^R5g!dxaL$m=%`y<(xM|N%#"
    ">kFU}c?J$8nF43!9pV?0@@#9eDtlPDD!<CE9ANfu@;jam<ro^C;NC#bkvs+OL$rsohM79@LUz!v<45wBY(rvGPDw97`=AEyP1yhy"
    "<@3aovm;ps*Qexlf_chijqM+@Ak&!TOB&j$rhz!Hig_+bmb=YCXBSk2)qK03JmwTJ?tym(Z+Wiqpj(W7rDgP`LD#W6A6)O?=a7$U"
    "xfpJtRI!_FXuB?3Sl__PHN0(tR`I-x{uR&~?rSoSnL46-()VS|{8N_XF=&(Y9ClkJJ;$mAP+C5L6?PzL9ldM#ZP>Z<Z1*GyU4CJk"
    "#%}J)eLkn;o=jr*Gw7K{-+erdV}_16@N5$AlW40lf$?efC$WPf`e!h^ioS8s7uZ)4&o?l8%JNB(?y$`PU!$;_L851|QXvxScn<Jn"
    "(3Quyj?80LOpHeGXNLARNNm7fW#VnmBJn2d@Z>Cj<bV_s^9G43v4%PEfG8*ph=SvuC|Kze1t~^BK;BA*OTk8gJdg)2b}&xM7l4f%"
    "RwxP;eL1uaJmV2HRrwh@JH*?*`~a`q#akZpHsRSUC<D)C=!<JW$dj`aR%E!Mg*+E)v<)EH>^S6}BlM_*kkJrA=MZaRj?`=fyJ!!%"
    "HekQLJwm_EZeor`!H?Ln+T<=;&+>^#4%=#%ohxlS`+e=)@^N>zX+o-z-@q!}%?PEo>>PI4+4$JVG=2`jvySyGnGt5qa%7G&BBJY<"
    "97|jiL*{yq%u(c{ES{&Snc-6*wPXf%kF${IgLh=nr{tnnX$~AJ)FnnfG7>9R;$|DuArXEX5|bFehj+s%CXb5cR)>wdGnd26Rm5+G"
    "mhmw+Ni=2AyFpwy?Dr5ibxLs|H_y1#%rygEcgUwmPMw*nY%T54ekJBj6JuHH%PK}x*8)cO$fL+LA@;Pyy$0y_fb$&U^qBfja#qk0"
    "^*QU$UX+%4Q0jG{v|u%i7>&yorHwX9PY`iFQ0g(ldr>-jt`3IGJ}qSW9d*#{QwPJY44}K2vbnyu4p#rSdaHKwi3g7;$<QJt;x%A}"
    "QeWhVZR438S+v;LCStP4IY*G-A|t6x!>2^bu#KoqhIvbAhE-C1u6zr~aV}~>ivDh4t#0S8LxUvfd+cru<71Sl-YVFNI%APBOK+L@"
    "@v*)JT4Zif6jtHel0`%fZ%3$jX6{p3zz65&=#RnA;7TL3M)KJ%w2@qb9+5?Ik@iwN@3Y!_ZBIY6_G+L{<4Mt#8;E3w)^Hg|9`mF_"
    "YoyUOY*c!*-6rD1<?IdgX;i9xCh$Clc^QrvPk4-MkJ(KrO`QTr%Tr1Y?Y8wyK#%XRj(XO=%IyYlmcsM6J<$}~5uLVKzdO2%jP5)n"
    "?OL0Jqz3$PKDzS*Z4%h0GQ3gbTIIXn#di<ZF#7Cv@YPe;gsp0=TpYIfX3u%h<f4}z?9N4M`&VmQpoKzU$bkfH7tm(xS<r#EBI=g|"
    "Ix@)E_vCBnJcYTVJQX?^aV(c<`oy<YBfPKzt(>bsCgv}$K;1dy;L<td^||%Sd?r3aw5Qyqkx&EYCi<23c|s@wk1r@WiC<`|UY!)M"
    "oreT-8eg>@FnOzi`r67f1$!DlWYmnarg<GTD`gRGD#(_tAd#&gOKoHa<bMk>?(&@DU2x9%Z*b-!Hq(9bWgZC2F<*WM?IywNC+sWB"
    "k?wq{XS43TJnT~q-GS9`2|08PmOJE^+9|&p)_H#j%F3sSS)h9neLFzuHownw?jrA}%v+l8RO{I4|JdsP4Xkkux|@8TYwPc}^L?J*"
    "W%_MZxA|(Tov#j1lk)Ip!JaO<^Hup0D_bYcmhS@UeG9uO46Nt<R*hhlJ8)IQo}@L$y+oKpulN^uWuM=^P26{}uPv<kDB;1bHCTBS"
    "K5Jm?fU~yvU3|!|!38|cQR<X@fcaWq>g<_=4u)d38^r1s&jzNd>8WedqN*3Gv;S)DMo0cGGJm&b_U3P`fJ?y1hum8gzZJZ1b9YU&"
    "3%nn+y=tP{WYiX(ORR=^Dwvk9uvW2loB1Gb^RUvCUG?f2k$enUpCOxE#|~~{zaykC*^bHI{1!Z*&Gr9`XQXYm`ZfA3ev{DCVO7>F"
    "G)7$`i$}Mud0<agWqir~40}$1rbwe~XL!=+{ZFCX=YNK>wQb1LMwti<EatLoD?L8y%=|B(T8K3#gqT_U%C0lH^6Tuq75^3(e|QbA"
    ";WfO5*YLVzEqm9iS>lS<Uz$bYvK$guXZpl2!ro5T3{7{n`Xq+7en+>Ec;oyNuPgmM$~K8t_w<>f*M+8PkG<*ZAAf%WPX"
)


def test_appendix_b5_class_counts_of_the_nominal_screen():
    """The nominal singles + pairs screen of Appendix B.5 (68 loci, human, K = 1), scored by this module.

    The printed class counts are reproduced with the relevance floor 0.25 as the class threshold (35 + 22 = 57 =
    the pairs below -0.25; 8 = the pairs above +0.25); the six censored pairs are outside the printed counts.
    """
    import base64
    import zlib

    raw = zlib.decompress(base64.b85decode(_B5_K1))
    n_rows = 1 + 68 + math.comb(68, 2)
    margin = np.frombuffer(raw[:2 * n_rows], dtype="<i2")
    censor = np.frombuffer(raw[2 * n_rows:3 * n_rows], dtype="i1")
    fails = np.frombuffer(raw[3 * n_rows:], dtype="u1")
    sets = [[]] + [[f"L{i:02d}"] for i in range(68)] + [[f"L{i:02d}", f"L{j:02d}"]
                                                        for i, j in itertools.combinations(range(68), 2)]
    run = margin != -32768
    ids = np.array(["+".join(s) or "WT" for s in sets], dtype=object)
    evals = pd.DataFrame({"genotype_id": ids[run], "member_id": NOMINAL_MEMBER, "M11": margin[run] / 64.0,
                          "c11": censor[run].astype(np.int64), "t_dx11": np.where(fails[run] == 1, 1.0, np.nan),
                          "t_dx7": np.nan, "F_end": 1.0, "invalid": False})
    genotypes = pd.DataFrame({"genotype_id": ids[run],
                              "loci": pd.Series([s for s, keep in zip(sets, run) if keep], dtype=object)})
    assert evals["M11"].iloc[0] == pytest.approx(2.23, abs=0.005)                 # wild-type M11
    assert not fails[1:69].any()                                                  # 68 singles without dx11 at STD
    eps = epistasis.epistasis_table(evals, genotypes, tau=0.25, phenotypes=("M11",))
    assert len(eps) == 2275                                                       # same-gene pairs excluded
    exact = eps[eps["censored"] == 0]
    assert len(eps) - len(exact) == 6 and (eps.loc[eps["censored"] != 0, "censored"] == -1).all()
    value = exact["eps_M"]
    assert ((value.abs() <= 0.1).sum(), len(exact)) == (2099, 2269)               # 92.5%
    assert ((value < -0.25).sum(), (value > 0.25).sum()) == (57, 8)
    assert (round(value.min(), 2), round(value.max(), 2)) == (-1.09, 0.59)
    counts = exact["class"].value_counts().to_dict()
    positive = sum(counts.get(k, 0) for k in epistasis.PROTECTIVE_CLASSES)
    # B.5 prints additive / diminishing / synergistic / positive = 2204 / 35 / 22 / 8. With the decision table of
    # SPEC 7.6 one of the 35 is sign_harmful: GCK_lof het (3.30) x SLC2A2_lof hom (2.86) -> 3.02, where the SLC2A2
    # allele (+0.63 alone) costs 0.28 in the GCK background
    assert (counts["additive"], counts["diminishing"], counts["sign_harmful"], counts["synergistic"], positive) == (
        2204, 34, 1, 22, 8)
    harmful = exact[exact["class"] == "sign_harmful"].iloc[0]
    assert harmful["eps_M"] == pytest.approx(-0.91, abs=0.01) and harmful["M_set"] == pytest.approx(3.02, abs=0.005)
    assert harmful["M_worst"] == pytest.approx(2.86, abs=0.005) and bool(harmful["sign_epistasis"])
    assert int(eps["synthetic"].sum()) == 31                                      # synthetic dx11 at STD
    # the six censored pairs fail at every level: an upper bound on eps_M that still settles the class. In two of
    # them the partner of HNF1A_lof is protective on M11 alone (above the wild type by more than tau): sign_harmful
    censored = eps[eps["censored"] != 0]
    assert censored["class"].value_counts().to_dict() == {"synergistic": 4, "sign_harmful": 2}
    assert (censored.loc[censored["class"] == "sign_harmful", "M_worst"] < 2.23).all()      # HNF1A_lof het, 2.02
    # with the noise floor tau = 0.15 of SPEC 7.6 more pairs leave "additive"
    at_tau = epistasis.epistasis_table(evals, genotypes, tau=0.15, phenotypes=("M11",))
    assert (at_tau.loc[at_tau["censored"] == 0, "class"] == "additive").sum() == 2146


def test_eps_f_floors_the_functional_mass_itself_not_its_ratio_to_the_wild_type():
    """SPEC 7.6: eps_F = ln F_ab - ln F_a - ln F_b + ln F_wt with every F floored at 1e-3 (absolute, fraction of
    the reference adult cell number). Flooring ln(F/F_wt) instead - what the code did - is off by ln F_wt per
    floored term: 0.27 at STD, where the wild type has F = 1.31 (Appendix B.4)."""
    F_wt, F_a, F_b = 1.31, 1.07, 0.84
    floor = 1.0e-3

    def eps_F(F_ab: float, wild: float = F_wt) -> float:
        evals = pd.DataFrame({"genotype_id": ["WT", "a", "b", "ab"], "member_id": NOMINAL_MEMBER,
                              "M11": [2.23, 1.95, 1.98, 1.02], "c11": 0, "t_dx11": np.nan, "t_dx7": np.nan,
                              "F_end": [wild, F_a, F_b, F_ab], "invalid": False})
        evals["lnF"] = np.log(np.maximum(evals["F_end"], 1e-9) / wild)       # the 5.5 metric: not used for eps_F
        genotypes = pd.DataFrame({"genotype_id": ["WT", "a", "b", "ab"],
                                  "loci": pd.Series([[], ["a"], ["b"], ["a", "b"]], dtype=object)})
        return float(epistasis.epistasis_table(evals, genotypes, f_floor=floor, phenotypes=("M11",))["eps_F"].iloc[0])

    spec = lambda F_ab, wild=F_wt: (math.log(max(F_ab, floor)) - math.log(F_a) - math.log(F_b) + math.log(wild))
    relative = lambda F_ab: (max(math.log(F_ab / F_wt), math.log(floor)) - math.log(F_a / F_wt)
                             - math.log(F_b / F_wt))                         # the earlier (wrong) definition
    # above the floor the two definitions are the same number
    assert eps_F(0.39) == pytest.approx(spec(0.39), abs=1e-12) == pytest.approx(relative(0.39), abs=1e-12)
    # an extinct pair: the SPEC value, which differs from the relative floor by exactly ln F_wt
    for F_ab in (0.0, 1e-9, 5e-4):
        assert eps_F(F_ab) == pytest.approx(spec(F_ab), abs=1e-12)
        assert eps_F(F_ab) == pytest.approx(math.log(floor) - math.log(F_a * F_b / F_wt), abs=1e-12)
    assert relative(1e-9) - eps_F(1e-9) == pytest.approx(math.log(F_wt), abs=1e-12)          # 0.27
    assert abs(relative(1e-9) - eps_F(1e-9)) > 0.25
    # between the two floors (1e-3 < F < 1e-3 F_wt would be floored by the relative rule only)
    assert eps_F(1.2e-3) == pytest.approx(spec(1.2e-3), abs=1e-12) and relative(1.2e-3) != pytest.approx(spec(1.2e-3))
    # the wild-type term is ln F_wt (it is not 0), and a floored wild type is floored too
    assert eps_F(0.39, wild=1.0) - eps_F(0.39, wild=F_wt) == pytest.approx(-math.log(F_wt), abs=1e-12)
    assert eps_F(0.39, wild=1e-6) == pytest.approx(spec(0.39, floor), abs=1e-12)
    # no F_end column: eps_F cannot be computed from lnF, and that is an error, not a silent NaN
    evals = pd.DataFrame({"genotype_id": ["WT", "a"], "member_id": NOMINAL_MEMBER, "M11": [2.23, 1.9], "c11": 0,
                          "lnF": 0.0, "invalid": False})
    genotypes = pd.DataFrame({"genotype_id": ["WT", "a"], "loci": pd.Series([[], ["a"]], dtype=object)})
    with pytest.raises(ValueError, match="F_end"):
        epistasis.epistasis_table(evals, genotypes)


def test_eps_f_floor_binds_on_the_toy_kernel_and_matches_spec_7_6():
    """The toy kernel reports F_end below the 1e-3 floor for strongly failing sets; eps_F of such a pair is the
    SPEC formula evaluated by hand from the four F_end values."""
    model = planted_model(pairs={("slow.aox", "slow.q_mph"): -6.0}, linear={n: 1.0 for n in NAMES})
    x = {"slow.aox": -0.9, "slow.q_mph": -0.9}
    evals, genotypes = toy_tables(model, all_subsets(x, 2))
    F = evals.set_index("genotype_id")["F_end"]
    assert F["WT"] == TOY_F_WT and F["slow.aox+slow.q_mph"] < 1e-3 < F["slow.aox"]           # the floor binds
    eps = epistasis.epistasis_table(evals, genotypes, phenotypes=("M11",)).iloc[0]
    by_hand = math.log(1e-3) - math.log(F["slow.aox"]) - math.log(F["slow.q_mph"]) + math.log(TOY_F_WT)
    assert eps["eps_F"] == pytest.approx(by_hand, abs=1e-12)
    lnF = evals.set_index("genotype_id")["lnF"]
    relative = max(lnF["slow.aox+slow.q_mph"], math.log(1e-3)) - lnF["slow.aox"] - lnF["slow.q_mph"]
    assert relative - eps["eps_F"] == pytest.approx(math.log(TOY_F_WT), abs=1e-12)


def test_eps_scaled_and_eps_min():
    wt, a, b = 2.0, 1.5, 1.0
    additive = a + b - wt
    scaled = lambda ab: float(epistasis.eps_scaled(epistasis.eps_pair(ab, a, b, wt), min(a, b), additive, -1.0))
    assert scaled(additive) == 0.0
    assert scaled(min(a, b)) == 1.0                           # complete masking: the pair equals its worse single
    assert scaled(-1.0) == -1.0                               # the pair falls to the lower bracket
    assert scaled(0.75) == pytest.approx(0.5) and scaled(-0.25) == pytest.approx(-0.5)
    assert scaled(1.8) == 1.0                                 # clipped to [-1, 1]
    assert np.isnan(epistasis.eps_scaled(0.3, 2.0, 2.0))      # no room between the worse single and additivity
    assert float(epistasis.eps_min(0.75, a, b)) == -0.25


def test_n13_censoring_propagates_as_inequality():
    signs = np.array([1.0, -1.0, -1.0, 1.0])                  # M_ab - M_a - M_b + M_wt
    direction = lambda *c: int(epistasis.censor_direction(np.array(c), signs))
    assert direction(0, 0, 0, 0) == 0
    assert direction(-1, 0, 0, 0) == -1                       # pair at the lower bracket: eps <= reported
    assert direction(1, 0, 0, 0) == 1
    assert direction(0, -1, 0, 0) == 1                        # a single at the lower bracket: eps >= reported
    assert direction(0, 1, 1, 0) == -1
    assert direction(-1, -1, 0, 0) == 2                       # pull both ways: nothing can be said

    # through the toy kernel: singles that survive, pairs that hit the lower bracket
    model = planted_model(pairs={("slow.aox", "slow.q_mph"): -6.0, ("slow.fold", "slow.chop"): -4.0},
                          linear={"slow.aox": 1.0, "slow.q_mph": 1.0, "slow.fold": 4.2, "slow.chop": 0.5})
    x = {"slow.aox": -0.8, "slow.q_mph": -0.8, "slow.fold": -0.8, "slow.chop": -0.5}
    evals, genotypes = toy_tables(model, all_subsets(x, 2))
    assert evals.set_index("genotype_id").at["slow.aox+slow.q_mph", "c11"] == -1
    assert evals.set_index("genotype_id").at["slow.fold", "c11"] == -1
    eps = epistasis.epistasis_table(evals, genotypes)
    m11 = eps[eps["phenotype"] == "M11"].set_index("set_id")
    top = m11.loc["slow.aox+slow.q_mph"]                      # only the pair is censored: an upper bound that
    assert top["censored"] == -1 and top["class"] == "synergistic" and top["eps_M"] < -0.15      # settles the class
    low_single = m11.loc["slow.chop+slow.fold"]               # pair AND a single censored: indeterminate
    assert low_single["censored"] == 2 and low_single["class"] == "censored"
    one_single = m11.loc["slow.aox+slow.fold"]                # pair and single censored
    assert one_single["censored"] != 0 and one_single["class"] == "censored"
    assert (m11.loc[["slow.aox+slow.chop", "slow.chop+slow.q_mph"], "censored"] == 0).all()

    # summary: censored members are counted, excluded from the quantiles, and still count towards P_syn where
    # the inequality settles it
    frames = []
    for member, shift in enumerate((0.0, 0.2, 0.3, 0.4)):     # members 2 and 3: the pair is above the bracket
        xm = {**x, "slow.aox": -0.8 + shift, "slow.q_mph": -0.8 + shift}
        frames.append(toy_tables(model, all_subsets(xm, 2), member)[0])
    ens = epistasis.epistasis_table(pd.concat(frames, ignore_index=True), genotypes)
    summary = epistasis.summarize(ens, pd.concat(frames, ignore_index=True), genotypes).set_index(
        ["set_id", "phenotype"]).loc[("slow.aox+slow.q_mph", "M11")]
    rows = ens[(ens["set_id"] == "slow.aox+slow.q_mph") & (ens["phenotype"] == "M11")]
    exact = rows[rows["censored"] == 0]["eps_M"]
    assert summary["n_members"] == 4 and summary["n_censored"] == (rows["censored"] != 0).sum() == 2
    assert summary["median"] == pytest.approx(exact.median()) and summary["P_syn"] == 1.0
    assert not summary["robust"]                              # half of the members censored: above 20%


def test_synthetic_definition_driven_dose_response_and_invalid_flags():
    wt = 2.23
    base = dict(member_id=NOMINAL_MEMBER, c11=0, c7=0, F_end=1.0, invalid=False)
    ids = ["WT", "a", "b", "c", "ab", "ac", "bc"]
    evals = pd.DataFrame({"genotype_id": ids, "M11": [wt, 1.6, 1.5, 0.8, 0.7, 0.5, 1.2],
                          "M7": [wt, 1.6, 1.5, 0.8, 0.7, 0.5, 1.2],
                          "t_dx11": [np.nan, np.nan, np.nan, 9.0, 4.0, 3.0, np.nan], "t_dx7": np.nan,
                          "dx11_rule": ["standard", "standard", "renal", "standard", "renal", "standard", "renal"],
                          **base})
    evals.loc[evals["genotype_id"] == "bc", "invalid"] = True
    genotypes = pd.DataFrame({
        "genotype_id": ids, "loci": pd.Series([[], ["a"], ["b"], ["c"], ["a", "b"], ["a", "c"], ["b", "c"]], dtype=object),
        "shared_params": pd.Series([[], [], [], [], [], ["slow.aox"], []], dtype=object)})
    eps = epistasis.epistasis_table(evals, genotypes, phenotypes=("M11", "M7")).set_index(["set_id", "phenotype"])
    ab = eps.loc[("ab", "M11")]
    assert ab["synthetic"] and ab["definition_driven"]        # both singles tolerated, the pair fails; b switches
    assert not eps.loc[("ab", "M7"), "definition_driven"]     # the dx7 definition does not depend on the rule
    assert not eps.loc[("ab", "M7"), "synthetic"]             # no dx7 anywhere
    ac = eps.loc[("ac", "M11")]
    assert not ac["synthetic"] and ac["class"] == "dose_response" and not ac["definition_driven"]
    bc = eps.loc[("bc", "M11")]
    assert bc["class"] == "invalid" and np.isnan(bc["eps_M"])  # an invalid trajectory is never scored


def _ensemble_frames(model, x, n_members=10, jitter=0.02, seed=0):
    gen = np.random.default_rng(seed)
    frames = []
    for member in range(n_members):
        xm = {n: v * (1.0 + jitter * gen.standard_normal()) for n, v in x.items()}
        evals, genotypes = toy_tables(model, all_subsets(xm, 2), member)
        frames.append(evals)
    nominal = toy_tables(model, all_subsets(x, 2))[0]
    return pd.concat([nominal, *frames], ignore_index=True), genotypes


def test_summary_robust_calls_and_candidate_tables():
    model = planted_model(pairs={("slow.aox", "slow.q_mph"): -6.0, ("slow.fold", "slow.chop"): 5.0},
                          linear={n: 1.0 for n in NAMES})
    x = {"slow.aox": -0.4, "slow.q_mph": -0.4, "slow.fold": -0.5, "slow.chop": -0.5, "fast.v_GK": -0.3}
    evals, genotypes = _ensemble_frames(model, x)
    eps = epistasis.epistasis_table(evals, genotypes)
    summary = epistasis.summarize(eps, evals, genotypes)
    assert list(summary.columns) == list(epistasis.SUMMARY_COLUMNS)
    s = summary[summary["phenotype"] == "M11"].set_index("set_id")
    syn, res = s.loc["slow.aox+slow.q_mph"], s.loc["slow.chop+slow.fold"]
    assert syn["basis"] == "ensemble" and syn["n_members"] == 10 and syn["n_censored"] == 0
    assert syn["P_syn"] == 1.0 and syn["P_res"] == 0.0 and syn["class_mode"] == "synergistic" and syn["robust"]
    assert syn["q05"] <= syn["median"] <= syn["q95"] < -0.25
    assert syn["median"] == pytest.approx(-6.0 * 0.16, rel=0.1) and syn["nominal_eps"] == pytest.approx(-0.96)
    assert syn["P_fail"] == 1.0 and syn["P_fail_single"] == 0.0 and syn["P_synthetic"] == 1.0
    assert res["P_res"] == 1.0 and res["robust"] and res["class_mode"] in epistasis.PROTECTIVE_CLASSES
    plain = s.drop(index=["slow.aox+slow.q_mph", "slow.chop+slow.fold"])
    assert not plain["robust"].any() and (plain["class_mode"] == "additive").all()
    tables = epistasis.candidate_tables(summary)
    assert tables["synergy"]["set_id"].tolist() == ["slow.aox+slow.q_mph"]
    assert tables["rescue"]["set_id"].tolist() == ["slow.chop+slow.fold"]
    assert "slow.aox+slow.q_mph" in tables["synthetic"]["set_id"].tolist()
    # without an ensemble nothing is robust; the nominal score beyond the relevance floor still lists the pair
    nominal_only = evals[evals["member_id"] == NOMINAL_MEMBER]
    nom = epistasis.summarize(epistasis.epistasis_table(nominal_only, genotypes), nominal_only, genotypes)
    assert (nom["basis"] == "nominal").all() and not nom["robust"].any()
    assert epistasis.candidate_tables(nom)["synergy"]["set_id"].tolist() == ["slow.aox+slow.q_mph"]


def test_summary_probabilities_use_the_relevance_floor():
    """SPEC 7.7 item 3: ``P_syn = P(eps_M < -0.25)`` and ``P_res = P(eps_M > 0.25)`` - the relevance floor, not
    the sign of ``eps_M``. Ten members with hand-made scores between -0.40 and +0.40."""
    values = np.array([-0.40, -0.30, -0.26, -0.24, -0.10, 0.0, 0.10, 0.24, 0.26, 0.40])
    eps = pd.DataFrame({
        "set_id": "a+b", "order": 2, "phenotype": "M11", "member_id": np.arange(10), "eps_M": values,
        "eps_F": 0.0, "eps_min": values, "eps_scaled": values, "tau": 0.15,
        "class": np.where(values < -0.15, "synergistic", np.where(values > 0.15, "buffering", "additive")),
        "censored": 0, "eps_add": values, "M_set": 2.0 + values, "M_additive": 2.0, "M_worst": 2.0,
        "synthetic": False, "sign_epistasis": False, "definition_driven": False, "complete": True})
    genotypes = pd.DataFrame({"genotype_id": ["WT", "a", "b", "a+b"], "loci": [[], ["a"], ["b"], ["a", "b"]]})
    evals = pd.DataFrame({"genotype_id": np.repeat(["WT", "a", "b", "a+b"], 10), "member_id": np.tile(np.arange(10), 4),
                          "t_dx7": np.nan, "t_dx11": np.nan})
    row = epistasis.summarize(eps, evals, genotypes).iloc[0]
    assert row["P_syn"] == pytest.approx(0.3) and row["P_res"] == pytest.approx(0.2)        # 3 below -0.25, 2 above
    assert row["median"] == pytest.approx(-0.05) and row["n_members"] == 10 and not row["robust"]
    loose = epistasis.summarize(eps, evals, genotypes, relevance=0.05).iloc[0]
    assert loose["P_syn"] == pytest.approx(0.5) and loose["P_res"] == pytest.approx(0.4)


def test_modules_table():
    model = planted_model(pairs={("slow.aox", "slow.q_mph"): -6.0})
    x = {"slow.aox": -0.4, "slow.q_mph": -0.4, "slow.fold": -0.5, "fast.v_GK": -0.3}
    evals, genotypes = toy_tables(model, all_subsets(x, 2))
    eps = epistasis.epistasis_table(evals, genotypes)
    module = {"slow.aox": "redox", "slow.q_mph": "mito", "slow.fold": "er", "fast.v_GK": "controls"}
    table = epistasis.modules_table(eps, genotypes, module).set_index(["module_a", "module_b"])
    assert len(table) == 3 and table["n"].sum() == 3                        # control pairs are left out
    assert table.at[("mito", "redox"), "mean_eps_M"] == pytest.approx(-0.96)
    assert table.at[("mito", "redox"), "frac_negative"] == 1.0 and table.at[("er", "redox"), "frac_negative"] == 0.0


# =====================================================================================================================
# controls: mapping permutation, over-coupling
# =====================================================================================================================
def _pair_frame(loci, hits):
    rows = [(a, b, frozenset((a, b)) in hits) for a, b in itertools.combinations(loci, 2)]
    return pd.DataFrame(rows, columns=["locus_a", "locus_b", "hit"])


def test_mapping_permutation_baseline_is_deterministic_and_within_module():
    module = {**{f"e{i}": "er" for i in range(6)}, **{f"r{i}": "redox" for i in range(6)}, "x0": "single"}
    hits = {frozenset(("e0", "r0")), frozenset(("e1", "r1"))}
    pairs = _pair_frame(sorted(module), hits)
    perm = controls.mapping_permutation(pairs, module, n_permutations=400, seed=7)
    assert list(perm.columns) == ["perm", "n_targets", "n_hits", "rate", "n_missing"]
    assert (perm["n_targets"] == 2).all() and (perm["n_missing"] == 0).all()
    pd.testing.assert_frame_equal(perm, controls.mapping_permutation(pairs, module, n_permutations=400, seed=7))
    assert not perm.equals(controls.mapping_permutation(pairs, module, n_permutations=400, seed=8))
    # an (er, redox) label pair lands on one of the 2 hits among the 36 er x redox pairs with probability 1/18
    assert perm["rate"].mean() == pytest.approx(1.0 / 18.0, abs=0.02)
    # a pair across other modules can never become a hit: labels move within module only
    other = controls.mapping_permutation(pairs, module, n_permutations=50, seed=7, targets=[frozenset(("e0", "x0"))])
    assert (other["n_hits"] == 0).all()
    # if every er x redox pair is a hit, the mapping does not matter: baseline rate 1
    every = {frozenset((f"e{i}", f"r{j}")) for i in range(6) for j in range(6)}
    full = controls.mapping_permutation(_pair_frame(sorted(module), every), module, n_permutations=20, seed=1)
    assert (full["rate"] == 1.0).all()
    rows = controls.permutation_baseline(perm, n_pairs=len(pairs), n_observed=2)
    assert list(rows.columns) == list(controls.CONTROL_COLUMNS) and rows["passed"].all()
    assert rows.set_index("check").at["baseline_rate_mean", "value"] == pytest.approx(perm["rate"].mean())


def test_overcoupling_guard():
    genotypes = pd.DataFrame({"genotype_id": ["p1", "p2", "p3"],
                              "loci": pd.Series([["a", "b"], ["a", "c"], ["b", "d"]], dtype=object)})
    summary = pd.DataFrame({"set_id": ["p1", "p2", "p3"], "phenotype": "M11", "order": 2,
                            "robust": [True, False, True], "basis": "ensemble", "class_mode": "synergistic"})
    klass = {"a": "risk_common", "b": "risk_common", "c": "risk_common", "d": "LoF"}
    row = controls.overcoupling(summary, genotypes, klass, max_frac=0.05).iloc[0]
    assert (row["n"], row["n_violations"], row["value"]) == (2, 1, 0.5) and not row["passed"]
    assert controls.overcoupling(summary, genotypes, klass, max_frac=0.5).iloc[0]["passed"]
    assert controls.overcoupling(summary, genotypes, {}, max_frac=0.05).iloc[0]["n"] == 0


def test_control_loci_of_spec_6_7(reg_human):
    loci = controls.control_loci(reg_human)
    assert [l.kind for l in loci] == ["sham"] * 5 + ["decoy"] * 5 and len({l.gene for l in loci}) == 10
    assert all(e.value == 1.0 for l in loci[:5] for e in (*l.effects, *l.alt_effects))
    assert [l.params for l in loci[5:]] == [(f"num.decoy_{i}",) for i in range(1, 6)]
    assert all(reg_human[l.params[0]].is_gene_handle and not l.params[0].startswith("num.") for l in loci[:5])


# =====================================================================================================================
# runner on the toy kernel
# =====================================================================================================================
def twenty_genotype_backend(reg, evaluator=None, **kwargs) -> EffectBackend:
    """6 loci in 4 genes: wild type + 6 singles + 13 pairs = 20 genotypes."""
    loci = [locus("A", "slow.aox", 0.7, allele="A_mild", gsd=1.3), locus("A", "slow.aox", 0.5, allele="A_severe", gsd=1.3),
            locus("B", "slow.q_mph", 0.7, allele="B_mild", gsd=1.3), locus("B", "slow.q_mph", 0.5, allele="B_severe", gsd=1.3),
            locus("C", "slow.f_mis", 1.5, gsd=1.3), locus("D", "slow.fold", 0.7, gsd=1.3)]
    model = planted_model(pairs={("slow.aox", "slow.q_mph"): -6.0, ("slow.f_mis", "slow.fold"): 2.5})
    evaluator = evaluator or ToyEvaluator(model=model)
    return EffectBackend(loci, evaluator, base=reg.defaults(), controls=False, **kwargs)


class FlakyEvaluator:
    """Toy evaluator that crashes on rows carrying a ``slow.fold`` lesion while the flag file exists."""

    fingerprint = "flaky-toy-v1"
    is_toy = True               # a wrapper of the toy kernel: the acceptance gate does not apply

    def __init__(self, flag: str) -> None:
        self.flag = flag
        self.inner = ToyEvaluator(model=planted_model(pairs={("slow.aox", "slow.q_mph"): -6.0,
                                                             ("slow.f_mis", "slow.fold"): 2.5}))

    def __call__(self, p, *, immune=False):
        if os.path.exists(self.flag) and (p["slow.fold"][:, 0] != 1.0).any():
            raise RuntimeError("simulated crash")
        return self.inner(p, immune=immune)


class CountingEvaluator:
    """Toy evaluator that records how many rows it was asked to simulate (single-process runs only)."""

    fingerprint = "counting-toy-v1"
    is_toy = True               # a wrapper of the toy kernel: the acceptance gate does not apply

    def __init__(self) -> None:
        self.inner = ToyEvaluator(model=planted_model())
        self.rows = 0

    def __call__(self, p, *, immune=False):
        self.rows += p.n
        return self.inner(p, immune=immune)


@pytest.fixture(scope="module")
def n08_reference(tmp_path_factory, reg_human):
    """The 20-genotype screen (stages N and E, 3 members) run once with one worker."""
    out = tmp_path_factory.mktemp("n08_ref")
    cfg = make_cfg(out, stages=["N", "E"], chunk_rows=5)
    root = run_screen(cfg, workers=1, backend=twenty_genotype_backend(reg_human))
    return cfg, root


def test_n08_the_screen_has_twenty_genotypes_and_a_complete_run_directory(n08_reference):
    cfg, root = n08_reference
    st = RunStore(root)
    assert root == run_dir(cfg) and root.name == f"{config_hash(cfg)[:12]}-t"
    genotypes, evals = st.read("genotypes"), st.read("evals")
    assert len(genotypes) == 20 and sorted(genotypes["order"].value_counts().to_dict().items()) == [(0, 1), (1, 6), (2, 13)]
    nominal = evals[evals["stage"] == "N"]
    assert len(nominal) == 20 and (nominal["member_id"] == NOMINAL_MEMBER).all() and (nominal["K"] == 1).all()
    ens = evals[evals["stage"] == "E"]
    assert set(ens["member_id"]) == {0, 1, 2} and (ens["K"] == 3).all() and (evals["dt"] == 5.0).all()
    assert ens.groupby("member_id").size().nunique() == 1
    for column in ("genotype_id", "member_id", "stage", "profile", "K", "dt", "M7", "c7", "M11", "c11", "M_imm",
                   "c_imm", "t_dx7", "t_dx11", "lnF", "F_end", "L_death_30", "L_dediff_45", "L_func_60", "D_cum", "G_fast_1y",
                   "G_fast_end", "I_fast_1y", "A1c_end", "hypo", "class", "clipped", "extrapolated", "nonmonotone",
                   "n_fallback", "invalid", "wall_ms"):
        assert column in evals.columns, column
    for name in store.TABLES:
        assert st.has(name), name
    assert list(st.read("epistasis").columns) == list(epistasis.EPISTASIS_COLUMNS)
    assert list(st.read("members").columns) == ["member_id", "accepted", "M7_wt", "M11_wt"]
    assert (st.read("members")["M11_wt"] == TOY_M0).all()
    manifest = st.read_manifest()
    assert manifest["status"] == "complete" and manifest["result_hash"] == frame_hash(evals, exclude=("wall_ms",))
    assert [s["stage"] for s in manifest["stages"]] == ["N", "E", "C"]            # C: confirmation of the hits
    assert manifest["timings"]["evaluations"] == len(evals)
    assert all(s["chunks"] > 1 and s["chunks_run"] == s["chunks"] for s in manifest["stages"])
    status = screen_status(cfg)
    assert status["planned"].all() and (status["chunks"] == status["chunks_done"]).all()


def test_n08_identical_result_hashes_twice_and_with_four_workers(n08_reference, tmp_path, reg_human):
    cfg, root = n08_reference
    reference = result_hash(root)
    again = run_screen(make_cfg(tmp_path / "again", stages=["N", "E"], chunk_rows=5), workers=1,
                       backend=twenty_genotype_backend(reg_human))
    assert result_hash(again) == reference
    four = run_screen(make_cfg(tmp_path / "four", stages=["N", "E"], chunk_rows=5), workers=4,
                      backend=twenty_genotype_backend(reg_human))
    assert result_hash(four) == reference
    for name in ("evals", "epistasis", "summary", "genotypes", "controls", "draws"):
        exclude = ("wall_ms",) if name == "evals" else ()
        assert frame_hash(RunStore(four).read(name), exclude=exclude) == frame_hash(RunStore(root).read(name),
                                                                                    exclude=exclude), name


def test_n08_results_do_not_depend_on_chunk_size_or_storage_format(n08_reference, tmp_path, reg_human, monkeypatch):
    cfg, root = n08_reference
    reference = frame_hash(RunStore(root).read("evals"), exclude=("wall_ms", "param_key"))
    big = run_screen(make_cfg(tmp_path / "big", stages=["N", "E"], chunk_rows=1000), workers=1,
                     backend=twenty_genotype_backend(reg_human))
    assert frame_hash(RunStore(big).read("evals"), exclude=("wall_ms", "param_key")) == reference
    monkeypatch.setattr(store, "default_format", lambda: "csv")                 # the gzip-CSV fallback of SPEC 7.5
    csv = run_screen(make_cfg(tmp_path / "csv", stages=["N", "E"], chunk_rows=5), workers=1,
                     backend=twenty_genotype_backend(reg_human))
    assert (csv / "evals.csv.gz").is_file() and not list(csv.rglob("*.parquet"))
    assert result_hash(csv) == result_hash(root)
    assert frame_hash(RunStore(csv).read("epistasis")) == frame_hash(RunStore(root).read("epistasis"))


def test_n08_interrupted_run_resumes_to_the_same_hash(n08_reference, tmp_path, reg_human):
    cfg, root = n08_reference
    flag = tmp_path / "crash.flag"
    flag.write_text("x")
    backend = twenty_genotype_backend(reg_human, evaluator=FlakyEvaluator(str(flag)))
    crash_cfg = make_cfg(tmp_path / "crash", stages=["N", "E"], chunk_rows=5)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_screen(crash_cfg, workers=2, backend=backend)
    st = RunStore(run_dir(crash_cfg))
    done = screen_status(crash_cfg).set_index("stage")
    assert 0 < done.at["N", "chunks_done"] < done.at["N", "chunks"] and not done.at["E", "planned"]
    assert st.read_manifest()["status"] == "running" and not st.has("evals")
    survivors = {p: p.stat().st_mtime_ns for p in (st.root / "parts").rglob("*.parquet")}
    leftover = st.part_stem("N", 0).with_name("part-00099.parquet.1.tmp")       # a write cut off by the crash
    leftover.write_bytes(b"\x00partial")
    flag.unlink()
    resumed = run_screen(crash_cfg, workers=2, backend=backend)
    assert result_hash(resumed) == result_hash(root)
    assert not leftover.exists() and not list(resumed.rglob("*.tmp"))
    assert all(p.stat().st_mtime_ns == t for p, t in survivors.items())        # finished chunks were not redone
    stages = {s["stage"]: s for s in RunStore(resumed).read_manifest()["stages"]}
    assert stages["N"]["chunks_run"] == stages["N"]["chunks"] - len(survivors)


def test_resume_skips_finished_work_and_restores_a_lost_part(n08_reference, tmp_path, reg_human):
    backend = twenty_genotype_backend(reg_human)
    cfg = make_cfg(tmp_path, stages=["N", "E"], chunk_rows=5)
    root = run_screen(cfg, workers=1, backend=backend)
    first = result_hash(root)
    assert first == result_hash(n08_reference[1])
    run_screen(cfg, workers=1, backend=backend)
    assert [s["chunks_run"] for s in RunStore(root).read_manifest()["stages"]] == [0, 0, 0]     # N, E, confirmation
    RunStore(root).part_stem("E", 1).with_suffix(".parquet").unlink()
    (root / "evals.parquet").unlink()
    run_screen(cfg, workers=1, backend=backend)
    manifest = RunStore(root).read_manifest()
    assert [s["chunks_run"] for s in manifest["stages"]] == [0, 1, 0] and manifest["result_hash"] == first
    fresh = run_screen(cfg, workers=1, backend=backend, resume=False)
    manifest = RunStore(fresh).read_manifest()
    assert all(s["chunks_run"] == s["chunks"] for s in manifest["stages"]) and manifest["result_hash"] == first


def test_run_chunk_is_a_pure_function_of_config_stage_and_index(n08_reference, tmp_path, reg_human):
    backend = twenty_genotype_backend(reg_human)
    cfg = make_cfg(tmp_path, stages=["N", "E"], chunk_rows=5)
    with pytest.raises(ScreenError, match="has not been planned"):
        run_chunk(cfg, "E", 0, backend=backend)                    # stage E is planned from the results of N
    with pytest.raises(ScreenError, match="not one of"):
        run_chunk(cfg, "T", 0, backend=backend)
    first = run_chunk(cfg, "N", 2, backend=backend)
    assert first.name == "part-00002.parquet"
    content = read_table(first.with_suffix(""))
    n_chunks = int(RunStore(run_dir(cfg)).read_plan("N")["chunk"].max()) + 1
    for index in reversed(range(n_chunks)):                        # any order, any number of times
        run_chunk(cfg, "N", index, backend=backend)
    again = read_table(first.with_suffix(""))
    assert frame_hash(again, exclude=("wall_ms",)) == frame_hash(content, exclude=("wall_ms",))
    with pytest.raises(ScreenError, match="no chunk"):
        run_chunk(cfg, "N", n_chunks, backend=backend)
    root = run_screen(cfg, workers=1, backend=backend)
    stages = RunStore(root).read_manifest()["stages"]
    assert stages[0]["chunks_run"] == 0 and result_hash(root) == result_hash(n08_reference[1])


def test_resume_refuses_another_backend_or_model(tmp_path, reg_human):
    cfg = make_cfg(tmp_path)
    run_screen(cfg, workers=1, backend=twenty_genotype_backend(reg_human))
    other = EffectBackend([locus("A", "slow.aox", 0.6)], ToyEvaluator(model=planted_model()),
                          base=reg_human.defaults(), controls=False)
    with pytest.raises(ScreenError, match="backend differs"):
        run_screen(cfg, workers=1, backend=other)
    root = run_screen(cfg, workers=1, backend=other, resume=False)
    assert len(RunStore(root).read("genotypes")) == 2
    with pytest.raises(ScreenError, match="workers"):
        run_screen(cfg, workers=0, backend=other)


def test_identical_parameter_rows_are_simulated_once(tmp_path, reg_human):
    # two subunits of one channel: both alleles halve the same handle and compose to the same vector (SPEC 7.5)
    loci = [locus("KCNJ11", "fast.gbar_KATP", 0.5), locus("ABCC8", "fast.gbar_KATP", 0.5),
            locus("GCK", "fast.v_GK", 0.7)]
    evaluator = CountingEvaluator()
    backend = EffectBackend(loci, evaluator, base=reg_human.defaults(), controls=False)
    cfg = make_cfg(tmp_path, chunk_rows=100, dose_response_points=3)
    root = run_screen(cfg, workers=1, backend=backend)
    st = RunStore(root)
    plan = st.read_plan("N").set_index("genotype_id")
    key = lambda *l: plan.at[space.genotype_id(l), "param_key"]
    assert key(loci[0]) == key(loci[1]) and key(loci[0], loci[2]) == key(loci[1], loci[2])
    assert key(loci[0], loci[1]) != key(loci[0])                   # 0.25, not 0.5: no complex rule in this backend
    record = st.read_manifest()["stages"][0]
    # 10 rows, 5 distinct: WT, x0.5 (two singles), GCK, x0.25 (the pair), x0.5 with GCK (two pairs); the three
    # points of the dose-response curve (x0.25, x0.5, x1) coincide with the pair, the singles and the wild type
    assert record["rows"] == 10 and record["distinct_rows"] == evaluator.rows == 5
    evals = st.read("evals").set_index("genotype_id")
    a, b = space.genotype_id((loci[0],)), space.genotype_id((loci[1],))
    assert evals.at[a, "M11"] == evals.at[b, "M11"] and evals.at[a, "wall_ms"] == evals.at[b, "wall_ms"]
    # same-parameter pair: labelled dose_response, on the parameter's own curve (SPEC 6.4, 7.6)
    genotypes = st.read("genotypes").set_index("genotype_id")
    pair = space.genotype_id((loci[0], loci[1]))
    assert genotypes.at[pair, "shared_params"] == ["fast.gbar_KATP"] and "dose_response" in genotypes.at[pair, "flags"]
    eps = st.read("epistasis")
    assert (eps.loc[eps["set_id"] == pair, "class"] == "dose_response").all()
    check = st.read("controls").set_index("check").loc["pair_on_parameter_curve"]
    assert check["n"] == 1 and check["passed"] and check["value"] < 1e-9
    assert (st.read("evals")["tag"] == "dose").sum() == 3


def test_run_level_overrides_and_dx11_rule_flag(tmp_path, reg_human):
    loci = [locus("REN", "org.G_ren", 0.7), locus("MILD", "org.G_ren", 0.97), locus("C", "slow.aox", 0.7)]
    backend = EffectBackend(loci, ToyEvaluator(model=planted_model()), base=reg_human.defaults(), controls=False)
    cfg = config_from_mapping({
        "run": {"name": "o", "out_dir": str(tmp_path), "calibrated": False, "K": 7, "dt": 2.5,
                "params": {"slow.K_P": 4.2}},
        "screen": {"kernel": "toy", "panel": "toy", "chunk_rows": 50, "loci": ["REN", "C_lof", "MILD_lof@het"]}})
    root = run_screen(cfg, workers=1, backend=backend)
    evals = RunStore(root).read("evals")
    assert (evals["K"] == 7).all() and (evals["dt"] == 2.5).all()
    rule = evals.set_index("genotype_id")["dx11_rule"]
    ren, mild, c = (space.genotype_id((l,)) for l in loci)
    assert rule[ren] == "renal" and rule[mild] == "standard" and rule[c] == "standard" and rule["WT"] == "standard"
    eps = RunStore(root).read("epistasis").set_index(["set_id", "phenotype"])
    pair = space.genotype_id((loci[0], loci[2]))
    assert eps.at[(pair, "M11"), "definition_driven"] and not eps.at[(pair, "M7"), "definition_driven"]
    assert "dx11_rule=renal" in RunStore(root).read("genotypes").set_index("genotype_id").at[pair, "flags"]
    with pytest.raises(ScreenError, match="not in the panel"):
        backend.loci(config_from_mapping({"screen": {"kernel": "toy", "loci": ["NOPE"]}}))


def test_immune_ladder_runs_for_singles_and_immune_or_apoptosis_loci(tmp_path, reg_human):
    loci = [locus("BIM", "slow.bim", 0.5, module="apoptosis"), locus("A", "slow.aox", 0.7, module="redox"),
            locus("F", "slow.fold", 0.7, module="er_upr")]
    make = lambda name, mode: run_screen(
        make_cfg(tmp_path, name, immune=mode, chunk_rows=50), workers=1,
        backend=EffectBackend(loci, ToyEvaluator(model=planted_model()), base=reg_human.defaults(), controls=False))
    auto = RunStore(make("auto", "auto")).read("evals").set_index("genotype_id")
    has = ~auto["M_imm"].isna()
    assert has[auto["order"] <= 1].all()                                        # wild type and singles
    assert has[space.genotype_id((loci[0], loci[1]))] and has[space.genotype_id((loci[0], loci[2]))]
    assert not has[space.genotype_id((loci[1], loci[2]))]
    assert not RunStore(make("none", "none")).read("evals")["M_imm"].notna().any()
    assert RunStore(make("all", "all")).read("evals")["M_imm"].notna().all()
    eps = RunStore(make("auto2", "auto")).read("epistasis")
    assert set(eps.loc[eps["phenotype"] == "M_imm", "set_id"]) == {space.genotype_id((loci[0], l)) for l in loci[1:]}


@pytest.fixture(scope="module")
def planted_run(tmp_path_factory, reg_human):
    """Toy panel on 8 handles with sham and decoy controls, planted synergy / rescue / triple; stages N, E, T, B."""
    out = tmp_path_factory.mktemp("planted")
    model = planted_model(
        pairs={("slow.aox", "slow.q_mph"): -6.0, ("slow.f_mis", "slow.fold"): 5.0, ("fast.serca", "slow.chop"): -2.0},
        triples={("fast.serca", "fast.v_GK", "slow.bim"): 60.0},
        linear={n: 0.5 for n in NAMES})
    loci = [locus(n, n, 0.7, allele=f"{n}_lo", module=n.split(".")[0] + str(i % 3), gsd=1.1)
            for i, n in enumerate(NAMES)]
    backend = ToyBackend(loci, base=reg_human.defaults(), model=model,
                         known=[("fast.v_GK_lo@het", "slow.bim_lo@het")])
    cfg = make_cfg(out, "planted", stages=["N", "E", "T", "B"], chunk_rows=64, beam_max_order=4, beam_width=6,
                   stage_e_random_frac=0.1, triple_random_frac=0.05, n_permutations=50,
                   ensemble={"n_members": 6})
    root = run_screen(cfg, workers=1, backend=backend)
    return cfg, RunStore(root), model, loci


def _gid(*handles: str) -> str:
    return space.genotype_id([locus(n, n, allele=f"{n}_lo") for n in handles])


def test_planted_epistasis_is_recovered_by_the_screen(planted_run):
    cfg, st, model, loci = planted_run
    assert runner.stage_ids(cfg) == ["N", "E", "T", "TE", "B4"]
    eps = st.read("epistasis")
    nominal = eps[(eps["member_id"] == NOMINAL_MEMBER) & (eps["phenotype"] == "M11") & (eps["order"] == 2)]
    nominal = nominal.set_index("set_id")
    real = [l for l in loci]
    for a, b in itertools.combinations(real, 2):
        truth = model.beta(a.gene, b.gene) * LN07 * LN07
        assert nominal.at[space.genotype_id((a, b)), "eps_M"] == pytest.approx(truth, abs=1e-12)
    summary = st.read("summary")
    s = summary[summary["phenotype"] == "M11"].set_index("set_id")
    syn = s.loc[_gid("slow.aox", "slow.q_mph")]
    assert syn["basis"] == "ensemble" and syn["robust"] and syn["class_mode"] == "synergistic" and syn["P_syn"] == 1.0
    assert syn["median"] == pytest.approx(-6.0 * LN07 ** 2, rel=0.15)
    res = s.loc[_gid("slow.f_mis", "slow.fold")]
    assert res["robust"] and res["P_res"] == 1.0 and res["class_mode"] in epistasis.PROTECTIVE_CLASSES
    tables = epistasis.candidate_tables(summary)
    assert tables["synergy"]["set_id"].tolist()[0] == _gid("slow.aox", "slow.q_mph")
    assert _gid("slow.f_mis", "slow.fold") in tables["rescue"]["set_id"].tolist()
    modules = st.read("modules")
    assert list(modules.columns) == ["module_a", "module_b", "mean_eps_M", "frac_negative", "n"]
    assert modules["n"].sum() == math.comb(8, 2) and "controls" not in set(modules["module_a"]) | set(modules["module_b"])


def test_stage_e_selection_follows_spec_7_3(planted_run):
    cfg, st, model, loci = planted_run
    plan = st.read_plan("E")
    assert set(plan["member_id"]) == set(range(6)) and (plan["K"] == 3).all()
    one = plan[plan["member_id"] == 0]
    assert (one["order"] == 0).sum() == 1 and (one["order"] == 1).sum() == 18            # 8 loci + 10 controls
    reasons = one[one["order"] == 2].set_index("genotype_id")["tag"]
    assert reasons[_gid("slow.aox", "slow.q_mph")] in ("eps", "synthetic")
    assert reasons[_gid("slow.f_mis", "slow.fold")] == "eps" and reasons[_gid("fast.serca", "slow.chop")] == "eps"
    assert reasons[_gid("fast.v_GK", "slow.bim")] == "listed"                             # known interaction
    n_pairs = int((st.read_plan("N")["order"] == 2).sum())
    n_flagged = int((reasons != "random").sum())
    assert (reasons == "random").sum() == math.ceil(0.1 * (n_pairs - n_flagged))          # false-negative control
    assert n_pairs == math.comb(18, 2)
    for member in range(1, 6):                                                           # paired design
        assert plan.loc[plan["member_id"] == member, "genotype_id"].tolist() == one["genotype_id"].tolist()


def test_triples_trigenic_term_and_ensemble_follow_up(planted_run):
    cfg, st, model, loci = planted_run
    plan = st.read_plan("T")
    reasons = plan.set_index("genotype_id")["tag"]
    hit = {"slow.aox_lo@het", "slow.q_mph_lo@het"}
    with_hit = [g for g, l in zip(plan["genotype_id"], plan["loci"]) if hit <= set(l)]
    assert len(with_hit) == 16 and (reasons[with_hit] == "pair").all()                    # 6 loci + 10 controls
    assert (reasons == "random").sum() >= 1 and set(reasons) <= {"pair", "modules", "random"}
    eps = st.read("epistasis")
    tri = eps[(eps["order"] == 3) & (eps["phenotype"] == "M11") & (eps["member_id"] == NOMINAL_MEMBER)]
    tri = tri.set_index("set_id")
    assert len(tri) == len(plan) and tri["complete"].all()
    for set_id, value in tri["eps_M"].items():
        handles = [part.split(":")[0] for part in set_id.split(" | ")]
        truth = model.tau(*handles) * LN07 ** 3 if all(h in NAMES for h in handles) else 0.0
        assert value == pytest.approx(truth, abs=1e-12)
    planted = _gid("fast.serca", "fast.v_GK", "slow.bim")
    follow = st.read_plan("TE")
    if planted in tri.index:                                                              # sampled at random
        assert planted in set(follow["genotype_id"])
    flagged = set(follow.loc[follow["tag"] == "triple", "genotype_id"])
    assert flagged and set(follow["member_id"]) == set(range(6))
    ens = eps[(eps["order"] == 3) & (eps["member_id"] >= 0) & (eps["phenotype"] == "M11")]
    assert set(ens["set_id"]) == flagged and ens["complete"].all()                        # pairs were added


def test_beam_expansion_reports_minimal_failing_sets(planted_run):
    cfg, st, model, loci = planted_run
    beam = st.read_plan("B4")
    assert (beam["order"] == 4).all() and (beam["tag"] == "beam").all() and len(beam) > 0
    control = {"controls"}
    assert not any(control & set(m) for m in beam["modules"])                             # controls are not searched
    evals = st.read("evals")
    nominal = evals[(evals["member_id"] == NOMINAL_MEMBER) & (evals["tag"] != "dose")]
    triples = nominal[(nominal["order"] == 3)]
    ok = triples[triples["t_dx11"].isna() & ~triples["genotype_id"].str.contains("SHAM|DECOY")]
    parents = set(ok.sort_values(["M11", "genotype_id"])["genotype_id"].head(6))
    parent_loci = st.read("genotypes").set_index("genotype_id")["loci"]
    assert all(any(set(parent_loci[p]) <= set(child) for p in parents) for child in beam["loci"])
    failing = st.read("failing_sets")
    assert list(failing.columns) == ["set_id", "order", "loci", "M11", "t_dx11", "n_subsets", "n_evaluated", "complete",
                                     "labels"]
    fails = {frozenset(l): not math.isnan(t) for l, t in zip(parent_loci.reindex(nominal["genotype_id"]),
                                                             nominal["t_dx11"])}
    assert len(failing) > 0
    for members in failing["loci"]:
        assert fails[frozenset(members)]
        for k in range(len(members)):
            for subset in itertools.combinations(members, k):
                assert not fails.get(frozenset(subset), False)                            # no failing proper subset
    # the planted synergy leaves the pair just above STD (M11 1.11); with any third lesion it fails
    assert _gid("slow.aox", "slow.q_mph") not in set(failing["set_id"])
    assert {_gid("slow.aox", "slow.q_mph", third) for third in ("fast.serca", "slow.fold", "slow.chop")} \
        <= set(failing["set_id"])
    assert failing.loc[failing["order"] == 3, "complete"].all()
    assert not failing["set_id"].str.contains("SHAM|DECOY").any()


def test_c01_sham_alleles_give_eps_exactly_zero(planted_run):
    cfg, st, model, loci = planted_run
    genotypes = st.read("genotypes")
    sham_sets = set(genotypes.loc[genotypes["kinds"].str.contains("sham") & (genotypes["order"] >= 2), "genotype_id"])
    eps = st.read("epistasis")
    sham = eps[eps["set_id"].isin(sham_sets) & eps["complete"]]
    assert len(sham) > 200 and set(sham["order"]) == {2, 3} and (sham["member_id"] >= 0).any()
    assert (sham["eps_M"].to_numpy() == 0.0).all()                       # exactly, pairs and triples, all members
    assert (sham["eps_F"].to_numpy() == 0.0).all()
    assert set(sham["class"]) == {"additive"}            # a sham multiplier of 1 shares no parameter with anything
    assert not genotypes.loc[genotypes["genotype_id"].isin(sham_sets), "shared_params"].map(len).any()
    evals = st.read("evals")
    wt = evals[evals["order"] == 0].drop_duplicates("member_id").set_index("member_id")
    single = evals[evals["genotype_id"].str.startswith("SHAM") & (evals["order"] == 1)]
    assert len(single) == 5 * 7
    for column in ("M7", "M11", "M_imm", "lnF", "F_end", "G_fast_end"):
        assert (single[column].to_numpy() == wt[column].reindex(single["member_id"]).to_numpy()).all()
    checks = st.read("controls").set_index(["control", "check"])
    assert checks.at[("sham", "eps_zero"), "passed"] and checks.at[("sham", "eps_zero"), "value"] == 0.0
    assert checks.at[("sham", "single_equals_wt"), "passed"] and checks.at[("sham", "single_equals_wt"), "n"] == 35
    # the sham row IS the wild-type row (multiplier exactly 1): it is deduplicated, not simulated again
    plan = st.read_plan("N").set_index("genotype_id")
    assert plan.at["SHAM1:SHAM1_null/+", "param_key"] == plan.at["WT", "param_key"]


def test_c02_decoy_loci_never_appear_in_a_ranked_table(planted_run):
    cfg, st, model, loci = planted_run
    genotypes = st.read("genotypes")
    decoy_sets = set(genotypes.loc[genotypes["kinds"].str.contains("decoy"), "genotype_id"])
    assert len(decoy_sets) > 100
    summary = st.read("summary")
    tables = epistasis.candidate_tables(summary, relevance=cfg.relevance, p_robust=cfg.p_robust,
                                        p_fail_single_max=cfg.p_fail_single_max, p_fail_set_min=cfg.p_fail_set_min)
    assert sum(len(t) for t in tables.values()) >= 3                     # the tables are not empty ...
    for name, table in tables.items():
        assert not set(table["set_id"]) & decoy_sets, name               # ... and hold no decoy
        assert not table["kinds"].str.contains("decoy|sham").any(), name
    decoy = summary[summary["set_id"].isin(decoy_sets)]
    assert not decoy["robust"].any() and (decoy["class_mode"] == "additive").all()
    assert (decoy["P_syn"] == 0.0).all() and (decoy["P_res"] == 0.0).all() and (decoy["P_synthetic"] == 0.0).all()
    eps = st.read("epistasis")
    values = eps.loc[eps["set_id"].isin(decoy_sets) & eps["complete"], "eps_M"].to_numpy()
    assert values.size > 200 and (values == 0.0).all()
    # a decoy is a REAL change of a registered parameter: its row is simulated, its result is the wild type's
    plan = st.read_plan("N").set_index("genotype_id")
    assert plan.at["DECOY1:DECOY1_var/+", "param_key"] != plan.at["WT", "param_key"]
    assert plan.at["DECOY1:DECOY1_var/+", "rep"]
    checks = st.read("controls").set_index(["control", "check"])
    for kind in ("sham", "decoy"):
        assert checks.at[(kind, "absent_from_tables"), "passed"] and checks.at[(kind, "absent_from_tables"), "n"] > 0
    assert checks.at[("decoy", "eps_zero"), "passed"] and checks.at[("decoy", "single_equals_wt"), "passed"]
    # C03: the mapping-permutation baseline is computed for table 2
    assert checks.at[("permutation", "baseline_rate_mean"), "n"] == 50
    assert 0.0 <= checks.at[("permutation", "baseline_rate_mean"), "value"] <= 1.0
    assert checks.at[("permutation", "observed_rate"), "value"] > 0.0
    assert checks.at[("overcoupling", "common_variant_pairs"), "passed"]


def test_check_controls_detects_a_leaking_control(planted_run):
    cfg, st, model, loci = planted_run
    evals, eps, genotypes = st.read("evals"), st.read("epistasis"), st.read("genotypes")
    kinds = {l: k for loci_, ks in zip(genotypes["loci"], genotypes["kinds"]) for l in loci_ if len(loci_) == 1
             for k in [ks]}
    clean = controls.check_controls(evals, eps, genotypes, kinds, {})
    assert clean["passed"].all()
    broken_evals = evals.copy()
    hit = (broken_evals["genotype_id"] == "DECOY2:DECOY2_var/+") & (broken_evals["member_id"] == 1)
    broken_evals.loc[hit, "M11"] += 1e-9
    broken_eps = eps.copy()
    row = broken_eps.index[broken_eps["set_id"].str.contains("SHAM3") & broken_eps["complete"]][0]
    broken_eps.loc[row, "eps_M"] = 1e-15
    leak = pd.DataFrame({"set_id": ["DECOY1:DECOY1_var/+ | slow.aox:slow.aox_lo/+"]})
    bad = controls.check_controls(broken_evals, broken_eps, genotypes, kinds, {"synergy": leak})
    bad = bad.set_index(["control", "check"])
    assert not bad.at[("decoy", "single_equals_wt"), "passed"] and bad.at[("decoy", "single_equals_wt"), "n_violations"] == 1
    assert not bad.at[("sham", "eps_zero"), "passed"] and bad.at[("sham", "eps_zero"), "value"] == 1e-15
    assert not bad.at[("decoy", "absent_from_tables"), "passed"] and bad.at[("sham", "absent_from_tables"), "passed"]


def test_compute_epistasis_rescores_a_run_directory(planted_run, tmp_path):
    cfg, st, model, loci = planted_run
    import shutil

    copy = tmp_path / "copy"
    shutil.copytree(st.root, copy)
    for name in ("epistasis", "summary", "modules"):
        (copy / f"{name}.parquet").unlink()
    eps = epistasis.compute_epistasis(copy)
    again = RunStore(copy)
    assert frame_hash(eps) == frame_hash(st.read("epistasis")) == frame_hash(again.read("epistasis"))
    assert frame_hash(again.read("summary")) == frame_hash(st.read("summary"))
    assert frame_hash(again.read("modules")) == frame_hash(st.read("modules"))
    with pytest.raises(FileNotFoundError, match="manifest"):
        epistasis.compute_epistasis(tmp_path / "nowhere")


def test_stage_layouts_beam_from_pairs_empty_plans_and_gxe(tmp_path, reg_human):
    model = planted_model(pairs={("slow.aox", "slow.q_mph"): -6.0}, linear={n: 0.5 for n in NAMES})
    loci = [locus(n, n, 0.7, allele=f"{n}_lo") for n in NAMES[:5]]
    demand = ScreenLocus("env.S_mult", "S_x2", effects=(ParamEffect("env.S_mult", "scale", 2.0),),
                         module="environment", kind="environment")
    backend = lambda: ToyBackend(loci + [demand], base=reg_human.defaults(), model=model, controls=False)
    # no triples stage: the beam starts from the pairs
    cfg = make_cfg(tmp_path, "beam2", stages=["N", "B"], beam_max_order=4, beam_width=3, chunk_rows=100)
    assert runner.stage_ids(cfg) == ["N", "B3", "B4"]
    st = RunStore(run_screen(cfg, workers=1, backend=backend()))
    b3 = st.read_plan("B3")
    pairs = st.read("evals")
    pairs = pairs[(pairs["order"] == 2) & pairs["t_dx11"].isna()].sort_values(["M11", "genotype_id"]).head(3)
    assert len(b3) > 0 and (b3["order"] == 3).all()
    assert all(any(set(p) <= set(c) for p in st.read("genotypes").set_index("genotype_id")["loci"][pairs["genotype_id"]])
               for c in b3["loci"])
    # the environment is a pseudo-locus scored with the same formula (G x E, SPEC 7.6); the toy kernel has no
    # term for env.S_mult in this model, so every G x E score is 0
    eps = st.read("epistasis")
    gxe = eps[eps["set_id"].str.contains("env.S_mult:S_x2", regex=False) & (eps["order"] == 2)]
    assert len(gxe) == 5 * 2 and (gxe["eps_M"].abs() < 1e-12).all()
    assert st.read("genotypes").set_index("genotype_id").at["env.S_mult:S_x2", "kinds"] == "environment"
    # exhaustive triples in stage N leave nothing for stage T; an empty plan is a finished stage
    cfg3 = make_cfg(tmp_path, "full3", stages=["N", "T"], max_order=3, beam_max_order=6, chunk_rows=100)
    st3 = RunStore(run_screen(cfg3, workers=1, backend=backend()))
    assert len(st3.read_plan("T")) == 0 and screen_status(cfg3).set_index("stage").at["T", "planned"]
    assert (st3.read("genotypes")["order"] == 3).sum() == math.comb(6, 3)
    # singles only: no epistasis rows, the tables exist and are empty
    cfg1 = make_cfg(tmp_path, "singles", stages=["N", "E"], max_order=1, chunk_rows=100)
    st1 = RunStore(run_screen(cfg1, workers=1, backend=backend()))
    assert st1.read("epistasis").empty and st1.read("summary").empty and len(st1.read("evals")) == 7 * 4


def test_parameter_space_map_stage(tmp_path, reg_human):
    cfg = make_cfg(tmp_path, "map", parameter_map=True, chunk_rows=2000, loci=["slow.aox", "slow.q_mph"])
    assert runner.stage_ids(cfg) == ["N", "P"]
    root = run_screen(cfg, workers=1, backend=ToyBackend(base=reg_human.defaults()))
    st = RunStore(root)
    plan = st.read_plan("P")
    handles = [h for h in reg_human.gene_handles() if not h.startswith("num.decoy_") and reg_human[h].default > 0]
    n = 2 * len(handles)
    assert len(plan) == 1 + n + math.comb(n, 2) - len(handles) and (plan["tag"] == "map").all()
    eps = st.read("epistasis")
    pair = eps[(eps["set_id"] == "slow.aox:slow.aox*0.7 | slow.q_mph:slow.q_mph*1.4") & (eps["phenotype"] == "M11")]
    model = ToyModel.default(reg_human.gene_handles())
    assert pair["eps_M"].iloc[0] == pytest.approx(model.beta("slow.aox", "slow.q_mph") * LN07 * math.log(1.4),
                                                  abs=1e-12)
    # the panel pair and the map pair at x0.7 are the same parameter row
    evals = st.read("evals").set_index("genotype_id")
    assert (evals.at["slow.aox:slow.aox*0.7 | slow.q_mph:slow.q_mph*0.7", "param_key"]
            == evals.at["slow.aox:slow.aox_lo/+ | slow.q_mph:slow.q_mph_lo/+", "param_key"])


def test_common_variant_scale_guard_refuses_to_run(tmp_path, reg_human):
    model = planted_model(linear={"slow.aox": 8.0, "slow.fold": 0.1})
    common = locus("RISK", "slow.aox", 0.8, allele="RISK_common", allele_class="risk_common")
    other = locus("F", "slow.fold", 0.7)
    make = lambda *loci: EffectBackend(loci, ToyEvaluator(model=model), base=reg_human.defaults(), controls=False)
    cfg = make_cfg(tmp_path, "guard", stages=["N", "E"])
    with pytest.raises(ScreenError, match="common-variant scale guard.*RISK_common"):
        run_screen(cfg, workers=1, backend=make(common, other))
    assert not RunStore(run_dir(cfg)).has_plan("E")
    mild = locus("RISK", "slow.aox", 0.99, allele="RISK_common", allele_class="risk_common")
    root = run_screen(make_cfg(tmp_path, "guard_ok", stages=["N", "E"]), workers=1, backend=make(mild, other))
    assert RunStore(root).read_manifest()["status"] == "complete"


def test_member_backgrounds_and_effect_sampling_switch(tmp_path, reg_human):
    base = reg_human.defaults()
    members = base.replace({"slow.K_P": np.array([3.5, 3.8, 4.2]), "slow.chop": np.array([0.9, 1.0, 1.1])})
    loci = [locus("A", "slow.chop", 0.7, gsd=1.4), locus("B", "slow.fold", 0.7, gsd=1.4)]
    model = planted_model(pairs={("slow.chop", "slow.fold"): -2.0})
    backend = EffectBackend(loci, ToyEvaluator(model=model), base=base, members=members, controls=False)
    cfg = make_cfg(tmp_path, "bg", stages=["N", "E"], chunk_rows=100, ensemble={"n_members": 64})
    assert backend.n_members(cfg) == 3                                   # the injected backgrounds decide
    root = run_screen(cfg, workers=1, backend=backend)
    st = RunStore(root)
    frame = st.read("members")
    assert set(frame.columns) == {"member_id", "accepted", "slow.chop", "slow.K_P", "M7_wt", "M11_wt"}
    np.testing.assert_allclose(frame["M11_wt"], TOY_M0 + 0.3 * np.log([0.9, 1.0, 1.1]), atol=1e-12)
    plan = st.read_plan("E")
    assert plan["param_key"].nunique() == len(plan)                     # different backgrounds are never merged
    assert not plan["compose_clipped"].any()
    draws = st.read("draws")
    assert len(draws) == 6 and set(draws["allele_id"]) == {"A_lof", "B_lof"}
    eps = st.read("epistasis")
    paired = eps[(eps["phenotype"] == "M11") & (eps["member_id"] >= 0)].sort_values("member_id")
    assert (paired["censored"] == 0).all()
    z = draws.pivot(index="member_id", columns="allele_id", values="z")
    xa = np.log(np.minimum(0.7 * 1.4 ** z["A_lof"].to_numpy(), 1.0))
    xb = np.log(np.minimum(0.7 * 1.4 ** z["B_lof"].to_numpy(), 1.0))
    np.testing.assert_allclose(paired["eps_M"], -2.0 * xa * xb, atol=1e-10)      # within member, on paired draws
    off = make_cfg(tmp_path, "bg_off", stages=["N", "E"], chunk_rows=100,
                   ensemble={"n_members": 64, "sample_effects": False})
    st_off = RunStore(run_screen(off, workers=1, backend=backend))
    assert st_off.read("draws").empty
    eps_off = st_off.read("epistasis")
    np.testing.assert_allclose(eps_off.loc[eps_off["phenotype"] == "M11", "eps_M"], -2.0 * LN07 ** 2, atol=1e-10)


def test_toy_backend_defaults_and_backend_pickles(reg_human):
    cfg = config_from_mapping({"run": {"calibrated": False}, "screen": {"kernel": "toy", "panel": "toy"}})
    backend = runner.resolve_backend(cfg)
    panel = backend.loci(cfg)
    assert len(panel) == 59 and len(backend.control_loci(cfg)) == 10            # the 59 gene handles of SPEC 8.2
    assert all(l.other_state() is not None for l in panel)
    clone = pickle.loads(pickle.dumps(backend))
    assert clone.fingerprint(cfg) == backend.fingerprint(cfg)
    assert ToyBackend(base=reg_human.defaults(), model=planted_model()).fingerprint(cfg) != backend.fingerprint(cfg)
    sets = [(), (panel[0],), (panel[0], panel[5])]
    a = backend.compose(cfg, sets, np.array([NOMINAL_MEMBER, 0, 1])).params.row_keys()
    b = clone.compose(cfg, sets, np.array([NOMINAL_MEMBER, 0, 1])).params.row_keys()
    np.testing.assert_array_equal(a, b)                                         # parent and worker agree bitwise


def test_catalog_backend_runs_the_toy_kernel_on_catalog_loci(tmp_path):
    """Integration with the gene layer (U5). The packaged catalog must load: a broken catalog fails this test
    instead of skipping it."""
    from betacell.genes.catalog import load_catalog
    registry = ParamRegistry.load("human", calibrated=False)
    catalog = load_catalog(registry=registry)
    catalog.panel("core")
    backend = runner.CatalogBackend(catalog, "core", ToyEvaluator())
    core = backend.loci(make_cfg(tmp_path))
    assert len(core) == 79 and len({l.gene for l in core}) == 77 and space.count_sets(core, 2) == 3078
    cfg = make_cfg(tmp_path, "catalog", panel="core", stages=["N", "E"], chunk_rows=500,
                   loci=["KCNJ11_lof", "ABCC8_lof", "GCK_lof", "WFS1_lof", "BCL2L11_null", "DYRK1A_het", "EIF2AK3_lof",
                         "TRMT10A_lof", "INS_null"],
                   ensemble={"n_members": 3})
    root = run_screen(cfg, workers=1, backend=backend)
    st = RunStore(root)
    genotypes = st.read("genotypes").set_index("genotype_id")
    assert "GCK:GCK_lof/+ | WFS1:WFS1_lof/+" in genotypes.index and genotypes.at["WT", "order"] == 0
    # a start-value change (init.B0) is flagged developmental; a neutral x1 on init.B0 or slow.f_ins is neither
    # developmental nor a shared parameter (EIF2AK3 het: B0 x1; TRMT10A het: f_ins x1 next to INS_null x0.75)
    flags = genotypes["flags"]
    assert "developmental" in flags["DYRK1A:DYRK1A_het/+"] and "developmental" in flags["DYRK1A:DYRK1A_het/+ | GCK:GCK_lof/+"]
    assert "developmental" not in flags["EIF2AK3:EIF2AK3_lof/+"] and "developmental" not in flags["GCK:GCK_lof/+"]
    assert genotypes.at["DYRK1A:DYRK1A_het/+ | EIF2AK3:EIF2AK3_lof/+", "shared_params"] == []
    assert genotypes.at["INS:INS_null/+ | TRMT10A:TRMT10A_lof/+", "shared_params"] == []
    assert "dose_response" not in flags["INS:INS_null/+ | TRMT10A:TRMT10A_lof/+"]
    # two subunits of the K(ATP) channel compose to the same vector and are simulated once (SPEC 7.5)
    plan = st.read_plan("N").set_index("genotype_id")
    assert plan.at["KCNJ11:KCNJ11_lof/+", "param_key"] == plan.at["ABCC8:ABCC8_lof/+", "param_key"]
    eps = st.read("epistasis")
    katp = eps[eps["set_id"] == "ABCC8:ABCC8_lof/+ | KCNJ11:KCNJ11_lof/+"]
    assert (katp["class"] == "dose_response").all()
    checks = st.read("controls")
    assert checks.loc[checks["control"].isin(("sham", "decoy", "dose_response")), "passed"].all()
    assert set(genotypes.loc[genotypes["kinds"] == "gene", "min_evidence"]) <= {"A", "B", "C", "D"}
    assert json.dumps(st.read_manifest()["sha256"]["catalog"]) != "{}"
    # parameter-space map: handles whose default is 0 enter at their catalog values (SPEC 7.4)
    by_gene: dict[str, list[ScreenLocus]] = {}
    for item in backend.map_loci(cfg):
        by_gene.setdefault(item.gene, []).append(item)
    assert [e.value for l in by_gene["slow.m_frac"] for e in l.effects] == [0.5, 1.0]      # INS_misfold het ; hom
    assert all(e.kind == "set" for l in by_gene["slow.m_frac"] for e in l.effects)
    assert [e.value for l in by_gene["fast.v_GK"] for e in l.effects] == [0.7, 1.4]
    assert not any(g.startswith("num.decoy_") for g in by_gene)


# ---------------------------------------------------------------------------------------------------------------------
# quarantine and caveat labels in the run directory (SPEC 7.9, 9.6)
# ---------------------------------------------------------------------------------------------------------------------
#: SPEC 9.6 for the human profile: labels of the core / anchor alleles that carry any.
SPEC_9_6_HUMAN = {
    "KCNJ11_lof": {"quarantined", "direction_only"},        # human severity of K(ATP) loss: G08 fails, direction only
    "ABCC8_lof": {"quarantined", "direction_only"},
    "EIF2AK3_lof": {"quarantined", "calibrated_severity"},  # PERK arm (G12, E09); start value calibrated
    "PPP1R15B_lof": {"quarantined"},                        # PERK arm
    "WFS1_lof": {"calibrated_severity"},                    # passes G13 only through leak x5
    "HNF1A_lof": {"direction_only"},                        # until G14 passes
}


def test_labels_of_spec_9_6_reach_every_table_of_a_run_on_the_real_catalog(tmp_path):
    """No row of ``genotypes``, ``summary``, the candidate tables or ``failing_sets`` shows a quarantined,
    direction-only or calibrated-severity allele without its label (the KCNJ11_lof and ABCC8_lof rows used to
    have empty flags)."""
    from betacell.genes.catalog import load_catalog
    from betacell.genes.schema import CAVEAT_KINDS
    assert space.LABEL_KINDS == CAVEAT_KINDS
    catalog = load_catalog(registry=ParamRegistry.load("human", calibrated=False))
    for allele, kinds in SPEC_9_6_HUMAN.items():            # the catalog states SPEC 9.6 (and nothing else here)
        assert set(catalog.labels(allele)) == kinds, allele
    clean = ["GCK_lof", "BCL2L11_null", "NFE2L2_red"]
    assert not any(catalog.labels(a) for a in clean)
    backend = runner.CatalogBackend(catalog, "core", ToyEvaluator())
    cfg = make_cfg(tmp_path, "labels", panel="core", stages=["N", "E"], chunk_rows=500, relevance=0.05,
                   loci=[*SPEC_9_6_HUMAN, *clean], ensemble={"n_members": 3})
    st = RunStore(run_screen(cfg, workers=1, backend=backend))
    genotypes = st.read("genotypes").set_index("genotype_id")
    assert {"labels", "label_detail"} <= set(genotypes.columns)

    def expected(loci: list[str]) -> list[str]:
        alleles = [l.split("@")[0] for l in loci if l.split("@")[0] in catalog.alleles]      # not dose-curve points
        kinds = set().union(*(set(catalog.labels(a)) for a in alleles)) if alleles else set()
        return [k for k in CAVEAT_KINDS if k in kinds]

    assert len(genotypes) > 60
    for gid, row in genotypes.iterrows():
        want = expected(list(row["loci"]))
        assert row["labels"] == ",".join(want), gid
        flags = row["flags"].split(",") if row["flags"] else []
        assert [f for f in flags if f in CAVEAT_KINDS] == want, gid                # ... and inside `flags`
        assert sorted({d.split(":", 1)[0] for d in row["label_detail"]}) == sorted(want), gid
    for gid in ("KCNJ11:KCNJ11_lof/+", "ABCC8:ABCC8_lof/+"):
        assert genotypes.at[gid, "labels"] == "quarantined,direction_only"
        assert {"quarantined", "direction_only"} <= set(genotypes.at[gid, "flags"].split(","))
    pair = "GCK:GCK_lof/+ | KCNJ11:KCNJ11_lof/+"
    assert genotypes.at[pair, "label_detail"] == ["quarantined:KCNJ11_lof@het", "direction_only:KCNJ11_lof@het"]
    assert genotypes.at["GCK:GCK_lof/+", "labels"] == "" and genotypes.at["WT", "labels"] == ""
    assert genotypes.at["HNF1A:HNF1A_lof/+ | WFS1:WFS1_lof/+", "labels"] == "direction_only,calibrated_severity"
    # summary, the candidate tables made from it, and the minimal failing sets carry the genotype's labels
    summary = st.read("summary")
    assert len(summary) and (summary["labels"].to_numpy() == genotypes["labels"].reindex(summary["set_id"]).to_numpy()).all()
    labelled = summary[summary["set_id"].str.contains("KCNJ11_lof|ABCC8_lof")]
    assert len(labelled) and labelled["labels"].str.contains("quarantined").all()
    tables = epistasis.candidate_tables(summary, relevance=cfg.relevance)
    shown = pd.concat(tables.values())
    assert len(shown) and (shown["labels"].to_numpy() == genotypes["labels"].reindex(shown["set_id"]).to_numpy()).all()
    assert shown["labels"].str.contains("quarantined").any()         # a quarantined set is listed - with its label
    failing = st.read("failing_sets")
    assert (failing["labels"].to_numpy() == genotypes["labels"].reindex(failing["set_id"]).to_numpy()).all()


def test_combination_quarantine_and_profile_specific_labels(tmp_path):
    """SPEC 9.6: dominant INS misfolding x CHOP is quarantined in the mouse profile as a combination (neither
    allele alone); the K(ATP) severity and HNF1A labels hold for the human profile only."""
    from betacell.genes.catalog import load_catalog
    cfg = make_cfg(tmp_path)
    for profile, combo in (("mouse", ("quarantined:ins_misfold_x_chop_mouse",)), ("human", ())):
        catalog = load_catalog(registry=ParamRegistry.load(profile, calibrated=False))
        backend = runner.CatalogBackend(catalog, "core", ToyEvaluator())
        adapt = lambda allele: backend._adapt(catalog.locus(allele))
        ins, chop, katp, hnf1a = (adapt(a) for a in ("INS_misfold", "DDIT3_null", "KCNJ11_lof", "HNF1A_lof"))
        own = tuple(f"{k}:{ins.id}" for k in ins.labels)
        assert backend.set_labels(cfg, (ins, chop)) == own + combo
        assert backend.set_labels(cfg, (chop,)) == () and backend.set_labels(cfg, (ins,)) == own
        if profile == "human":
            assert ins.labels == ("direction_only",) and hnf1a.labels == ("direction_only",)
            assert katp.labels == ("quarantined", "direction_only")
        else:
            assert ins.labels == () and hnf1a.labels == () and katp.labels == ()
    # a locus cannot carry a label outside SPEC 9.6, and the default backend reports the labels of its loci
    with pytest.raises(ValueError, match="labels"):
        space.ScreenLocus(gene="G", allele="G_x", labels=("validated",))
    locus = space.ScreenLocus(gene="G", allele="G_x", zygosity="het", labels=("calibrated_severity", "quarantined"))
    assert locus.labels == ("quarantined", "calibrated_severity")              # canonical order
    assert ToyBackend(profile="human", calibrated=False).set_labels(cfg, (locus,)) == (
        "quarantined:G_x@het", "calibrated_severity:G_x@het")
    duck = type("DuckLocus", (), {"gene": "G", "allele_id": "G_x", "labels": ("quarantined",)})()
    assert space.as_locus(duck).labels == ("quarantined",)


# ---------------------------------------------------------------------------------------------------------------------
# acceptance gate of a screen (SPEC 9, 8.4.1)
# ---------------------------------------------------------------------------------------------------------------------
class ModelLikeEvaluator(ToyEvaluator):
    """The toy arithmetic WITHOUT the ``is_toy`` mark: to the runner this is a kernel that simulates the model, so
    the acceptance gate applies (cheap stand-in for the engine in the gate tests)."""

    is_toy = False


def _scoreboard(profile: str = "human", *, failing: int = 0, unjudged: int = 0, calibrated: bool = False,
                model_version: str | None = None):
    """A scoreboard over the hard and hard-q rows of ``profile``: all pass, except ``failing`` hard rows that fail
    and ``unjudged`` rows without a protocol."""
    import betacell
    from betacell.validation.registry import load_targets
    from betacell.validation.runner import Result, Scoreboard

    targets = load_targets()
    hard = [t for t in targets.select(profile=profile) if t.is_hard]
    fail_keys = {t.key for t in [t for t in hard if t.tier == "hard"][:failing]}
    open_keys = {t.key for t in [t for t in hard if t.key not in fail_keys][:unjudged]}
    results = [Result(t, "fail", 0.0) if t.key in fail_keys else
               Result(t, "not implemented") if t.key in open_keys else Result(t, "pass", 1.0) for t in hard]
    meta = {"model_version": betacell.MODEL_VERSION if model_version is None else model_version,
            "calibrated": calibrated}
    return Scoreboard(results, profiles=(profile,), all_targets=targets, meta=meta)


def test_a_model_screen_is_refused_while_hard_rows_are_unjudged_unless_overridden(tmp_path, reg_human):
    """The gate "a hard failure blocks screens" (SPEC 9) used to be ineffective: a scoreboard whose protocols are
    'not implemented' read passed = True. Now a screen of the model needs gate PASS or the explicit override, and
    the manifest says which."""
    panel = runner.toy_panel(reg_human)[:3]
    gated = runner.EffectBackend(panel, ModelLikeEvaluator(), base=reg_human.defaults())
    cfg = make_cfg(tmp_path, "gate")
    assert cfg.require_acceptance == "pass" and gated.gated(cfg)
    # 1. the real scoreboard of this build: no protocol judged any hard row -> refused, nothing written
    with pytest.raises(runner.ScreenError, match="UNVERIFIED.*105 hard or hard-q rows were not judged.*require_acceptance"):
        run_screen(cfg, workers=1, backend=gated)
    with pytest.raises(runner.ScreenError, match="UNVERIFIED"):
        runner.run_chunk(cfg, "N", 0, backend=gated)
    assert not run_dir(cfg).exists()
    # 2. the explicit override runs, and the manifest records the verdict, the override and the scoreboard
    override = make_cfg(tmp_path, "gate", require_acceptance="unverified")
    assert run_dir(override) != run_dir(cfg)                             # the override is part of the config hash
    manifest = RunStore(run_screen(override, workers=1, backend=gated)).read_manifest()
    assert manifest["acceptance"] == {"applied": True, "gate": "unverified", "required": "unverified",
                                      "override": True, "hard_failures": [], "n_hard_unverified": 105,
                                      "n_hard_missing": 0}
    assert manifest["config"]["screen"]["require_acceptance"] == "unverified"
    assert manifest["scoreboard"]["gate"] == "unverified" and manifest["scoreboard"]["passed"] is False
    assert manifest["scoreboard"]["counts"] == {"not implemented": 105} and manifest["status"] == "complete"
    # 3. every hard row judged and passing: runs without any override
    passing = make_cfg(tmp_path, "gate-pass")
    manifest = RunStore(run_screen(passing, workers=1, backend=gated, scoreboard=_scoreboard())).read_manifest()
    assert manifest["acceptance"]["gate"] == "pass" and manifest["acceptance"]["override"] is False
    assert manifest["scoreboard"]["passed"] is True
    # 4. one unjudged hard row is enough to refuse; a failing hard row is refused even under "unverified"
    one_open = make_cfg(tmp_path, "gate-open")
    with pytest.raises(runner.ScreenError, match="UNVERIFIED.*1 hard or hard-q rows"):
        run_screen(one_open, workers=1, backend=gated, scoreboard=_scoreboard(unjudged=1))
    for level in ("pass", "unverified"):
        failing = make_cfg(tmp_path, f"gate-fail-{level}", require_acceptance=level)
        with pytest.raises(runner.ScreenError, match="FAIL.*hard failures.*require_acceptance = 'any'"):
            run_screen(failing, workers=1, backend=gated, scoreboard=_scoreboard(failing=2))
        assert not run_dir(failing).exists()
    anyway = make_cfg(tmp_path, "gate-any", require_acceptance="any")
    manifest = RunStore(run_screen(anyway, workers=1, backend=gated,
                                   scoreboard=_scoreboard(failing=2))).read_manifest()
    assert manifest["acceptance"]["gate"] == "fail" and manifest["acceptance"]["override"] is True
    assert len(manifest["acceptance"]["hard_failures"]) == 2 and manifest["scoreboard"]["gate"] == "fail"
    # 5. a scoreboard of another profile, model version or calibration setting is not accepted
    for stale in (_scoreboard("mouse"), _scoreboard(model_version="0" * 12), _scoreboard(calibrated=True)):
        with pytest.raises(runner.ScreenError, match="does not belong to this run"):
            run_screen(make_cfg(tmp_path, "gate-stale"), workers=1, backend=gated, scoreboard=stale)
    # 6. a resumed run keeps the record written when the directory was created
    again = RunStore(run_screen(override, workers=1, backend=gated)).read_manifest()
    assert again["acceptance"]["override"] is True and again["acceptance"]["gate"] == "unverified"


def test_toy_runs_are_not_gated_and_say_so(tmp_path, reg_human):
    cfg = make_cfg(tmp_path, "toy-gate")
    backend = ToyBackend(runner.toy_panel(reg_human)[:3], profile="human", calibrated=False)
    assert not backend.gated(cfg) and ToyEvaluator.is_toy
    manifest = RunStore(run_screen(cfg, workers=1, backend=backend)).read_manifest()
    assert manifest["acceptance"]["applied"] is False and manifest["acceptance"]["gate"] is None
    assert manifest["scoreboard"] is None and "toy" in manifest["acceptance"]["note"]
    # the real kernel (no injected evaluator) is gated
    assert runner.EffectBackend(backend.loci(cfg), None).gated(cfg)
    with pytest.raises(ConfigError, match="require_acceptance"):
        make_cfg(tmp_path, "bad", require_acceptance="maybe")


# ---------------------------------------------------------------------------------------------------------------------
# numerical confirmation of the reported hits (SPEC 7.7, 7.8)
# ---------------------------------------------------------------------------------------------------------------------
class StepSensitiveEvaluator(ToyEvaluator):
    """Toy kernel whose planted interactions exist at 5-day steps only: below that step it is purely additive. A
    hit of such a kernel is a step-size artefact and must not survive the confirmation."""

    is_toy = True
    fingerprint = "step-sensitive-toy-v1"

    def __init__(self, model: ToyModel) -> None:
        super().__init__(model=model)
        self.additive = ToyEvaluator(model=ToyModel.planted(model.names, linear={
            n: float(model.linear["M11"][i]) for i, n in enumerate(model.names)}))

    def __call__(self, p, *, immune=False):
        if p.scalar("num.dt") < 5.0:
            return self.additive(p, immune=immune)
        return super().__call__(p, immune=immune)


def test_confirmation_numerics_are_half_step_seven_classes_and_two_more_rounds(tmp_path, reg_human):
    """SPEC 7.7 / 7.8 / B.2: hits are confirmed at 2.5-day steps (half of 5), K = 7 and 4 + 2 bisection rounds."""
    cfg = make_cfg(tmp_path)
    p = reg_human.defaults()
    assert (cfg.confirm_dt_factor, cfg.K_confirm, cfg.confirm_extra_rounds, cfg.top_hits) == (0.5, 7, 2, 50)
    screen = runner._run_params(cfg, p, runner._stage_K(cfg, "N"), "N")
    assert (screen.scalar("num.dt"), screen.scalar("num.K"), screen.scalar("num.bisect_rounds")) == (5.0, 1.0, 4.0)
    confirm = runner._run_params(cfg, p, runner._stage_K(cfg, "C"), "C")
    assert (confirm.scalar("num.dt"), confirm.scalar("num.K"), confirm.scalar("num.bisect_rounds")) == (2.5, 7.0, 6.0)
    # relative to the run's own numerics, and K_confirm is not overridden by [run] K
    custom = config_from_mapping({"run": {"dt": 2.0, "bisect_rounds": 3, "K": 1, "calibrated": False},
                                  "screen": {"kernel": "toy", "panel": "toy", "confirm_dt_factor": 0.25}})
    confirm = runner._run_params(custom, p, runner._stage_K(custom, "C"), "C")
    assert (confirm.scalar("num.dt"), confirm.scalar("num.K"), confirm.scalar("num.bisect_rounds")) == (0.5, 7.0, 5.0)
    with pytest.raises(ConfigError, match="top_hits"):
        make_cfg(tmp_path, "bad", top_hits=-1)


def test_reported_hits_are_reevaluated_at_the_confirmation_numerics(planted_run):
    cfg, st, model, loci = planted_run
    confirmation = st.read("confirmation")
    assert list(confirmation.columns) == list(runner.CONFIRMATION_COLUMNS) and "confirmation" in store.TABLES
    tables = epistasis.candidate_tables(st.read("summary"), relevance=cfg.relevance, p_robust=cfg.p_robust,
                                        p_fail_single_max=cfg.p_fail_single_max, p_fail_set_min=cfg.p_fail_set_min)
    # every reported hit of every candidate table is there, in the table's order, and nothing else
    assert sum(len(t) for t in tables.values()) == len(confirmation) > 3
    for name, table in tables.items():
        rows = confirmation[confirmation["table"] == name]
        assert list(rows["set_id"]) == list(table["set_id"]) and list(rows["rank"]) == list(range(1, len(table) + 1))
    assert _gid("slow.aox", "slow.q_mph") in set(confirmation.loc[confirmation["table"] == "synergy", "set_id"])
    # the numerics of the two evaluations
    assert (confirmation["dt"] == 5.0).all() and (confirmation["dt_confirm"] == 2.5).all()
    assert (confirmation["K_confirm"] == 7).all() and (confirmation["rounds_confirm"] == 6).all()
    assert set(confirmation["K"]) <= {1, 3}
    plan = st.read_plan("C")
    assert (plan["K"] == 7).all() and (plan["dt"] == 2.5).all() and (plan["tag"] == "confirm").all()
    assert (plan["member_id"] == NOMINAL_MEMBER).all() and "WT" in set(plan["genotype_id"])
    hit_loci = st.read("genotypes").set_index("genotype_id")["loci"]
    for set_id in confirmation["set_id"]:                                # every subset of every hit was evaluated
        subsets = {space.genotype_id([next(l for l in loci if l.id == i) for i in combo])
                   for k in range(len(hit_loci[set_id]) + 1) for combo in itertools.combinations(hit_loci[set_id], k)}
        assert subsets <= set(plan["genotype_id"])
    # the toy kernel does not depend on step or class count: every call is confirmed with identical numbers
    assert confirmation["confirmed"].all() and confirmation["same_class"].all()
    np.testing.assert_allclose(confirmation["eps_M_confirm"], confirmation["eps_M"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(confirmation["t_dx11_confirm"].to_numpy(), confirmation["t_dx11"].to_numpy())
    manifest = st.read_manifest()
    assert manifest["status"] == "complete" and manifest["stages"][-1]["stage"] == "C"
    assert manifest["confirmation"]["hits"] == len(confirmation) == manifest["confirmation"]["confirmed"]
    assert manifest["confirmation"]["hash"] == frame_hash(confirmation)
    assert (manifest["confirmation"]["dt_factor"], manifest["confirmation"]["K"]) == (0.5, 7)
    labels = st.read("genotypes").set_index("genotype_id")["labels"]
    assert (confirmation["labels"].to_numpy() == labels.reindex(confirmation["set_id"]).to_numpy()).all()


def test_a_hit_that_is_a_step_size_artefact_is_not_confirmed(tmp_path, reg_human):
    model = planted_model(pairs={("slow.aox", "slow.q_mph"): -6.0, ("slow.f_mis", "slow.fold"): 5.0},
                          linear={n: 0.5 for n in NAMES})
    loci = [locus(n, n, 0.7, allele=f"{n}_lo") for n in NAMES[:4]]
    backend = EffectBackend(loci, StepSensitiveEvaluator(model), base=reg_human.defaults(), controls=False)
    cfg = make_cfg(tmp_path, "artefact", stages=["N"], chunk_rows=64)
    st = RunStore(run_screen(cfg, workers=1, backend=backend))
    confirmation = st.read("confirmation").set_index("set_id")
    synergy = _gid("slow.aox", "slow.q_mph")
    assert confirmation.at[synergy, "table"] == "synergy" and confirmation.at[synergy, "class"] == "synergistic"
    assert confirmation.at[synergy, "eps_M"] == pytest.approx(-6.0 * LN07 ** 2, abs=1e-9)
    assert confirmation.at[synergy, "eps_M_confirm"] == pytest.approx(0.0, abs=1e-12)
    assert confirmation.at[synergy, "class_confirm"] == "additive"
    assert not confirmation["confirmed"].any() and not confirmation["same_class"].any()
    assert st.read_manifest()["confirmation"]["confirmed"] == 0 < st.read_manifest()["confirmation"]["hits"]
    # top_hits = 0 switches the confirmation off: no stage C, no table
    off = make_cfg(tmp_path, "artefact-off", stages=["N"], chunk_rows=64, top_hits=0)
    st = RunStore(run_screen(off, workers=1, backend=backend))
    manifest = st.read_manifest()
    assert manifest["status"] == "complete" and [s["stage"] for s in manifest["stages"]] == ["N"]
    assert not st.has("confirmation") and "confirmation" not in manifest and not st.has_plan("C")
    # ... and top_hits = 1 confirms the first row of each table only
    one = make_cfg(tmp_path, "artefact-one", stages=["N"], chunk_rows=64, top_hits=1)
    confirmation = RunStore(run_screen(one, workers=1, backend=backend)).read("confirmation")
    assert confirmation.groupby("table").size().max() == 1 and (confirmation["rank"] == 1).all()
