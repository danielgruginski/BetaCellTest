"""Validation harness (build unit U7, SPEC 9): targets and interactions data, the split guard, the protocol
registry, the scoreboard runner and the quarantine logic.

The tables below (ids, tiers, splits, recorded values) were typed from SPEC 9.1-9.5 and Appendix B.3 independently
of ``targets.yaml``; the tests compare the two transcriptions.
"""
from __future__ import annotations

import hashlib
import json
import math
import textwrap
import types

import numpy as np
import pandas as pd
import pytest

import betacell
from betacell.params import PROFILES, ParamSet, data_path
from betacell.provenance import STANDING_DISCLAIMER, Tag
from betacell.types import load_environments
from betacell.validation import registry as reg
from betacell.validation import runner
from betacell.validation.registry import (HoldoutAccessError, Measurement, ProtocolContext, ProtocolError,
                                          ProtocolRegistry, TargetsError, calibration_targets, holdout_unlocked,
                                          known_allele_pairs, load_interactions, load_targets, parse_interactions,
                                          parse_targets, protocol)
from betacell.validation.runner import (Scoreboard, active_labels, interaction_sign_accuracy, load_protocol_modules,
                                        quarantine, quarantine_report, quarantined_alleles, run_validation,
                                        unvalidated_mechanisms)

# ---------------------------------------------------------------------------------------------------------------------
# SPEC tables, typed independently of the data file
# ---------------------------------------------------------------------------------------------------------------------
IDS_91 = [f"N{i:02d}" for i in range(1, 14)] + ["C01", "C02", "C03"]
IDS_92 = ["F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08", "F09", "F08F", "F09F", "F11", "F12", "F13", "F15",
          "F16", "F17", "F18", "F20", "F21", "F22", "F23", "F24", "F25", "F27", "F28", "AUD"]
IDS_93 = ["S01", "S02", "S03", "S05", "S06", "S07", "S09", "S10", "S11", "S12", "S13", "S14",
          "O01", "O02", "O03", "O04", "O05", "O06", "O07", "O08", "O09"]
IDS_94 = ["G01", "G02", "G03", "G04", "G05", "G06", "G07", "G08", "G09", "G10", "G11", "G12", "G13", "G14", "G16",
          "G17", "G18", "G19", "G20", "G21", "G22", "G30", "G31"]
IDS_95 = ["E01", "E02", "E03", "E04", "E05", "E07", "E08", "E09", "E10", "E11", "E12", "E13", "E14", "E15", "E16"]
ALL_IDS = IDS_91 + IDS_92 + IDS_93 + IDS_94 + IDS_95

CAL = ("F01 F02 F03 F04 F05 F08 F09 F11 F12 F15 F16 F18 F20 F21 F27 S01 S02 S05 S06 S07 S10 S11 O01 O02 O03 "
       "G01 G05 G09 G12 G13 G14 G18 G30").split()
HOLD = ("F06 F07 F13 F17 F22 F23 F24 F25 F28 S03 S09 S12 S13 S14 O04 O05 O06 O07 O08 "
        "G02 G03 G04 G06 G07 G08 G10 G11 G16 G19 G20 G21 G22").split()
NO_SPLIT = IDS_91 + ["F08F", "F09F", "AUD", "O09", "G17", "G31"]
MOVED_TO_CAL = {"F05", "S02", "F20", "F21"}                 # Appendix B.1 item 14

#: Tiers of the rows of each test (SPEC 9.2-9.5; F04, F05 and F15 mix tiers).
TIERS = {
    **{i: {"hard"} for i in IDS_91},
    "F01": {"hard"}, "F02": {"hard"}, "F03": {"hard"}, "F04": {"hard", "soft"}, "F05": {"soft", "info"},
    "F06": {"soft"}, "F07": {"soft"}, "F08": {"soft"}, "F09": {"soft"}, "F08F": {"info"}, "F09F": {"info"},
    "F11": {"hard"}, "F12": {"soft"}, "F13": {"hard"}, "F15": {"hard", "soft"}, "F16": {"soft"}, "F17": {"hard"},
    "F18": {"soft"}, "F20": {"hard"}, "F21": {"hard"}, "F22": {"hard"}, "F23": {"soft"}, "F24": {"hard"},
    "F25": {"hard"}, "F27": {"soft"}, "F28": {"info"}, "AUD": {"hard"},
    "S01": {"hard"}, "S02": {"soft"}, "S03": {"soft"}, "S05": {"hard"}, "S06": {"soft"}, "S07": {"soft"},
    "S09": {"soft"}, "S10": {"hard"}, "S11": {"soft"}, "S12": {"soft"}, "S13": {"soft"}, "S14": {"soft"},
    "O01": {"hard"}, "O02": {"hard"}, "O03": {"hard"}, "O04": {"soft"}, "O05": {"soft"}, "O06": {"soft"},
    "O07": {"info"}, "O08": {"soft"}, "O09": {"hard"},
    "G01": {"hard"}, "G02": {"soft"}, "G03": {"hard"}, "G04": {"hard"}, "G05": {"hard"}, "G06": {"soft"},
    "G07": {"info"}, "G08": {"hard-q"}, "G09": {"hard-q"}, "G10": {"hard-q"}, "G11": {"soft"}, "G12": {"hard-q"},
    "G13": {"soft"}, "G14": {"soft"}, "G16": {"soft"}, "G17": {"info"}, "G18": {"hard"}, "G19": {"soft"},
    "G20": {"soft"}, "G21": {"soft"}, "G22": {"hard"}, "G30": {"soft"}, "G31": {"hard"},
    "E01": {"hard-q"}, "E02": {"soft"}, "E03": {"soft"}, "E04": {"soft"}, "E05": {"soft"}, "E07": {"soft"},
    "E08": {"info"}, "E09": {"hard-q"}, "E10": {"soft"}, "E11": {"soft"}, "E12": {"info"}, "E13": {"info"},
    "E14": {"info"}, "E15": {"info"}, "E16": {"info"},
}

#: Profiles the SPEC tables state explicitly.
PROFILES_OF = {
    "F01": {"mouse"}, "F02": {"mouse"}, "F03": {"human"}, "F04": {"mouse"}, "F05": {"mouse"}, "F06": {"mouse"},
    "F07": {"mouse"}, "F08": {"mouse"}, "F09": {"mouse"}, "F08F": {"mouse"}, "F09F": {"mouse"},
    "F11": {"human", "mouse"}, "F12": {"human", "mouse"}, "F13": {"human", "mouse"}, "F15": {"mouse"},
    "F16": {"human"}, "F17": {"mouse"}, "F18": {"human", "mouse"}, "F20": {"human", "mouse"},
    "F21": {"human", "mouse"}, "F22": {"human", "mouse"}, "F23": {"human", "mouse"}, "F24": {"human", "mouse"},
    "F25": {"mouse"}, "F27": {"human", "mouse"}, "F28": {"mouse"}, "AUD": {"mouse"},
    "S01": {"human", "mouse"}, "S02": {"human", "mouse"}, "S03": {"human", "mouse"}, "S05": {"human", "mouse"},
    "S06": {"human", "mouse"}, "S07": {"human", "mouse"}, "S09": {"mouse"}, "S10": {"human"}, "S11": {"mouse"},
    "S12": {"human"}, "S13": {"human"}, "S14": {"human"}, "O01": {"human"}, "O02": {"human"}, "O03": {"human"},
    "O04": {"human"}, "O05": {"mouse"}, "O06": {"human"}, "O07": {"human"}, "O08": {"human"},
    "G01": {"human"}, "G02": {"mouse"}, "G03": {"human"}, "G04": {"human"}, "G05": {"human"}, "G08": {"human"},
    "G09": {"mouse"}, "G10": {"mouse"}, "G11": {"human"}, "G12": {"mouse"}, "G13": {"human", "mouse"},
    "G14": {"human"}, "G16": {"human"}, "G18": {"human", "mouse"}, "E01": {"mouse"}, "E09": {"mouse"},
}

MODELS_OF = {
    "F01": {"F"}, "F02": {"R", "F"}, "F03": {"R"}, "F04": {"R", "F"}, "F05": {"R", "F"}, "F06": {"F"}, "F07": {"F"},
    "F08": {"R"}, "F09": {"R"}, "F08F": {"F"}, "F09F": {"F"}, "F11": {"R"}, "F12": {"R"}, "F13": {"F"},
    "F15": {"R"}, "F16": {"R"}, "F17": {"F"}, "F18": {"R"}, "F20": {"R", "F"}, "F21": {"R", "F"}, "F22": {"F"},
    "F23": {"R"}, "F24": {"R", "F"}, "F25": {"R", "F"}, "F27": {"R"}, "F28": {"R"}, "AUD": {"R-vs-F"},
    "S01": {"hours"}, "S02": {"hours"}, "S03": {"hours"}, "S05": {"days"}, "S06": {"hours"}, "S07": {"hours"},
    "S09": {"hours"}, "S10": {"days"}, "S11": {"days"}, "S12": {"days"}, "O01": {"days"}, "O09": {"any"},
}

#: Result per test in Appendix B.3 (p / f / partly / weak / info); everything else passes or was not run.
B3_RESULT = {
    "S06": "fail", "S07": "fail", "G08": "fail", "G10": "fail", "G12": "fail", "G14": "fail", "E01": "fail",
    "E09": "fail", "N06": "partial", "N07": "partial", "F07": "partial", "S12": "partial", "S13": "partial",
    "E10": "partial", "G20": "weak", "G17": "info",
    **{i: "pass" for i in ("N02 N03 N04 N05 N09 N10 N11 F01 F02 F03 F04 F05 F06 F11 F12 F15 F16 F20 F21 F24 F25 F27 "
                           "F28 S01 S02 S03 S05 S10 S14 O01 O02 O03 O04 O05 O06 O07 O08 G01 G02 G03 G04 G05 G06 G09 "
                           "G11 G13 G16 G18 G19 G21 G22 G31").split()},
    **{i: "n/r" for i in ("N01 N08 N12 N13 C01 C02 C03 F13 F17 F22 F23 AUD G30 E02 E03 E04 E05 E07 E08 E11 E12 E13 "
                          "E14 E15 E16").split()},
}

#: Measured values of Appendix B.3 / B.4 (RUN-V) for selected rows: key -> value.
B3_VALUES = {
    "N02/human/days/max_state_deviation": 5.7e-13, "N02/mouse/days/max_state_deviation": 6.5e-12,
    "N03/human/days/dt_dx7_vs_explicit_y": 0.048, "N03/human/days/dt_dx11_vs_explicit_y": 0.084,
    "N03/human/days/dt_dx11_explicit_store_y": 2.14,
    "N10/mouse/F/gKATP_ADP600_pS": 113.7, "N10/mouse/F/gKATP_ADP1000_pS": 261.4,
    "F01/mouse/F/V_mean_3mM_mV": -64.0, "F02/mouse/R/threshold_mM": 6.35, "F02/mouse/F/threshold_mM": 6.0,
    "F03/human/R/threshold_mM": 3.90, "F03/human/R/threshold_below_mouse_mM": 2.45,
    "F04/mouse/R/PF_7mM": 0.129, "F04/mouse/R/PF_8mM": 0.271, "F04/mouse/R/PF_11mM": 0.628,
    "F04/mouse/F/PF_7mM": 0.223, "F04/mouse/F/PF_11mM": 0.298,
    "F05/mouse/R/PF_25mM": 0.989, "F05/mouse/F/PF_25mM": 0.333, "F06/mouse/F/period_slow_s": 238,
    "F07/mouse/F/spike_peak_mV": -20.9, "F08/mouse/R/gKATP_0mM_nS": 3.93,
    "F09/mouse/R/gKATP_threshold_over_max": 0.113, "F08F/mouse/F/gKATP_0mM_nS": 0.21,
    "F09F/mouse/F/gKATP_threshold_over_max": 0.93,
    "F11/human/R/Ca_3mM_uM": 0.061, "F11/mouse/R/Ca_3mM_uM": 0.060,
    "F12/human/R/CaER_11mM_uM": 418, "F12/mouse/R/CaER_11mM_uM": 320,
    "F15/mouse/R/GF_EC50_mM": 12.16, "F15/mouse/R/GF_hill_n": 4.85, "F15/mouse/R/GF_16p7_over_3mM": 70.8,
    "F16/human/R/GF_EC50_mM": 8.48, "F16/human/R/GF_hill_n": 4.96, "F16/human/R/GF_max_over_mouse": 0.33,
    "F20/human/R/secretion_over_basal": 0.97, "F20/mouse/R/secretion_over_basal": 1.005,
    "F21/mouse/R/PF_3mM_drug": 0.34, "F21/human/R/PF_3mM_drug": 0.55,
    "F21/mouse/R/secretion_over_basal": 3.6, "F21/human/R/secretion_over_basal": 5.5,
    "F24/human/R/CaER_over_control": 0.021, "F25/mouse/R/secretion_over_control": 0.054,
    "F27/mouse/R/incretin_fold_11mM": 1.663, "F27/human/R/incretin_fold_11mM": 1.711,
    "S02/human/hours/t50_eIF2aP_h": 0.86, "S02/human/hours/t50_CHOP_h": 6.2, "S02/human/hours/hazard_fold_24h": 37,
    "S03/human/hours/max_marker_rel_dev_24h": 0.09, "S06/human/hours/dead_pct_96h_5p5mM": 0.052,
    "S06/human/hours/dead_ratio_25_over_5p5mM": 6.7, "S07/human/hours/hazard_fold_48h": 1.5,
    "S10/human/days/rho_per_day": 1.3e-4, "S12/human/days/deficit_pct_3y": 46, "S12/human/days/deficit_pct_5y": 77,
    "S13/human/days/hazard_fold_1y": 4.6, "S13/human/days/hazard_fold_3y": 8.7, "S14/human/days/replication_fold_max": 1.62,
    "O01/human/days/G_fast_mM": 5.00, "O01/human/days/I_fast_uU_ml": 6.79, "O01/human/days/HOMA_IR": 1.51,
    "O01/human/days/HOMA_B_pct": 91, "O02/human/days/dlnI_dlnS": 0.945, "O03/human/days/M7": 2.23,
    "O03/human/days/M11": 2.23, "O04/human/days/dG_fast_1y_mM": 0.30, "O05/mouse/days/t_dx7_px90_weeks": 0.9,
    "G01/human/days/G_fast_1y_mM": 6.82, "G02/mouse/days/G_fast_rel_change_pct": 27,
    "G03/human/days/G_fast_1y_mM": 13.0, "G04/human/days/G_fast_1y_mM": 3.15,
    "G05/human/days/G_fast_1y_strong_mM": 10.75, "G06/human/days/G_fast_1y_mM": 4.76,
    "G08/human/days/G_fast_1y_mM": 4.69, "G09/mouse/days/t_dx7_d": 39, "G09/mouse/days/CHOP_fold": 10.6,
    "G09/mouse/days/B_12wk": 0.18, "G11/human/days/t_dx7_y": 0.32, "G12/mouse/days/t_dx7_weeks": 9.8,
    "G13/human/days/t_dx7_y": 14.45, "G14/human/days/G_fast_1y_mM": 6.38, "G17/human/days/dM11": 0.13,
    "G22/human/days/M11_rep_x0p5": 1.11,
}


@pytest.fixture(scope="module")
def targets():
    return load_targets()


@pytest.fixture(scope="module")
def interactions():
    return load_interactions()


@pytest.fixture(scope="module")
def catalog():
    """The gene catalog of build unit U5. It must load: a broken catalog fails the tests that need it instead of
    skipping them."""
    from betacell.genes.catalog import load_catalog

    return load_catalog()


@pytest.fixture(scope="module")
def sb():
    """Human scoreboard with an empty protocol registry: every row 'not implemented'."""
    return run_validation("human", protocols=ProtocolRegistry())


def calibration_call():
    """A function that lives in a module named like calibration code: ``call(fn, *args)`` runs ``fn`` with a
    ``betacell.calibration`` frame on the stack (what ``calibration/fit.py`` will look like to the guard)."""
    mod = types.ModuleType("betacell.calibration._guard_probe")
    exec(compile("def call(fn, *args, **kwargs):\n    return fn(*args, **kwargs)\n", "<calibration probe>", "exec"),
         mod.__dict__)
    return mod.call


MINIMAL = """
schema: 1
quarantine_scopes:
  - {id: mod_a, label: "module a", modules: [mod_a], whole_module: true, tests: [G01], note: "n"}
targets:
  - id: F01
    title: t
    layer: fast
    spec: "9.2"
    profile: both
    model: R
    tier: soft
    split: cal
    protocol: p
    provenance: {tag: ASSUMED, ref: r}
    status: {result: pass, run: RUN-V, source: "B.3"}
    checks:
      - {metric: a, lo: 1, hi: 2, units: mM, ref: {human: 1.5, mouse: 3}}
      - {metric: b, gt: "1e-4", units: "1"}
  - id: G01
    title: t
    layer: gene
    spec: "9.4"
    profile: mouse
    model: days
    tier: hard-q
    split: hold
    quarantine: [mod_a]
    protocol: p
    provenance: "SNIPPET: digest"
    status: {result: fail, run: RUN-V, source: "B.3"}
    checks:
      - {metric: t, lo: 2, hi: 6, units: weeks, ref: 9.8}
"""


def edited(old: str, new: str) -> str:
    assert old in MINIMAL
    return MINIMAL.replace(old, new)


# ---------------------------------------------------------------------------------------------------------------------
# targets.yaml: every row of SPEC 9.1-9.5
# ---------------------------------------------------------------------------------------------------------------------
class TestTargetsData:
    def test_every_test_of_section_9_is_entered(self, targets):
        assert list(targets.ids) == ALL_IDS
        assert len(ALL_IDS) == 102 and len(set(ALL_IDS)) == 102
        assert (len(IDS_91), len(IDS_92), len(IDS_93), len(IDS_94), len(IDS_95)) == (16, 27, 21, 23, 15)
        assert "E06" not in targets and "G15" not in targets          # absent from the SPEC tables
        assert len(targets) == 316
        assert {targets.test(i).spec for i in IDS_93} == {"9.3"}

    def test_rows_are_complete(self, targets):
        keys = [t.key for t in targets]
        assert len(set(keys)) == len(keys)
        for t in targets:
            assert t.tier in reg.TIERS and t.split in reg.SPLITS and t.layer in reg.LAYERS
            assert t.profile in reg.TARGET_PROFILES and t.model in reg.MODELS
            assert isinstance(t.provenance.tag, Tag) and t.provenance.ref
            assert t.units and t.protocol and t.title
            assert t.has_range or t.tier == "info"
            assert t.ref_status in reg.REF_STATUSES and t.ref_run in {tag.value for tag in Tag}
            if t.ref is not None and t.has_range:
                assert t.check(t.ref) is (t.ref_status == "pass")
            assert (t.ref_status == "info") == (t.ref is not None and not t.has_range)

    def test_splits_follow_the_spec_tables(self, targets):
        split_of = {i: targets.test(i).split for i in targets.ids}
        assert {i for i, s in split_of.items() if s == "calibration"} == set(CAL)
        assert {i for i, s in split_of.items() if s == "none"} == set(NO_SPLIT)
        assert {i for i, s in split_of.items() if s == "holdout"} == set(HOLD) | set(IDS_95)
        for t in targets:
            assert t.split == split_of[t.id]

    def test_b1_item_14_rows_moved_to_calibration(self, targets):
        moved = {i for i in targets.ids if targets.test(i).was_split}
        assert moved == MOVED_TO_CAL
        for i in moved:
            assert targets.test(i).was_split == "holdout" and targets.test(i).split == "calibration"
            assert targets.test(i).calibrates                # they name the constants they were used to set

    def test_tiers_profiles_models_follow_the_spec_tables(self, targets):
        assert set(TIERS) == set(ALL_IDS)
        for i in ALL_IDS:
            rows = targets.rows(i)
            assert {t.tier for t in rows} == TIERS[i], i
        for i, profiles in PROFILES_OF.items():
            assert {t.profile for t in targets.rows(i)} == profiles, i
        for i, models in MODELS_OF.items():
            assert {t.model for t in targets.rows(i)} == models, i
        assert {t.layer for t in targets if t.id.startswith("N")} == {"numerics"}
        assert {t.layer for t in targets if t.id.startswith("C")} == {"control"}
        assert {t.layer for t in targets if t.id.startswith("E")} == {"interaction"}
        # mixed-tier rows
        assert targets.get("F04/mouse/R/PF_increasing_7_9_11_15").tier == "hard"
        assert targets.get("F04/mouse/R/PF_11mM").tier == "soft"
        assert targets.get("F15/mouse/R/GF_hill_n").tier == "soft"
        assert targets.get("F15/mouse/R/GF_EC50_mM").tier == "hard"

    def test_expected_failures_are_the_tier_f_misses(self, targets):
        assert {t.key for t in targets if t.expected_fail} == {
            "F05/mouse/F/PF_25mM", "F08F/mouse/F/gKATP_0mM_nS", "F09F/mouse/F/gKATP_threshold_over_max"}
        assert all(t.tier == "info" and t.ref_status == "fail" for t in targets if t.expected_fail)

    def test_redefined_f02_and_n03_tolerances(self, targets):
        f02 = targets.test("F02")
        assert "every higher" in f02.protocol                 # B.1 item 12: not "the lowest glucose with PF > 0.05"
        r, f = targets.get("F02/mouse/R/threshold_mM"), targets.get("F02/mouse/F/threshold_mM")
        assert (r.lo, r.hi, f.lo, f.hi) == (5.0, 8.0, 5.0, 8.0) and r.ref_status == f.ref_status == "pass"
        dx7, dx11 = targets.get("N03/human/days/dt_dx7_vs_explicit_y"), targets.get("N03/human/days/dt_dx11_vs_explicit_y")
        assert dx7.hi == 0.06 and dx11.hi == 0.10             # B.1 item 13
        store = targets.get("N03/human/days/dt_dx11_explicit_store_y")
        assert store.lo == 0.10 and store.lo_open and store.check(2.14) and not store.check(0.084)

    def test_recorded_results_are_appendix_b3(self, targets):
        for i, result in B3_RESULT.items():
            assert targets.test(i).status.result == result, i
        # tests that B.3 does not list keep the status of section 9 with its own source
        assert targets.test("F18").status.source == "4.1" and targets.test("S11").status.run == "DERIVED"
        assert targets.test("F08F").status.run == "RUN-P" and targets.test("F09F").status.result == "fail"
        for i in ("S09", "G07", "O09"):
            assert targets.test(i).status.result == "n/r" and targets.test(i).status.source != "B.3"
        for i in targets.ids:
            status = targets.test(i).status
            assert status.result in reg.RESULTS and status.run in {tag.value for tag in Tag} and status.source
            row_status = {t.ref_status for t in targets.rows(i)}
            if status.result == "n/r":
                assert row_status == {"n/r"}, i
            if status.result == "fail":
                assert "fail" in row_status, i
            if status.result == "pass":
                assert "pass" in row_status, i
                assert not any(t.ref_status == "fail" and t.is_hard for t in targets.rows(i)), i

    def test_recorded_values_are_appendix_b(self, targets):
        for key, value in B3_VALUES.items():
            assert targets.get(key).ref == pytest.approx(value, rel=1e-12), key

    def test_no_hard_row_fails_at_the_defaults(self, targets):
        """B.3: every failure at the defaults is soft, info or hard-q (quarantine), none blocks screens."""
        failing = {t.key for t in targets if t.ref_status == "fail"}
        assert not {k for k in failing if targets.get(k).tier == "hard"}
        assert {targets.get(k).id for k in failing if targets.get(k).tier == "hard-q"} == {"G08", "G10", "G12", "E01", "E09"}
        assert {targets.get(k).id for k in failing if targets.get(k).tier == "soft"} == {"F04", "S06", "S07", "S12", "S13", "G14"}

    def test_hard_q_rows_and_quarantine_scopes(self, targets):
        hard_q = {t.id for t in targets if t.tier == "hard-q"}
        assert hard_q == {"G08", "G09", "G10", "G12", "E01", "E09"}
        assert all(t.quarantine for t in targets if t.tier == "hard-q")
        assert not any(t.quarantine for t in targets if t.tier != "hard-q")
        scopes = targets.scopes
        assert set(scopes) == {"perk_arm", "ins_misfold_x_chop_mouse", "katp_lof_human_severity", "er_upr", "insulin_gene"}
        assert scopes["perk_arm"].tests == ("G12", "E09") and scopes["perk_arm"].genes == ("EIF2AK3", "EIF2S1", "EIF2B1", "PPP1R15B")
        assert scopes["ins_misfold_x_chop_mouse"].combination and scopes["ins_misfold_x_chop_mouse"].profiles == ("mouse",)
        assert scopes["katp_lof_human_severity"].profiles == ("human",) and scopes["katp_lof_human_severity"].tests == ("G08",)
        assert scopes["er_upr"].whole_module and targets.test("G09").quarantine == ("er_upr", "insulin_gene")

    def test_labels_of_9_6(self, targets):
        labels = {lab.id: lab for lab in targets.labels}
        assert labels["hnf1a_course"].kind == "direction_only" and labels["hnf1a_course"].until_pass == ("G14",)
        assert labels["ins_misfold_timing_human"].alleles == ("INS_misfold",)
        assert labels["wfs1_leak"].kind == "calibrated_severity" and labels["wfs1_leak"].tests == ("G13",)

    def test_scenarios_drugs_and_parameters_exist(self, targets, reg_human):
        env = load_environments()
        for i in targets.ids:
            info = targets.test(i)
            for name in filter(None, (s.strip() for s in info.scenario.split(","))):
                assert name in env["scenario"], (i, name)
            for name in filter(None, (s.strip() for s in info.drug.split(","))):
                assert name in env["drug"], (i, name)
        handles = set(reg_human.gene_handles())
        for scope in targets.scopes.values():
            assert set(scope.handles) <= handles, scope.id
        for i in IDS_91:
            assert targets.test(i).owner and targets.test(i).pytest.startswith("tests/")

    def test_sha_and_frame(self, targets):
        raw = data_path("validation", "targets.yaml").read_bytes()
        assert targets.sha256 == hashlib.sha256(raw).hexdigest()
        frame = targets.to_frame()
        assert isinstance(frame, pd.DataFrame) and len(frame) == len(targets)
        assert {"id", "metric", "profile", "tier", "split", "lo", "hi", "units", "provenance", "ref_status"} <= set(frame)
        assert frame["provenance"].str.len().min() > 0

    def test_select(self, targets):
        human = targets.select(profile="human")
        assert {t.profile for t in human} == {"human", "any"} and "F02" not in human and "N01" in human
        assert len(human) + len(targets.select(profile="mouse")) - len(targets.select(profile="any")) == len(targets)
        hard = targets.select(tiers=("hard",))
        assert {t.tier for t in hard} == {"hard", "hard-q"}
        assert {t.split for t in targets.select(split=("hold",))} == {"holdout"}
        assert targets.select(ids=["O01"]).ids == ("O01",) and len(targets.select(ids="O01")) == 4
        assert {t.model for t in targets.select(models=("F",))} == {"F"}
        with pytest.raises(TargetsError):
            targets.select(tiers=("mandatory",))
        with pytest.raises(TargetsError):
            targets.select(profile="rat")
        with pytest.raises(KeyError):
            targets.rows("Z99")
        with pytest.raises(KeyError):
            targets.get("O01/human/days/nothing")

    def test_passing_tests_recorded(self, targets):
        human, mouse = targets.passing_tests("human"), targets.passing_tests("mouse")
        assert {"O01", "O02", "O03", "S05", "S10", "F03", "F11", "F16", "G01", "G05", "G13", "G18"} <= human
        assert {"F02", "F15", "G09", "G18"} <= mouse
        assert not {"G08", "G12", "G14", "S06", "S07", "G30", "F02"} & human
        assert not {"G10", "G12", "E09", "E01", "O01"} & mouse


class TestCatalogCrossCheck:
    """Allele ids used by the validation data must exist in the gene catalog (build unit U5)."""

    def test_alleles_exist(self, catalog, targets, interactions):
        used = {a for s in targets.scopes.values() for a in s.alleles}
        used |= {a for lab in targets.labels for a in lab.alleles}
        used |= {a for inter in interactions for a in inter.allele_ids}
        assert used <= set(catalog.alleles), sorted(used - set(catalog.alleles))
        genes = {g for s in targets.scopes.values() for g in s.genes}
        assert genes <= set(catalog.genes)
        modules = {m for s in targets.scopes.values() for m in s.modules}
        assert modules <= {g.module for g in catalog.genes.values()}

    def test_genotype_strings_parse(self, catalog, targets):
        import betacell.genes.genotype as genotype_mod
        n = 0
        for i in IDS_94:
            for text in filter(None, (s.strip() for s in targets.test(i).genotype.split(";"))):
                genotype = genotype_mod.parse_genotype(text)
                assert genotype.id == text, (i, text)        # canonical form (genes sorted)
                catalog.check_genotype(genotype)
                n += 1
        assert n >= 20

    def test_quarantined_alleles_at_the_defaults(self, catalog):
        human = quarantined_alleles(run_validation("human", protocols=ProtocolRegistry()), catalog)
        assert set(human) == {"perk_arm", "katp_lof_human_severity"}
        assert set(human["katp_lof_human_severity"]) == {"KCNJ11_lof", "ABCC8_lof"}
        assert {"EIF2AK3_lof", "EIF2S1_S51A", "EIF2B1_dn", "PPP1R15B_lof"} <= set(human["perk_arm"])
        assert not {"DDIT3_null", "WFS1_lof", "KCNJ11_gof_mild"} & {a for v in human.values() for a in v}


# ---------------------------------------------------------------------------------------------------------------------
# schema validation
# ---------------------------------------------------------------------------------------------------------------------
class TestTargetsSchema:
    def test_minimal_file_parses(self):
        ts = parse_targets(MINIMAL)
        assert ts.ids == ("F01", "G01") and len(ts) == 5
        a_h, a_m = ts.get("F01/human/R/a"), ts.get("F01/mouse/R/a")
        assert (a_h.ref, a_h.ref_status, a_m.ref, a_m.ref_status) == (1.5, "pass", 3.0, "fail")
        b = ts.get("F01/human/R/b")
        assert b.lo == 1e-4 and b.lo_open and b.hi is None and b.ref_status == "n/r"      # numeric string accepted
        g = ts.get("G01/mouse/days/t")
        assert g.split == "holdout" and g.quarantine == ("mod_a",) and g.provenance.tag is Tag.SNIPPET
        assert g.ref_run == "RUN-V" and ts.test("G01").status.result == "fail"
        assert ts.sha256 == hashlib.sha256(MINIMAL.encode()).hexdigest()

    @pytest.mark.parametrize("old, new, message", [
        ("    provenance: {tag: ASSUMED, ref: r}\n", "", "missing"),
        ("{tag: ASSUMED, ref: r}", "{tag: GUESSED, ref: r}", "unknown provenance tag"),
        ("{tag: ASSUMED, ref: r}", "{ref: r}", "without a tag"),
        ("    title: t\n    layer: fast", "    title: t\n    colour: red\n    layer: fast", "unknown keys"),
        ("tier: soft", "tier: mandatory", "tier must be"),
        ("split: cal", "split: test", "split must be"),
        ("layer: fast", "layer: liver", "layer must be"),
        ("profile: both", "profile: rat", "profile must be"),
        ("model: R", "model: Q", "model must be"),
        ("id: F01", "id: fast-1", "test ids look like"),
        ("id: F01", "id: G01", "duplicate test id"),
        ("{metric: a, lo: 1, hi: 2,", "{metric: a, lo: 3, hi: 2,", "empty pass range"),
        ("{metric: a, lo: 1, hi: 2,", "{metric: a, lo: 1, ge: 1, hi: 2,", "at most one lower"),
        ("{metric: a, lo: 1, hi: 2,", "{metric: a, lo: one, hi: 2,", "not a number"),
        ("{metric: b, gt: \"1e-4\", units: \"1\"}", "{metric: b, units: \"1\"}", "only info rows"),
        ("{metric: b, gt: \"1e-4\", units: \"1\"}", "{metric: b, lo: 0, hi: 1, units: bool}", "bool row"),
        ("{metric: b, gt: \"1e-4\", units: \"1\"}", "{metric: b, gt: 0}", "missing"),
        ("{metric: b, gt: \"1e-4\", units: \"1\"}", "{metric: a, gt: 0, units: mM}", "duplicate rows"),
        ("{metric: b, gt: \"1e-4\", units: \"1\"}", "{metric: \"b c\", gt: 0, units: mM}", "identifier"),
        ("ref: {human: 1.5, mouse: 3}", "ref: {human: 1.5, rat: 3}", "unknown keys"),
        ("ref: {human: 1.5, mouse: 3}", "ref: 1.5, ref_status: fail", "ref_status says fail"),
        ("ref: {human: 1.5, mouse: 3}", "ref: 1.5, ref_status: maybe", "ref_status must be"),
        ("    quarantine: [mod_a]\n", "", "hard-q row needs"),
        ("quarantine: [mod_a]", "quarantine: [mod_b]", "unknown quarantine scope"),
        ("tests: [G01]", "tests: [F01]", "does not quarantine it"),
        ("whole_module: true, ", "", "partial scope needs"),
        ("status: {result: fail,", "status: {result: bad,", "result must be"),
        ("status: {result: fail, run: RUN-V,", "status: {result: fail, run: RUN-X,", "unknown provenance tag"),
        ("schema: 1", "schema: 2", "unsupported schema"),
        ("    split: cal\n", "    split: cal\n    was_split: cal\n", "was_split"),
        ("    checks:\n      - {metric: t,", "    checks: []\n    notes:\n      - {metric: t,", "non-empty list"),
    ])
    def test_violations_raise(self, old, new, message):
        with pytest.raises(TargetsError, match=message):
            parse_targets(edited(old, new))

    def test_non_hard_q_test_may_not_quarantine(self):
        text = edited("    tier: soft\n    split: cal\n", "    tier: soft\n    split: cal\n    quarantine: [mod_a]\n")
        with pytest.raises(TargetsError, match="no row is hard-q|does not list it"):
            parse_targets(text)

    def test_invalid_yaml_and_top_level(self):
        with pytest.raises(TargetsError, match="invalid YAML"):
            parse_targets("schema: [1")
        with pytest.raises(TargetsError, match="missing"):
            parse_targets("schema: 1")
        with pytest.raises(TargetsError, match="unknown keys"):
            parse_targets("schema: 1\ntargets: []\nextra: 1")

    def test_info_row_without_range_and_was_split(self):
        text = edited("    tier: soft\n    split: cal\n", "    tier: info\n    split: cal\n    was_split: hold\n")
        text = text.replace('{metric: b, gt: "1e-4", units: "1"}', "{metric: b, units: y, ref: 9.5}")
        ts = parse_targets(text)
        row = ts.get("F01/human/R/b")
        assert not row.has_range and row.range_text == "-" and row.check(9.5) is None and row.ref_status == "info"
        assert ts.test("F01").was_split == "holdout"

    def test_target_check_and_range_text(self, targets):
        closed = targets.get("F02/mouse/R/threshold_mM")
        assert closed.check(5.0) and closed.check(8.0) and not closed.check(8.0001) and not closed.check(4.99)
        assert closed.range_text == "[5, 8]"
        strict = targets.get("F05/mouse/R/PF_25mM")                    # PF > 0.95
        assert strict.check(0.9501) and not strict.check(0.95) and strict.check(1.0) and strict.range_text == "(0.95, 1]"
        upper = targets.get("F20/human/R/secretion_over_basal")        # <= basal + 20%
        assert upper.check(1.2) and not upper.check(1.21)
        lt = targets.get("G02/mouse/days/dM7")
        assert lt.range_text == "< 0" and lt.check(-0.01) and not lt.check(0.0)
        ge = targets.get("F15/mouse/R/GF_16p7_over_3mM")
        assert ge.range_text == ">= 8" and ge.check(8) and not ge.check(7.99)
        flag = targets.get("G04/human/days/hypo")
        assert flag.range_text == "true" and flag.check(True) and flag.check(False) is False
        zero = targets.get("C01/any/software/sham_max_abs_eps_M")
        assert zero.range_text == "= 0" and zero.check(0.0) and not zero.check(1e-12)
        assert closed.check(None) is None and closed.check(float("nan")) is None and closed.check(float("inf")) is None
        assert targets.get("G13/mouse/days/dx7_occurs").range_text == "false"
        assert closed.is_hard and not targets.get("F04/mouse/R/PF_7mM").is_hard
        assert closed.applies("mouse") and not closed.applies("human") and zero.applies("human")


# ---------------------------------------------------------------------------------------------------------------------
# interactions.yaml
# ---------------------------------------------------------------------------------------------------------------------
class TestInteractions:
    def test_e01_to_e16(self, interactions, targets):
        assert [i.id for i in interactions] == IDS_95
        for inter in interactions:
            info = targets.test(inter.id)
            assert info.interaction == inter.id and info.layer == "interaction"
            assert {t.profile for t in targets.rows(inter.id)} == {inter.profile}
            metrics = {t.metric for t in targets.rows(inter.id)}
            assert set(inter.score_metrics) <= metrics, inter.id
            assert (inter.sign is None) == (not inter.score_metrics)
            assert isinstance(inter.provenance.tag, Tag) and inter.relation in reg.RELATIONS
        assert {i.id for i in interactions if i.profile == "mouse"} == {"E01", "E09"}
        assert [i.id for i in load_interactions(profile="mouse")] == ["E01", "E09"]
        with pytest.raises(TargetsError):
            load_interactions(profile="rat")

    def test_expected_signs(self, interactions):
        sign = {i.id: i.sign for i in interactions}
        assert sign == {"E01": 1, "E02": 1, "E03": 1, "E04": -1, "E05": 1, "E07": None, "E08": 1, "E09": -1,
                        "E10": 1, "E11": -1, "E12": -1, "E13": -1, "E14": -1, "E15": -1, "E16": None}
        by_id = {i.id: i for i in interactions}
        assert by_id["E01"].same_as == "G10" and by_id["E01"].relation == "suppression"
        assert by_id["E15"].phenotype == "M_imm" and by_id["E16"].relation == "synthetic_at_environment"
        assert by_id["E16"].provenance.tag is Tag.ASSUMED
        assert all(i.provenance.tag is Tag.SNIPPET for i in interactions if i.id != "E16")

    def test_partners(self, interactions, reg_human):
        by_id = {i.id: i for i in interactions}
        e01 = by_id["E01"]
        assert e01.a.alleles == (("INS_misfold", "het"),) and e01.b.alleles == (("DDIT3_null", "hom"),)
        assert e01.allele_pairs() == (frozenset({"INS_misfold", "DDIT3_null"}),)
        assert by_id["E09"].b.kind == "environment" and by_id["E09"].b.scenario == "M-HFD"
        assert by_id["E09"].allele_pairs() == ()
        assert by_id["E04"].a.kind == "allele" and len(by_id["E04"].a.alleles) == 3 and by_id["E04"].b.kind == "parameter"
        assert by_id["E11"].a.kind == "background" and by_id["E11"].allele_pairs() == ()
        assert set(by_id["E05"].allele_pairs()) == {frozenset({"PDX1_lof", "BCL2L11_null"}), frozenset({"PDX1_lof", "BBC3_null"})}
        env = load_environments()["scenario"]
        for inter in interactions:
            for side in (inter.a, inter.b):
                if side.kind == "environment":
                    assert side.scenario in env
                if side.kind == "parameter":
                    assert side.param in reg_human and side.change

    def test_known_allele_pairs(self):
        mouse, human = known_allele_pairs("mouse"), known_allele_pairs("human")
        assert mouse == {frozenset({"INS_misfold", "DDIT3_null"})}
        assert frozenset({"HNF1A_lof", "HNF4A_lof"}) in human and frozenset({"PTPN2_risk", "BACH2_risk"}) in human
        assert frozenset({"KCNJ11_gof_mild", "GCK_lof"}) in human and frozenset({"IRS2_red", "FOXO1_red"}) in human
        assert known_allele_pairs() == mouse | human and all(len(p) == 2 for p in human)

    @pytest.mark.parametrize("old, new, message", [
        ("provenance: {tag: SNIPPET, ref: r}", "notes: n", "missing"),
        ("relation: synergy", "relation: friendship", "relation must be"),
        ("sign: -1", "sign: 0", "sign must be"),
        ("    score_metrics: [eps_M]\n", "", "go together"),
        ("zygosity: het", "zygosity: both", "zygosity must be"),
        ("b: {environment: DEM}", "b: {environment: DEM, allele: X}", "exactly one of"),
        ("id: E01", "id: X1", "look like E01"),
        ("profile: human", "profile: rat", "profile must be"),
        ("a: {allele: A_lof, zygosity: het}", "a: {any_of: [{allele: A_lof, zygosity: het}]}", "needs a label"),
    ])
    def test_schema_violations(self, old, new, message):
        text = textwrap.dedent("""
            schema: 1
            interactions:
              - id: E01
                name: n
                profile: human
                a: {allele: A_lof, zygosity: het}
                b: {environment: DEM}
                relation: synergy
                expected: synergy
                statistic: eps_M
                sign: -1
                score_metrics: [eps_M]
                provenance: {tag: SNIPPET, ref: r}
        """)
        assert parse_interactions(text)[0].a.label == "A_lof"
        assert old in text
        with pytest.raises(TargetsError, match=message):
            parse_interactions(text.replace(old, new))


# ---------------------------------------------------------------------------------------------------------------------
# split guard: calibration code may not read hold-out rows
# ---------------------------------------------------------------------------------------------------------------------
class TestSplitGuard:
    def test_calibration_view_holds_calibration_rows_only(self, targets):
        view = calibration_targets()
        assert view.purpose == "calibration" and {t.split for t in view} == {"calibration"}
        assert set(view.ids) == set(CAL)
        assert view.withheld == frozenset(set(ALL_IDS) - set(CAL))
        assert len(view) == sum(1 for t in targets if t.split == "calibration")
        assert set(calibration_targets("mouse").ids) == {i for i in CAL if any(t.applies("mouse") for t in targets.rows(i))}
        assert {t.tier for t in calibration_targets(tiers=("hard",))} == {"hard", "hard-q"}

    @pytest.mark.parametrize("test_id", ["G08", "F24", "S12", "E09", "O04", "G31", "N02"])
    def test_calibration_view_refuses_other_rows(self, test_id):
        view = calibration_targets()
        assert test_id not in view
        with pytest.raises(HoldoutAccessError, match="not in the calibration split"):
            view.rows(test_id)
        with pytest.raises(HoldoutAccessError):
            view[test_id]
        with pytest.raises(HoldoutAccessError):
            view.test(test_id)
        with pytest.raises(HoldoutAccessError):
            view.get(f"{test_id}/human/days/x")
        with pytest.raises(HoldoutAccessError):
            view.select(ids=[test_id])

    def test_calibration_view_refuses_holdout_split(self):
        view = calibration_targets()
        for split in (("holdout",), ("calibration", "holdout"), ("none",), "hold"):
            with pytest.raises(HoldoutAccessError):
                view.select(split=split)
            with pytest.raises(HoldoutAccessError):
                load_targets(split=split, purpose="calibration")
        assert len(view.select(split=("calibration",))) == len(view)
        assert view.select(profile="human").purpose == "calibration"         # the view survives filtering
        with pytest.raises(HoldoutAccessError):
            view.select(profile="human").rows("G08")
        with pytest.raises(KeyError):
            view.rows("Z99")                                                  # unknown id, not a withheld one

    def test_moved_rows_are_calibration_input(self):
        view = calibration_targets()
        for test_id in MOVED_TO_CAL:
            assert view.rows(test_id)

    def test_code_in_betacell_calibration_gets_the_view(self, targets):
        call = calibration_call()
        assert reg.calibration_caller() is None
        assert call(reg.calibration_caller) == "betacell.calibration._guard_probe"
        got = call(load_targets)
        assert got.purpose == "calibration" and {t.split for t in got} == {"calibration"}
        assert call(load_targets, profile="human", split=("calibration",)).purpose == "calibration"
        with pytest.raises(HoldoutAccessError):
            call(got.rows, "G10")
        assert load_targets().purpose == "validation" and len(load_targets()) == len(targets)     # others are free

    @pytest.mark.parametrize("split", [("holdout",), ("calibration", "holdout"), ("none",)])
    def test_code_in_betacell_calibration_is_refused_holdout(self, split):
        call = calibration_call()
        with pytest.raises(HoldoutAccessError, match="betacell.calibration._guard_probe"):
            call(load_targets, split=split)

    def test_guard_sees_through_helpers(self):
        """The calibration frame may be anywhere up the stack (calibration -> helper -> loader)."""
        call = calibration_call()

        def helper():
            return load_targets(split=("holdout",))

        with pytest.raises(HoldoutAccessError):
            call(helper)
        assert len(helper()) > 0

    def test_interactions_are_refused_to_calibration(self):
        call = calibration_call()
        with pytest.raises(HoldoutAccessError, match="hold-out evidence"):
            call(load_interactions)
        with pytest.raises(HoldoutAccessError):
            call(known_allele_pairs, "human")

    def test_scoreboard_guard(self):
        call = calibration_call()
        empty = ProtocolRegistry()
        with pytest.raises(HoldoutAccessError, match="calibration-split rows only"):
            call(run_validation, "human", protocols=empty)                    # default split includes hold-out
        with pytest.raises(HoldoutAccessError):
            call(run_validation, "mouse", split=("holdout",), protocols=empty)
        sb = call(run_validation, "human", split=("calibration",), protocols=empty)
        assert {r.target.split for r in sb} <= {"calibration", "none"}
        assert "holdout" not in {r.target.split for r in sb} and len(sb) > 0
        assert "Known interactions" not in call(sb.to_text)                   # no E rows, no read of interactions
        with pytest.raises(HoldoutAccessError):
            run_validation("human", targets=calibration_targets(), protocols=empty)

    def test_unlock_needs_a_reason_and_is_recorded(self):
        call = calibration_call()
        with pytest.raises(ValueError, match="written reason"):
            with holdout_unlocked("  "):
                pass
        reason = "overlay frozen (sha 1234); single hold-out run, SPEC 9.7 step 5"
        with holdout_unlocked(reason):
            assert reg.unlock_reason() == reason
            full = call(load_targets)
            assert full.purpose == "validation" and "G08" in full
            assert len(call(load_interactions)) == 15
            sb = call(run_validation, "human", split=("holdout",), protocols=ProtocolRegistry())
            assert sb.meta["holdout_unlock"] == reason and reason in sb.to_text()
        assert reg.unlock_reason() is None
        with pytest.raises(HoldoutAccessError):
            call(load_targets, split=("holdout",))                           # locked again
        assert run_validation("human", protocols=ProtocolRegistry()).meta["holdout_unlock"] == ""

    def test_require_calibration(self, targets):
        targets.require_calibration(["F02", "O01", "G12", "F05"])
        with pytest.raises(HoldoutAccessError, match="G08"):
            targets.require_calibration(["F02", "G08"])
        with pytest.raises(HoldoutAccessError):
            targets.require_calibration(["G31"])                             # no split is not calibration either
        with pytest.raises(KeyError):
            targets.require_calibration(["Z99"])
        view = calibration_targets()
        view.require_calibration(["G09"])
        with pytest.raises(HoldoutAccessError):
            view.require_calibration(["S13"])

    def test_no_real_calibration_module_reads_holdout_ids(self, targets):
        """Static check on whatever exists under betacell/calibration: no hold-out test id as a string literal."""
        import ast
        from importlib import resources

        holdout = {i for i in targets.ids if targets.test(i).split == "holdout"}
        for entry in resources.files("betacell").joinpath("calibration").iterdir():
            if not entry.name.endswith(".py"):
                continue
            tree = ast.parse(entry.read_text(encoding="utf-8"))
            literals = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
            assert not literals & holdout, (entry.name, sorted(literals & holdout))


# ---------------------------------------------------------------------------------------------------------------------
# protocol registry
# ---------------------------------------------------------------------------------------------------------------------
class TestProtocolRegistry:
    def test_decorator_registers_and_returns_the_function(self):
        protocols = ProtocolRegistry()

        @protocol("F02", model="R", registry=protocols)
        def threshold(ctx):
            return {"threshold_mM": 6.35}

        assert threshold(None) == {"threshold_mM": 6.35}
        spec = protocols.find("F02", "R", "mouse")
        assert spec.fn is threshold and spec.model == "R" and not spec.slow and spec.profiles == PROFILES
        assert spec.name.endswith("threshold") and "F02" in protocols and "F03" not in protocols
        assert protocols.find("F02", "F", "mouse") is None and len(protocols) == 1 and protocols.ids() == ("F02",)

    def test_exact_model_wins_and_profiles_restrict(self):
        protocols = ProtocolRegistry()
        generic = protocols.register("F02", lambda ctx: {}, profiles=("mouse",))
        tier_f = protocols.register("F02", lambda ctx: {"threshold_mM": 6.0}, model="F", slow=True)
        assert protocols.find("F02", "F") is tier_f and protocols.find("F02", "R") is generic
        assert protocols.find("F02", "R", "human") is None and protocols.find("F02", "R", "any") is generic
        assert tier_f.slow and len(protocols.specs()) == 2

    def test_duplicates_and_bad_arguments(self):
        protocols = ProtocolRegistry()

        def fn(ctx):
            return {}

        protocols.register("O01", fn)
        protocols.register("O01", fn)                            # same function again: no-op (module reload)
        with pytest.raises(ProtocolError, match="already registered"):
            protocols.register("O01", lambda ctx: {})
        for kwargs in ({"model": "Q"}, {"profiles": ("rat",)}, {"profiles": ()}):
            with pytest.raises(ProtocolError):
                protocols.register("O02", fn, **kwargs)
        with pytest.raises(ProtocolError, match="not a test id"):
            protocols.register("o-1", fn)
        with pytest.raises(ProtocolError, match="callable"):
            protocols.register("O02", "not callable")

    def test_unknown_registrations_are_reported(self, targets):
        protocols = ProtocolRegistry()
        protocols.register("F02", lambda ctx: {}, model="hours")
        protocols.register("Z99", lambda ctx: {})
        protocols.register("O01", lambda ctx: {})
        assert set(protocols.unknown(targets)) == {"F02/hours", "Z99"}
        sb = run_validation("human", protocols=protocols, ids=["O09"])
        assert any("Z99" in w for w in sb.warnings) and "Warning:" in sb.to_text()

    def test_default_registry(self, monkeypatch):
        fresh = ProtocolRegistry()
        monkeypatch.setattr(reg, "PROTOCOLS", fresh)

        @protocol("S10", profiles=("human",))
        def turnover(ctx):
            return {}

        assert fresh.find("S10", "days", "human").fn is turnover and isinstance(reg.PROTOCOLS, ProtocolRegistry)

    def test_load_protocol_modules(self, monkeypatch, tmp_path):
        assert set(load_protocol_modules()) <= set(runner.PROTOCOL_MODULES)   # the modules that exist import cleanly
        assert len(runner.PROTOCOL_MODULES) == 4
        monkeypatch.setattr(runner, "PROTOCOL_MODULES", ("betacell.validation.no_such_protocols", "json"))
        assert load_protocol_modules() == ("json",)
        (tmp_path / "broken_protocols_u7.py").write_text("import a_dependency_that_does_not_exist_u7\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.setattr(runner, "PROTOCOL_MODULES", ("broken_protocols_u7",))
        with pytest.raises(ModuleNotFoundError, match="a_dependency_that_does_not_exist_u7"):
            load_protocol_modules()                             # a broken existing module is not silently skipped


# ---------------------------------------------------------------------------------------------------------------------
# scoreboard
# ---------------------------------------------------------------------------------------------------------------------
class TestScoreboardWithoutProtocols:
    """Done-when of U7: the scoreboard prints with protocols 'not implemented'."""

    def test_every_row_is_not_implemented(self, sb, targets):
        assert isinstance(sb, Scoreboard) and sb.profiles == ("human",)
        assert len(sb) == len(targets.select(profile="human")) == 192
        assert sb.counts() == {"not implemented": 192}
        # nothing was judged: no hard failure, but the gate is NOT passed (it used to read passed = True)
        assert sb.hard_failures() == () and sb.gate == "unverified" and not sb.passed and sb.exit_code == 2
        assert len(sb.hard_unverified()) == sum(1 for r in sb if r.target.is_hard) == 105
        assert sb.hard_missing() == ()
        assert [r.target.key for r in sb] == [t.key for t in targets.select(profile="human")]
        assert all(r.value is None and not r.measured for r in sb)

    def test_text(self, sb):
        text = str(sb)
        lines = text.splitlines()
        assert lines[0].startswith("betacell acceptance scoreboard | profile human | model version ")
        assert betacell.MODEL_VERSION in lines[0] and sb.meta["targets_sha256"][:12] in lines[0]
        assert "ASSUMED tolerances" in text and "SNIPPET at best" in text
        assert STANDING_DISCLAIMER.split(".")[0] in text
        assert text.count("not implemented") >= 192
        row = next(line for line in lines if line.startswith("O01") and "G_fast_mM" in line)
        assert row.split() == ["O01", "G_fast_mM", "human", "days", "hard", "cal", "[4.3,", "5.6]", "mM", "-",
                               "not", "implemented", "pass", "5"]
        assert any(line.startswith("G08") and "hard-q" in line and "fail 4.69" in line for line in lines)
        assert any(line.startswith("F20") and " cal* " in line for line in lines)
        assert "* = moved from hold-out to calibration" in text
        assert "Rows: 192 | not implemented 192" in text and "Hard failures: none" in text
        assert "Hard and hard-q rows not judged in this run: 105" in text
        assert "Screen gate (SPEC 9): UNVERIFIED" in text and "explicit override" in text
        assert "perk_arm - PERK arm" in text and "katp_lof_human_severity" in text and "9.8 not in [2, 6]" in text
        assert "ins_misfold_x_chop_mouse" not in text                         # mouse profile only
        assert "direction only: HNF1A_lof" in text and "calibrated severity: WFS1_lof" in text
        assert "sign accuracy 0/0 scored; 11 not measured" in text
        assert repr(sb) == "<Scoreboard human: 192 rows (not implemented: 192)>"
        only = sb.to_text(statuses=("pass",))
        assert "G_fast_mM" not in only and "Rows: 192" in only

    def test_frame_summary_and_manifest(self, sb):
        frame = sb.to_frame()
        assert isinstance(frame, pd.DataFrame) and len(frame) == 192
        assert list(frame.columns[:3]) == ["id", "metric", "title"] and {"value", "status", "ref", "wall_s"} <= set(frame)
        assert set(frame["status"]) == {"not implemented"} and frame["value"].isna().all()
        o01 = frame[(frame["id"] == "O01") & (frame["metric"] == "HOMA_IR")].iloc[0]
        assert (o01["lo"], o01["hi"], o01["ref"], o01["ref_status"], o01["tier"]) == (0.5, 2.5, 1.51, "pass", "hard")
        summary = sb.summary()
        assert list(summary.index) == ["hard", "hard-q", "soft", "info"] and int(summary.to_numpy().sum()) == 192
        record = sb.to_dict()
        assert json.loads(json.dumps(record))["counts"] == {"not implemented": 192}
        assert record["quarantine"] == ["katp_lof_human_severity", "perk_arm"]
        assert record["passed"] is False and record["gate"] == "unverified" and record["hard_failures"] == []
        assert record["n_hard_unverified"] == 105 and record["n_hard_missing"] == 0
        assert record["model_version"] == betacell.MODEL_VERSION and len(record["rows"]) == 192
        assert record["rows"][0]["key"] == "N01/any/software/registry_loads_both_profiles"

    def test_filters(self, targets):
        empty = ProtocolRegistry()
        hard = run_validation("human", tiers=("hard",), protocols=empty)
        assert {r.target.tier for r in hard} == {"hard", "hard-q"}
        cal = run_validation("human", split=("calibration",), protocols=empty)
        assert {r.target.split for r in cal} == {"calibration", "none"}       # rows without a split always shown
        hold = run_validation("human", split=("hold",), tiers=("soft",), protocols=empty)
        assert {r.target.split for r in hold} == {"holdout"} and {r.target.tier for r in hold} == {"soft"}
        assert [r.target.id for r in run_validation("mouse", ids=["G12", "E09"], protocols=empty)] == ["G12", "E09"]
        nothing = run_validation("human", ids=["G12"], protocols=empty)          # G12 is a mouse test
        assert len(nothing) == 0 and "Rows: 0" in str(nothing) and nothing.to_frame().empty
        # an empty or filtered scoreboard has not passed: the hard rows of the profile are missing from it
        assert not nothing.passed and nothing.gate == "unverified" and len(nothing.hard_missing()) == 105
        soft = run_validation("human", tiers=("soft",), protocols=empty)
        assert soft.hard_unverified() == () and len(soft.hard_missing()) == 105 and soft.gate == "unverified"
        assert "left out by the run's filters: 105" in soft.to_text()
        for bad in ({"profile": "rat"}, {"split": ()}, {"split": ("test",)}, {"tiers": ("mandatory",)}):
            kwargs = {"profile": "human", "protocols": empty, **bad}
            with pytest.raises((ValueError, TargetsError)):
                run_validation(**kwargs)

    def test_both_profiles_and_addition(self, sb, targets):
        empty = ProtocolRegistry()
        mouse = run_validation("mouse", protocols=empty)
        both = run_validation("both", protocols=empty)
        assert len(mouse) == 146 and len(both) == len(targets) == 316           # profile-independent rows once
        assert both.profiles == ("human", "mouse") and [r.target.key for r in both] == [t.key for t in targets]
        assert [r.target.key for r in sb + mouse] == [r.target.key for r in both]
        assert quarantine(both) == {"perk_arm", "ins_misfold_x_chop_mouse", "katp_lof_human_severity"}
        assert "profile human+mouse" in str(both)
        other = run_validation("mouse", protocols=empty, targets=parse_targets(MINIMAL))
        with pytest.raises(ValueError, match="different targets files"):
            sb + other
        with pytest.raises(TypeError):
            sb + 1

    def test_public_api(self):
        assert betacell.run_validation is run_validation and betacell.quarantine is quarantine
        default = run_validation.__kwdefaults__
        assert default["tiers"] == ("hard", "soft", "info") and default["split"] == ("calibration", "holdout")


class TestScoreboardWithProtocols:
    @pytest.fixture()
    def protocols(self):
        protocols = ProtocolRegistry()
        seen: list[ProtocolContext] = []
        protocols.seen = seen

        @protocol("O01", registry=protocols)
        def reference(ctx):
            seen.append(ctx)
            return {"G_fast_mM": 5.0, "I_fast_uU_ml": np.float64(6.79), "HOMA_IR": Measurement(1.51, "K = 1"),
                    "HOMA_B_pct": 250.0}                                      # the last one fails (hard)

        @protocol("G04", registry=protocols)
        def gck_gof(ctx):
            return {"G_fast_1y_mM": 3.15, "hypo": True, "insulin_fold": 1.7}  # one metric that is no row

        @protocol("O07", registry=protocols)
        def immune(ctx):
            return {"onset_falls_with_E": np.bool_(True), "t_dx7_E0p2_y": 9.5, "t_dx7_E0p4_y": float("nan"),
                    "t_dx7_E0p8_y": None}

        @protocol("S10", registry=protocols)
        def broken(ctx):
            raise RuntimeError("solver exploded")

        @protocol("O03", registry=protocols)
        def margins(ctx):
            return {"M7": np.array([2.23, 2.17]), "M11": 2.23}                 # a non-scalar value

        @protocol("O02", registry=protocols)
        def not_a_mapping(ctx):
            return 5.17

        @protocol("S05", registry=protocols, slow=True)
        def slow_one(ctx):
            return {"Bp_end": 1.037, "hazard_fold_end": 1.001, "no_event": True}

        @protocol("N11", registry=protocols, profiles=("mouse",))
        def mouse_only(ctx):
            return {"bookkeeping_closure": 2e-15}

        return protocols

    def test_statuses(self, protocols):
        sb = run_validation("human", protocols=protocols, calibrated=False, options={"K": 1})
        status = {r.target.key: r.status for r in sb}
        assert status["O01/human/days/G_fast_mM"] == "pass" and status["O01/human/days/I_fast_uU_ml"] == "pass"
        assert status["O01/human/days/HOMA_B_pct"] == "fail"
        homa = sb.get("O01/human/days/HOMA_IR")
        assert homa.status == "pass" and homa.value == 1.51 and homa.note == "K = 1" and homa.wall_s >= 0
        assert status["G04/human/days/hypo"] == "pass" and sb.get("G04/human/days/hypo").value == 1.0
        assert status["O07/human/days/onset_falls_with_E"] == "pass"
        assert status["O07/human/days/t_dx7_E0p2_y"] == "info" and sb.get("O07/human/days/t_dx7_E0p2_y").value == 9.5
        assert status["O07/human/days/t_dx7_E0p4_y"] == "not measured" == status["O07/human/days/t_dx7_E0p8_y"]
        assert {status[t] for t in status if t.startswith("S10/")} == {"error"}
        assert "RuntimeError: solver exploded" in sb.get("S10/human/days/rho_per_day").note
        assert {status[t] for t in status if t.startswith("O03/")} == {"error"}           # the whole call is void
        assert "must be one number" in sb.get("O03/human/days/M7").note
        assert {status[t] for t in status if t.startswith("O02/")} == {"error"}
        assert "must return a mapping" in sb.get("O02/human/days/dlnI_dlnS").note
        assert {status[t] for t in status if t.startswith("S05/")} == {"not run"}
        assert {status[t] for t in status if t.startswith("N11/")} == {"not implemented"}  # mouse-only protocol
        assert status["G01/human/days/G_fast_1y_mM"] == "not implemented"
        assert any("insulin_fold" in w for w in sb.warnings)
        assert sb.counts()["error"] == 3 + 2 + 2 and sb.counts()["pass"] == 3 + 2 + 1

    def test_context(self, protocols):
        run_validation("human", protocols=protocols, calibrated=False, options={"K": 1}, ids=["O01"])
        (ctx,) = protocols.seen
        assert (ctx.test_id, ctx.profile, ctx.model, ctx.calibrated, ctx.options) == ("O01", "human", "days", False, {"K": 1})
        assert ctx.metrics == ("G_fast_mM", "I_fast_uU_ml", "HOMA_IR", "HOMA_B_pct")
        assert ctx.wants("HOMA_IR") and not ctx.wants("M7") and all(t.id == "O01" for t in ctx.targets)
        p = ctx.params()
        assert isinstance(p, ParamSet) and p.n == 1 and p.profile == "human" and not ctx.registry().calibrated
        assert float(p["org.G_fast_ref"][0, 0]) == 5.0

    def test_hard_failures_block(self, protocols):
        sb = run_validation("human", protocols=protocols)
        failed = {r.target.key for r in sb.hard_failures()}
        assert "O01/human/days/HOMA_B_pct" in failed and "S10/human/days/rho_per_day" in failed   # fail and error
        assert not sb.passed and sb.gate == "fail" and sb.exit_code == 1
        text = sb.to_text()
        assert "Screen gate (SPEC 9): FAIL" in text
        assert "HARD FAILURES (8; they block screens of this profile, SPEC 9):" in text
        assert "O01/human/days/HOMA_B_pct: fail 250 against [60, 200]" in text and "error (RuntimeError" in text
        assert sb.to_dict()["passed"] is False and "O01/human/days/HOMA_B_pct" in sb.to_dict()["hard_failures"]
        assert not any(r.target.key.startswith("O01") for r in sb.hard_unverified())

    def test_gate_distinguishes_pass_fail_and_unverified(self, targets):
        """SPEC 9 / 8.4.1: ``passed`` means every hard and hard-q row was judged and no hard row failed."""
        hard = [t for t in targets.select(profile="human") if t.is_hard]
        assert len(hard) == 105 and {t.tier for t in hard} == {"hard", "hard-q"}
        meta = {"model_version": betacell.MODEL_VERSION, "calibrated": False}
        board = lambda results: Scoreboard(results, profiles=("human",), all_targets=targets, meta=meta)
        everything = board([runner.Result(t, "pass", 1.0) for t in hard])
        assert everything.gate == "pass" and everything.passed and everything.exit_code == 0
        assert everything.hard_unverified() == () and everything.hard_missing() == ()
        assert "Screen gate (SPEC 9): PASS" in everything.to_text() and everything.to_dict()["gate"] == "pass"
        # one hard row not judged, for each way of not being judged
        for status in ("not implemented", "not run", "not measured"):
            one_open = board([runner.Result(t, status if i == 0 else "pass", None if i == 0 else 1.0)
                              for i, t in enumerate(hard)])
            assert one_open.gate == "unverified" and not one_open.passed and one_open.exit_code == 2, status
            assert [r.target.key for r in one_open.hard_unverified()] == [hard[0].key]
        # one hard row left out of the scoreboard altogether
        left_out = board([runner.Result(t, "pass", 1.0) for t in hard[1:]])
        assert left_out.gate == "unverified" and [t.key for t in left_out.hard_missing()] == [hard[0].key]
        # a failing or erroring hard row blocks, whatever else is unjudged; a failing hard-q row does not
        tier_hard = next(i for i, t in enumerate(hard) if t.tier == "hard")
        tier_q = next(i for i, t in enumerate(hard) if t.tier == "hard-q")
        for status in ("fail", "error"):
            failing = board([runner.Result(t, status if i == tier_hard else "pass", 1.0) for i, t in enumerate(hard)])
            assert failing.gate == "fail" and not failing.passed and failing.exit_code == 1
        quarantined = board([runner.Result(t, "fail" if i == tier_q else "pass", 1.0) for i, t in enumerate(hard)])
        assert quarantined.gate == "pass" and quarantined.passed and hard[tier_q].quarantine
        assert set(hard[tier_q].quarantine) <= quarantine(quarantined)
        # soft and info rows never enter the gate
        soft = [runner.Result(t, "fail", 0.0) for t in targets.select(profile="human", tiers=("soft",))]
        assert board([runner.Result(t, "pass", 1.0) for t in hard] + soft).gate == "pass"
        assert runner.GATES == ("pass", "fail", "unverified")

    def test_slow_protocols_run_on_request(self, protocols):
        sb = run_validation("human", protocols=protocols, ids=["S05"], include_slow=True)
        assert [r.status for r in sb] == ["pass", "pass", "pass"] and sb.meta["include_slow"] is True

    def test_model_dispatch_and_expected_failures(self):
        protocols = ProtocolRegistry()
        calls = []

        @protocol("F05", registry=protocols)
        def continuous(ctx):
            calls.append(ctx.model)
            return {"PF_25mM": 0.989 if ctx.model == "R" else 0.333}

        @protocol("F08F", registry=protocols)
        def conductance(ctx):
            return {"gKATP_0mM_nS": 4.0}                                      # a registered failure that passes

        @protocol("F02", model="R", registry=protocols)
        def threshold_r(ctx):
            return {"threshold_mM": 6.35}

        @protocol("F02", model="F", registry=protocols)
        def threshold_f(ctx):
            return {"threshold_mM": 4.0}                                      # the 4 mM window: outside 5-8

        sb = run_validation("mouse", protocols=protocols, ids=["F05", "F08F", "F02"])
        assert calls == ["R", "F"]
        assert sb.get("F05/mouse/R/PF_25mM").status == "pass" and sb.get("F05/mouse/F/PF_25mM").status == "xfail"
        assert sb.get("F08F/mouse/F/gKATP_0mM_nS").status == "xpass"
        assert sb.get("F02/mouse/R/threshold_mM").status == "pass" and sb.get("F02/mouse/F/threshold_mM").status == "fail"
        assert [r.target.key for r in sb.hard_failures()] == ["F02/mouse/F/threshold_mM"]
        assert "x = registered expected failure" in sb.to_text() and "info x" in sb.to_text()
        assert sb.passing_tests() >= {"F05"} and "F02" not in sb.passing_tests()

    def test_passing_tests_mix_measured_and_recorded(self, protocols, targets):
        sb = run_validation("human", protocols=protocols)
        passing = sb.passing_tests()
        assert "G04" in passing and "G01" in passing            # judged now / recorded in B.3
        assert not {"O01", "S10", "G08", "G14"} & passing       # fails now / errors now / recorded failures
        empty = run_validation("human", protocols=ProtocolRegistry())
        assert empty.passing_tests() == targets.passing_tests("human")


# ---------------------------------------------------------------------------------------------------------------------
# quarantine (SPEC 9.6), labels, interaction scoring
# ---------------------------------------------------------------------------------------------------------------------
def fixed(values):
    return lambda ctx: dict(values)


class TestQuarantine:
    def test_defaults_reproduce_spec_9_6(self):
        empty = ProtocolRegistry()
        human, mouse = run_validation("human", protocols=empty), run_validation("mouse", protocols=empty)
        assert quarantine(human) == human.quarantined() == {"perk_arm", "katp_lof_human_severity"}
        assert quarantine(mouse) == {"perk_arm", "ins_misfold_x_chop_mouse"}
        report = {e.scope.id: e for e in quarantine_report(mouse)}
        assert report["perk_arm"].tests == ("G12", "E09") and report["perk_arm"].basis == "recorded"
        assert "G12 t_dx7_weeks: 9.8 not in [2, 6] (recorded, RUN-V)" in report["perk_arm"].reason
        assert report["ins_misfold_x_chop_mouse"].tests == ("G10", "E01")
        assert "er_upr" not in report and "insulin_gene" not in report        # G09 passes at the defaults
        # the quarantine does not depend on which rows the run selected
        assert quarantine(run_validation("human", tiers=("info",), protocols=empty)) == quarantine(human)

    def test_passing_hard_q_tests_lift_the_quarantine(self):
        protocols = ProtocolRegistry()
        protocols.register("G12", fixed({"t_dx7_weeks": 4.0}))
        mouse = run_validation("mouse", protocols=protocols)
        entry = {e.scope.id: e for e in quarantine_report(mouse)}["perk_arm"]
        assert entry.tests == ("E09",) and entry.basis == "recorded"          # G12 passes now, E09 still recorded fail
        protocols.register("E09", fixed({"eps_M": -0.4}))
        mouse = run_validation("mouse", protocols=protocols)
        assert quarantine(mouse) == {"ins_misfold_x_chop_mouse"}
        human = run_validation("human", protocols=protocols)
        assert "perk_arm" in quarantine(human)                 # a human run alone still sees the recorded mouse failure
        assert quarantine(human + mouse) == {"ins_misfold_x_chop_mouse", "katp_lof_human_severity"}

    def test_failing_anchor_quarantines_whole_modules(self):
        protocols = ProtocolRegistry()
        protocols.register("G09", fixed({"t_dx7_d": 80.0, "CHOP_fold": 10.6, "B_12wk": 0.18}))
        sb = run_validation("mouse", protocols=protocols)
        assert {"er_upr", "insulin_gene"} <= quarantine(sb)
        entry = {e.scope.id: e for e in quarantine_report(sb)}["er_upr"]
        assert entry.basis == "measured" and "G09 t_dx7_d: 80 not in [14, 42] (this run)" in entry.reason
        assert sb.hard_failures() == () and sb.gate == "unverified"           # a hard-q failure does not block ...
        assert not sb.passed                                                  # ... but most hard rows were not judged
        assert "er_upr - ER folding and UPR (whole module)" in sb.to_text()

    def test_error_and_missing_values_keep_the_quarantine(self):
        protocols = ProtocolRegistry()

        @protocol("G08", registry=protocols)
        def katp(ctx):
            return {"PF_3mM": 0.5}                                            # fasting glucose not measured

        sb = run_validation("human", protocols=protocols)
        entry = {e.scope.id: e for e in quarantine_report(sb)}["katp_lof_human_severity"]
        assert entry.reasons == ("G08 G_fast_1y_mM: 4.69 not in [0, 3.5) (recorded, RUN-V)",)
        protocols = ProtocolRegistry()
        protocols.register("G08", fixed({"PF_3mM": 0.5, "G_fast_1y_mM": 3.2}))
        assert "katp_lof_human_severity" not in quarantine(run_validation("human", protocols=protocols))

        failing = ProtocolRegistry()

        @protocol("G09", registry=failing)
        def boom(ctx):
            raise ValueError("no trajectory")

        entry = {e.scope.id: e for e in quarantine_report(run_validation("mouse", protocols=failing))}["insulin_gene"]
        assert entry.basis == "measured" and "protocol error" in entry.reason

    def test_unrun_hard_q_row_quarantines(self):
        """A hard-q row that nobody ran is not a pass: 'must pass for its module' (SPEC 9)."""
        text = MINIMAL.replace("units: weeks, ref: 9.8}", "units: weeks}")
        ts = parse_targets(text)
        sb = run_validation("mouse", protocols=ProtocolRegistry(), targets=ts)
        (entry,) = quarantine_report(sb)
        assert entry.scope.id == "mod_a" and entry.reason == "G01 t: not run (a hard-q row must pass)"

    def test_quarantined_alleles_with_a_stub_catalog(self):
        alleles = {
            "EIF2AK3_lof": ("EIF2AK3", "er_upr", ("slow.perk", "init.B0")),
            "EIF2S3_red": ("EIF2S3", "insulin_gene", ("slow.f_ins", "slow.K_att")),   # hit through the handle
            "EIF2B1_other": ("EIF2B1", "er_upr", ("slow.fold",)),                       # hit through the gene
            "KCNJ11_lof": ("KCNJ11", "katp_channels", ("fast.gbar_KATP",)),
            "KCNJ11_gof_mild": ("KCNJ11", "katp_channels", ("fast.f_ATP",)),
            "INS_misfold": ("INS", "insulin_gene", ("slow.m_frac",)),
            "DDIT3_null": ("DDIT3", "er_upr", ("slow.chop",)),
        }
        catalog = types.SimpleNamespace(
            alleles={k: types.SimpleNamespace(params=v[2]) for k, v in alleles.items()},
            gene_of=lambda a: types.SimpleNamespace(gene=alleles[a][0], module=alleles[a][1]))
        empty = ProtocolRegistry()
        human = quarantined_alleles(run_validation("human", protocols=empty), catalog)
        assert human == {"perk_arm": ("EIF2AK3_lof", "EIF2S3_red", "EIF2B1_other"),
                         "katp_lof_human_severity": ("KCNJ11_lof",)}
        mouse = quarantined_alleles(run_validation("mouse", protocols=empty), catalog)
        assert set(mouse) == {"perk_arm"}                       # the combination scope is pair-level, not listed
        protocols = ProtocolRegistry()
        protocols.register("G09", fixed({"t_dx7_d": 80.0}))
        whole = quarantined_alleles(run_validation("mouse", protocols=protocols), catalog)
        assert whole["er_upr"] == ("EIF2AK3_lof", "EIF2B1_other", "DDIT3_null")
        assert whole["insulin_gene"] == ("EIF2S3_red", "INS_misfold")

        table = unvalidated_mechanisms(run_validation("mouse", protocols=empty), catalog)
        assert list(table.columns) == ["scope", "label", "combination", "tests", "basis", "reason", "allele", "gene", "module"]
        perk = table[table["scope"] == "perk_arm"]
        assert list(perk["allele"]) == ["EIF2AK3_lof", "EIF2S3_red", "EIF2B1_other"] and set(perk["tests"]) == {"G12,E09"}
        assert perk["reason"].str.contains("9.8 not in").all() and not perk["combination"].any()
        pair = table[table["scope"] == "ins_misfold_x_chop_mouse"]
        assert list(pair["allele"]) == ["INS_misfold", "DDIT3_null"] and pair["combination"].all()
        bare = unvalidated_mechanisms(run_validation("human", protocols=empty))
        assert list(bare["scope"]) == ["perk_arm", "katp_lof_human_severity"] and set(bare["allele"]) == {""}
        assert list(bare["module"]) == ["er_upr", "katp_channels"]

    def test_labels(self):
        empty = ProtocolRegistry()
        human = {lab.id for lab in active_labels(run_validation("human", protocols=empty))}
        assert human == {"hnf1a_course", "ins_misfold_timing_human", "wfs1_leak", "eif2ak3_start_value"}
        mouse = {lab.id for lab in active_labels(run_validation("mouse", protocols=empty))}
        assert mouse == {"wfs1_leak", "eif2ak3_start_value"}                  # direction-only labels are human
        protocols = ProtocolRegistry()
        protocols.register("G14", fixed({"G_fast_1y_mM": 5.2, "frac_members_onset_10_40y": 0.7,
                                         "sulfonylurea_response_preserved": True}))
        sb = run_validation("human", protocols=protocols)
        assert {lab.id for lab in active_labels(sb)} == {"wfs1_leak", "eif2ak3_start_value"}
        assert "direction only:" not in sb.to_text() and sb.to_dict()["labels"] == ["wfs1_leak", "eif2ak3_start_value"]

    def test_interaction_sign_accuracy(self):
        protocols = ProtocolRegistry()
        protocols.register("E02", fixed({"eps_M_GxE": 0.2}))                             # expected sign
        protocols.register("E12", fixed({"eps_M": 0.1}))                                 # wrong sign
        protocols.register("E05", fixed({"eps_M_bim_0": 0.3}))                           # one of two metrics only
        protocols.register("E10", fixed({"dId_40y_by_GCK_in_GoF": 0.01, "dB_40y_by_GCK_in_GoF": 0.02,
                                         "dM11_by_GCK_in_GoF": 1.03}))
        sb = run_validation("human", protocols=protocols)
        acc = interaction_sign_accuracy(sb)
        assert acc.correct == ("E02", "E10") and acc.wrong == ("E12",) and acc.n_scored == 3
        assert acc.accuracy == pytest.approx(2 / 3) and "E05" in acc.unscored and acc.unmapped == ()
        assert not {"E07", "E16", "E01", "E09"} & set(acc.correct + acc.wrong + acc.unscored + acc.quarantined)
        assert "sign accuracy 2/3 scored" in sb.to_text()
        mouse = interaction_sign_accuracy(run_validation("mouse", protocols=protocols))
        assert mouse.quarantined == ("E01", "E09") and mouse.n_scored == 0 and math.isnan(mouse.accuracy)
        protocols.register("G12", fixed({"t_dx7_weeks": 4.0}))
        protocols.register("E09", fixed({"eps_M": -0.4}))
        mouse = interaction_sign_accuracy(run_validation("mouse", protocols=protocols))
        assert mouse.correct == ("E09",) and mouse.quarantined == ("E01",)   # perk_arm lifted, the CHOP pair not
