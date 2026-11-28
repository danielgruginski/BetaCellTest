"""U0 tests: parameter registry, ParamSet, provenance, units, scenario file (SPEC 8.2, 8.4; test N01)."""
from __future__ import annotations

import math
import pickle
from importlib import resources
from pathlib import Path

import numpy as np
import pytest

import betacell
from betacell import units
from betacell.params import (NAMESPACES, PROFILES, ROLES, ParamRegistry, ParamSet, RegistryError, data_path,
                             model_version, param_names_in_source)
from betacell.provenance import (DEFAULT_GSD, STANDING_DISCLAIMER, Provenance, ProvenanceError, Tag, default_gsd)
from betacell.types import EVENT_KINDS, FFA_MODES, load_environments

# ---------------------------------------------------------------------------------------------------------------------
# reference tables transcribed from the SPEC (independent of registry.yaml)
# ---------------------------------------------------------------------------------------------------------------------
#: Defaults of the validation prototype (SPEC Appendix B, model.py): name -> value or (human, mouse).
SPEC_DEFAULTS: dict[str, float | tuple[float, float]] = {
    "fast.v_GK": 1.0, "fast.K_GK": 8.0, "fast.n_GK": 1.7, "fast.phi_G6PC2": 0.12, "fast.phi_ref": 0.12,
    "fast.v_HK": 0.0, "fast.K_HK": 0.05, "fast.K_glut": (6.0, 17.0), "fast.V_glut": 50.0, "fast.kappa": 16.0,
    "fast.J_half": (0.1, 0.25), "fast.nK": 5.5, "fast.f_ATP": 1.0, "fast.gbar_KATP": 1.0, "fast.g_Kbg": 0.002,
    "fast.g_Ca": 1.0, "fast.g_Kv": 1.0, "fast.e_Kv": 0.3, "fast.w_th": 0.35, "fast.D_sat": 5.6, "fast.w_sat": 0.05,
    "fast.G_thr": (3.75, 6.0), "fast.c_r": 0.06, "fast.c_a": 0.25, "fast.cmd_r": 0.24, "fast.cmd_a": 1.15,
    "fast.K_S": 0.1, "fast.cer_max": 500.0, "fast.serca": 1.0, "fast.leak": 1.0, "fast.r20": 0.006, "fast.K_p": 2.3,
    "fast.r_m2": 0.001, "fast.r_m3": 0.0001, "fast.k1": 20.0, "fast.k_m1": 100.0, "fast.r1": 0.6, "fast.r_m1": 1.0,
    "fast.u1": 2000.0, "fast.r30": 1.0, "fast.r3b": 0.1, "fast.tau_r": 0.08, "fast.v_amp": 12.0,
    "fast.K_amp": (0.47, 0.62), "fast.n_amp": 4.0, "fast.amp_gain": 1.0, "fast.a_inc": 0.8, "fast.gi_tone": 0.0,
    "fast.camp_min": 0.3, "fast.exo": 1.0, "fast.prime": 1.0, "fast.ca_sens": 1.0, "fast.q_ins": 1.0,
    "fast.proc": 1.0, "fast.K_C": 0.3, "fast.isr_scale": (0.0017058384025164528, 0.006642576256775428),
    "fast.G_T": 5.5, "fast.T_min": 0.04, "fast.n_TJ": 3.0, "fast.mt": 1.0, "slow.f_ins": 1.0, "slow.f_mis": 1.0,
    "slow.m_frac": 0.0, "slow.k_mut": (10.0, 26.0), "slow.S_ext": 0.0, "slow.k_lipo": 0.6, "slow.K_att": 1.0,
    "slow.perk": 1.0, "slow.w_f": 0.8, "slow.w_aut": 0.3, "slow.fold": 1.0, "slow.erad": 1.0, "slow.aut": 1.0,
    "slow.bip": 1.0, "slow.export": 1.0, "slow.K_f": 150.0, "slow.h_f": 2.0, "slow.k_fX": 0.15, "slow.beta_B": 3.0,
    "slow.K_A": 2.0, "slow.i_6": 0.57, "slow.i_4": 0.33, "slow.i_X": 0.1, "slow.xbp1": 1.0, "slow.ire1": 1.0,
    "slow.atf6": 1.0, "slow.wfs1": 1.0, "slow.chop": 1.0, "slow.k_W": 1.0, "slow.K_c": 4.0, "slow.n_c": 3.0,
    "slow.a_6": 0.3, "slow.K_R": 5.0, "slow.rho_ridd": 0.5, "slow.K_x": 3.0, "slow.tau_B": 2.76, "slow.tau_s": 1.0,
    "slow.tau_X": 14.0, "slow.tau_M": 20.0, "slow.tau_C": (33.0, 10.0), "slow.s_frac": 0.5, "slow.k_sC": 1.5,
    "slow.k_sX": 0.15, "slow.k_sF": 0.5, "slow.k_sN": 1.0, "slow.txnip": 1.0, "slow.k_tx": 1.67, "slow.t_U": 0.3,
    "slow.aox": 1.0, "slow.nrf2": 1.0, "slow.n_N": 1.0, "slow.K_N": 2.0, "slow.rho_m": 0.6, "slow.rho_er": 0.25,
    "slow.rho_tx": 0.15, "slow.rho_cy": 0.5, "slow.rho_F": 0.3, "slow.d_mito": 2.0, "slow.q_mph": 1.0,
    "slow.delta_M": 0.3, "slow.k_re": 0.016666666666666666, "slow.k_de": 0.025, "slow.K_id": 2.0, "slow.q_id": 3.0,
    "slow.w_iX": 1.0, "slow.w_iU": 0.5, "slow.w_iG": 1.5, "slow.w_iC": 0.5, "slow.k_ok": 1.25, "slow.id_frag": 1.0,
    "slow.redif": 1.0, "slow.w_C": 6.0, "slow.w_J": 6.0, "slow.w_T": 0.5, "slow.w_dam": 0.5, "slow.w_Ca": 0.5,
    "slow.w_cy": 1.0, "slow.c_tox": 1.5, "slow.b_bim": 0.6, "slow.g_M": 0.4, "slow.g_2": 0.3, "slow.g_X": 0.3,
    "slow.att_cap": 1.25, "slow.bim": 1.0, "slow.puma": 1.0, "slow.mcl1": 1.0, "slow.bcl2": 1.0, "slow.bclxl": 1.0,
    "slow.bax": 1.0, "slow.exec": 1.0, "slow.calp": 1.0, "slow.cyt_sens": 1.0, "slow.vis": 1.0, "slow.K_P": 3.8,
    "slow.n_P": 4.0, "slow.h0": (0.00013, 0.02), "slow.rho0": (0.00013, 0.02), "slow.h_max": (0.02, 0.08),
    "slow.F_rho": (2.0, 3.0), "slow.K_W": 2.0, "slow.rep": 1.0, "slow.p_rep": 0.8, "slow.c_inf": (0.5, 1.0),
    "slow.tau_age": 15.0, "slow.age_ref": 20.0, "slow.gam_max": 0.12, "slow.J_w": 0.03, "slow.tau_g": 2.14,
    "slow.kap_imm": 0.002, "slow.v_U": 0.3, "slow.sigma_het": 0.25, "org.R0": 47.96, "org.E_G0": 1.44, "org.S_I": 1.2,
    "org.k_I": 700.0, "org.G_fast_ref": (5.0, 6.0), "org.meal": 2.2, "org.w_fed": 0.4, "org.k_ren": 6.0,
    "org.G_ren": 10.0, "org.s_ren": 0.5, "org.tau_A1c": 40.0, "org.G_dx7": (7.0, 9.0), "org.G_dx11": (11.1, 13.9),
    "org.A1c_dx": (6.5, 1000000000.0), "org.sustain_d": (90.0, 14.0), "org.cap_frac": 0.4, "env.S_target": 1.0,
    "env.ramp_y": (10.0, 0.1), "env.S_mult": 1.0, "env.FFA": 0.0, "env.FFA_add": 0.0, "env.E": 0.0, "env.E_add": 0.0,
    "init.B0": 1.0, "init.age0": 20.0, "num.dt": (5.0, 0.5), "num.horizon_y": (40.0, 1.0), "num.gamma_eps": 0.004,
    "num.implicit_gamma": 1.0,
}

#: Further defaults stated in the SPEC text but not carried by the prototype's parameter dict.
SPEC_DEFAULTS_EXTRA: dict[str, float | tuple[float, float]] = {
    "slow.lambda_vitro": 1.0, "slow.tau_E_h": 0.5, "slow.tau_x_h": 2.5, "slow.tau_A4_h": 4.3, "slow.tau_CHOP_h": 3.0,
    "slow.tau_R_h": 2.0, "slow.tau_b_h": 13.0, "slow.tau_U_h": 0.2, "slow.tau_P_h": 6.0,
    "slow.iapp_on": 0.0, "slow.iapp": 1.0, "slow.k_nuc": 1 / 3650, "slow.k_clr": 1 / 60, "slow.w_O": 0.5,
    "slow.rho_O": 0.2,
    "org.a1c_a": 2.5944, "org.a1c_b": 1.5944, "org.homa_ir_div": 22.5, "org.homa_b_mult": 20.0,
    "org.homa_b_G0": 3.5, "org.G_sec11": 11.0, "num.tierF_G_steady_max": 13.0, "num.tierF_step_max_min": 40.0,
    # SPEC 8.2 numerical parameters
    "num.K": 3.0, "num.bisect_rounds": 4.0, "num.ladder_lo": -1.0, "num.ladder_hi": 4.5, "num.ladder_step": 0.5,
    "num.newton_iter": 4.0, "num.newton_tol": 1e-5, "num.bisect_iter": 45.0, "num.G_lo": 0.3, "num.G_hi": 80.0,
    "num.C_floor": 1e-3, "num.chunk_rows": 2000.0, "num.record_every_d": 365.0,
    "num.decoy_1": 1.0, "num.decoy_2": 1.0, "num.decoy_3": 1.0, "num.decoy_4": 1.0, "num.decoy_5": 1.0,
    "num.imm_lo": -6.0, "num.imm_hi": 0.0, "num.implicit_store": 1.0,
    "num.tierF_rtol": 1e-6, "num.tierF_atol": 1e-9, "num.tierF_max_step_ms": 200.0, "num.tierF_level_min": 80.0,
    "num.tierF_window_min": 30.0, "num.tierF_equil_min": 60.0, "num.tierF_V_active": -50.0,
}

#: Hard bounds of the SPEC tables (4.1, 4.3.5, 4.4): name -> (lo, hi).
SPEC_BOUNDS: dict[str, tuple[float, float]] = {
    "fast.v_GK": (0.01, 3), "fast.K_GK": (2, 20), "fast.n_GK": (1, 3), "fast.phi_G6PC2": (0, 0.5),
    "fast.v_HK": (0, 0.5), "fast.K_glut": (1, 30), "fast.V_glut": (0.5, 500), "fast.kappa": (6, 40),
    "fast.J_half": (0.02, 0.6), "fast.nK": (2, 12), "fast.f_ATP": (0.3, 100), "fast.gbar_KATP": (0.01, 3),
    "fast.g_Kbg": (0, 1), "fast.g_Ca": (0.05, 3), "fast.g_Kv": (0.1, 3), "fast.D_sat": (3, 10),
    "fast.w_sat": (0.01, 0.2), "fast.w_th": (0.05, 1), "fast.G_thr": (2, 9), "fast.c_r": (0.03, 0.12),
    "fast.c_a": (0.12, 0.6), "fast.cmd_r": (0.1, 0.5), "fast.cmd_a": (0.5, 3), "fast.K_S": (0.03, 0.4),
    "fast.cer_max": (150, 1000), "fast.serca": (0.01, 3), "fast.leak": (0.2, 10), "fast.r20": (5e-4, 0.05),
    "fast.r30": (0.3, 3), "fast.r3b": (0, 0.5), "fast.tau_r": (0, 0.5), "fast.v_amp": (2, 40),
    "fast.K_amp": (0.2, 0.9), "fast.n_amp": (2, 8), "fast.amp_gain": (0.2, 3), "fast.a_inc": (0, 3),
    "fast.gi_tone": (0, 0.7), "fast.exo": (0.05, 3), "fast.prime": (0.05, 3), "fast.ca_sens": (0.05, 3),
    "fast.q_ins": (0.1, 2), "fast.proc": (0.05, 1.2), "fast.K_C": (0.05, 2), "fast.G_T": (3, 9),
    "fast.T_min": (0.01, 0.2), "fast.n_TJ": (1, 6), "fast.mt": (0.2, 1.3),
    "slow.f_ins": (0.01, 3), "slow.f_mis": (0.3, 10), "slow.m_frac": (0, 1), "slow.k_mut": (2, 60),
    "slow.S_ext": (0, 20), "slow.k_lipo": (0, 3), "slow.K_att": (0.1, 50), "slow.perk": (0.01, 2),
    "slow.w_f": (0.5, 0.95), "slow.w_aut": (0, 0.6), "slow.fold": (0.05, 3), "slow.export": (0.05, 3),
    "slow.K_f": (50, 400), "slow.h_f": (1, 4), "slow.k_fX": (0, 1), "slow.beta_B": (0.5, 8), "slow.K_A": (1, 6),
    "slow.chop": (0, 3), "slow.wfs1": (0, 3), "slow.k_W": (0, 3), "slow.K_c": (1.5, 10), "slow.n_c": (1, 6),
    "slow.a_6": (0, 0.6), "slow.K_R": (2, 12), "slow.rho_ridd": (0, 0.9), "slow.K_x": (1.2, 10),
    "slow.s_frac": (0.2, 0.8), "slow.k_sC": (0, 5), "slow.txnip": (0, 3), "slow.k_tx": (1.1, 3),
    "slow.t_U": (0, 1), "slow.aox": (0.2, 3), "slow.nrf2": (0, 3), "slow.n_N": (0, 3), "slow.K_N": (0.5, 6),
    "slow.rho_cy": (0, 2), "slow.rho_F": (0, 2), "slow.d_mito": (0, 5), "slow.q_mph": (0.1, 3),
    "slow.delta_M": (0, 1), "slow.K_id": (0.5, 6), "slow.q_id": (2, 5), "slow.w_iG": (0, 3),
    "slow.k_ok": (1.05, 2), "slow.id_frag": (0.2, 5), "slow.redif": (0.2, 5), "slow.w_C": (0, 20),
    "slow.w_Ca": (0, 20), "slow.b_bim": (0.3, 0.8), "slow.att_cap": (1, 2), "slow.bim": (0, 3),
    "slow.vis": (0, 3), "slow.K_P": (2, 8), "slow.n_P": (3, 6), "slow.h_max": (0.005, 0.2),
    "slow.F_rho": (1, 4.5), "slow.K_W": (1.2, 4), "slow.rep": (0.1, 3), "slow.p_rep": (0, 1),
    "slow.c_inf": (0, 1), "slow.tau_age": (5, 40), "slow.gam_max": (0.03, 0.3), "slow.J_w": (0.01, 0.1),
    "slow.tau_g": (1, 5), "slow.kap_imm": (1e-4, 2e-2), "slow.v_U": (0, 2), "slow.sigma_het": (0, 0.6),
    "slow.lambda_vitro": (0.1, 100),
    "org.meal": (1.2, 4), "org.w_fed": (0.2, 0.6), "org.k_ren": (1, 20), "org.G_ren": (6, 13),
    "org.tau_A1c": (20, 60), "org.cap_frac": (0.2, 0.6),
}

#: Parameters the SPEC tables mark "fixed".
SPEC_FIXED = (
    "fast.phi_ref", "fast.K_HK", "fast.e_Kv", "fast.K_p", "fast.r_m2", "fast.r_m3", "fast.k1", "fast.k_m1",
    "fast.r1", "fast.r_m1", "fast.u1", "fast.camp_min", "slow.c_tox", "slow.age_ref", "org.R0", "org.E_G0",
    "org.S_I", "org.k_I", "org.s_ren", "org.G_dx7", "org.G_dx11", "org.A1c_dx", "org.sustain_d",
)

#: SPEC 8.2: the gene-handle parameters ("the only legal targets of catalog effects").
SPEC_GENE_HANDLES = tuple(
    ["fast." + n for n in "v_GK K_GK phi_G6PC2 v_HK V_glut f_ATP gbar_KATP g_Kbg g_Ca g_Kv serca leak exo prime "
                          "ca_sens q_ins proc a_inc gi_tone amp_gain mt".split()]
    + ["slow." + n for n in "f_ins f_mis m_frac K_att perk fold erad aut bip export xbp1 ire1 atf6 wfs1 chop txnip "
                            "aox nrf2 q_mph calp bim puma mcl1 bcl2 bclxl bax exec rep id_frag redif cyt_sens vis "
                            "iapp".split()]
    + ["org.G_ren", "init.B0", "env.S_mult", "env.E_add", "env.FFA_add"]
)

#: Every parameter targeted by an effect in the catalog tables of SPEC 6.6 (including the Appendix B changes:
#: `init.B0` for EIF2AK3, CDK4, DYRK1A, HNF1B, GLIS3, RFX6, PDX1 and the developmental table), plus the decoy
#: targets of the `controls` panel (6.7).
CATALOG_HANDLES_6_6 = (
    "env.E_add", "env.FFA_add", "env.S_mult",
    "fast.K_GK", "fast.V_glut", "fast.a_inc", "fast.amp_gain", "fast.ca_sens", "fast.exo", "fast.f_ATP",
    "fast.g_Ca", "fast.g_Kbg", "fast.g_Kv", "fast.gbar_KATP", "fast.gi_tone", "fast.leak", "fast.mt",
    "fast.phi_G6PC2", "fast.prime", "fast.proc", "fast.q_ins", "fast.serca", "fast.v_GK", "fast.v_HK",
    "init.B0", "org.G_ren",
    "slow.K_att", "slow.aox", "slow.atf6", "slow.aut", "slow.bax", "slow.bcl2", "slow.bclxl", "slow.bim",
    "slow.bip", "slow.calp", "slow.chop", "slow.cyt_sens", "slow.erad", "slow.exec", "slow.export", "slow.f_ins",
    "slow.f_mis", "slow.fold", "slow.iapp", "slow.id_frag", "slow.ire1", "slow.m_frac", "slow.mcl1", "slow.nrf2",
    "slow.perk", "slow.puma", "slow.q_mph", "slow.rep", "slow.txnip", "slow.vis", "slow.wfs1", "slow.xbp1",
    "num.decoy_1", "num.decoy_2", "num.decoy_3", "num.decoy_4", "num.decoy_5",
)

#: Largest single-allele magnitudes of SPEC 6.6 per handle (kind, value): each must lie inside the hard bounds so
#: that no catalog allele is clipped on its own.
CATALOG_EXTREMES_6_6 = (
    ("fast.v_GK", "scale", 0.05), ("fast.K_GK", "scale", 0.45), ("fast.phi_G6PC2", "set", 0.0),
    ("fast.phi_G6PC2", "scale", 1.08), ("fast.V_glut", "scale", 0.05), ("fast.v_HK", "set", 0.30),
    ("fast.mt", "scale", 0.52), ("fast.mt", "scale", 1.08), ("fast.amp_gain", "scale", 1.5),
    ("fast.amp_gain", "scale", 0.8), ("fast.f_ATP", "scale", 12.0), ("fast.gbar_KATP", "scale", 0.05),
    ("fast.g_Kbg", "scale", 6.0), ("fast.g_Kv", "scale", 0.85), ("fast.g_Ca", "scale", 0.6),
    ("fast.g_Ca", "scale", 1.3), ("fast.serca", "scale", 0.15), ("fast.leak", "scale", 5.0),
    ("fast.exo", "scale", 0.5), ("fast.prime", "scale", 0.4), ("fast.ca_sens", "scale", 0.6),
    ("fast.proc", "scale", 0.3), ("fast.q_ins", "scale", 0.82), ("fast.q_ins", "scale", 1.20),
    ("fast.a_inc", "scale", 0.7), ("fast.a_inc", "scale", 1.1), ("fast.gi_tone", "shift", 0.05),
    ("slow.m_frac", "set", 1.0), ("slow.f_ins", "scale", 0.02), ("slow.f_ins", "scale", 1.1),
    ("slow.f_mis", "scale", 1.5), ("slow.K_att", "scale", 50.0), ("slow.K_att", "scale", 0.3),
    ("slow.perk", "scale", 0.02), ("slow.fold", "scale", 0.6), ("slow.erad", "scale", 0.2),
    ("slow.bip", "scale", 0.7), ("slow.atf6", "scale", 0.1), ("slow.atf6", "scale", 1.2),
    ("slow.ire1", "scale", 1.5), ("slow.xbp1", "scale", 0.2), ("slow.chop", "set", 0.0),
    ("slow.wfs1", "set", 0.0), ("slow.calp", "scale", 2.0), ("slow.q_mph", "scale", 0.5),
    ("slow.aut", "scale", 0.3), ("slow.export", "scale", 0.3), ("slow.txnip", "set", 0.0),
    ("slow.nrf2", "scale", 0.1), ("slow.aox", "scale", 0.8), ("slow.bim", "set", 0.0), ("slow.bim", "scale", 1.5),
    ("slow.puma", "set", 0.0), ("slow.puma", "scale", 1.3), ("slow.bcl2", "scale", 2.0),
    ("slow.bclxl", "scale", 0.7), ("slow.mcl1", "scale", 0.7), ("slow.bax", "scale", 0.5),
    ("slow.cyt_sens", "scale", 1.5), ("slow.cyt_sens", "scale", 0.8), ("slow.exec", "scale", 1.2),
    ("slow.rep", "scale", 0.3), ("slow.rep", "scale", 2.0), ("slow.id_frag", "scale", 2.0),
    ("slow.vis", "scale", 0.6), ("slow.vis", "scale", 1.3), ("slow.iapp", "scale", 4.0),
    ("org.G_ren", "scale", 0.7), ("init.B0", "set", 0.0), ("init.B0", "scale", 0.2),
    ("env.S_mult", "scale", 8.0), ("env.FFA_add", "shift", 0.3), ("env.E_add", "shift", 0.4),
)

#: Tier F parameter table of SPEC 4.2 (author file values).
TIER_F_TABLE = {
    "v_GK": 0.0070, "K_GK": 8.0, "n_GK": 1.7, "K1": 30, "K2": 1, "K3": 50000, "K4": 1000,
    "f_amp": 0.02, "f_atp": 20, "f_fbp": 0.2, "f_bt": 20, "f_mt": 20, "k_PFK": 0.040, "v_PFK": 0.0075,
    "v_PDH": 0.0125, "K_CaPDH": 200, "k_cam": 400, "k_y": 25, "r": 0.75, "v_h": 5.0, "v_hb": 1,
    "A_tot": 3000, "tau_a": 300000, "g_Ca": 1000, "V_Ca": 25, "v_m": -20, "s_m": 12,
    "g_K": 2700, "v_n": -16, "s_n": 5, "tau_n": 20, "g_KCa": 500, "k_d": 0.5,
    "gbar_KATP": 26000, "k_tt": 1, "k_dd": 17, "k_td": 26, "K_o": 5.0, "alpha": 4.5e-6,
    "nu_PMCA": 0.04, "K_PMCA": 0.1, "nu_SERCA": 0.35, "K_SERCA": 0.2, "p_leak": 0.0002, "v_md": 0.0055,
    "B_md": 10, "f_ca": 0.01, "sigma_er": 31, "C_m": 5300, "k_af": 10, "tau_af": 50000, "v_af": 8,
    "K_p": 2.3, "r3_bas": 0.075, "r30": 1.205, "r20": 0.015, "k_p1": 20, "k_m1": 100, "r1": 0.6, "r_m1": 1,
    "r_m2": 0.001, "r_m3": 0.0001, "u1": 2000, "u2": 3, "u3": 0.02,
    # initial conditions
    "ic_V": -60, "ic_n": 0, "ic_c": 0.1, "ic_c_er": 185, "ic_c_md": 0.1, "ic_ADP": 780, "ic_F6P": 60,
    "ic_FBP": 40, "ic_af": 0, "ic_N6": 218.017777, "ic_N5": 24.539936, "ic_N1": 14.71376, "ic_N2": 0.612519,
    "ic_N3": 0.0084499, "ic_N4": 5.098857e-6, "ic_NF": 0.003399, "ic_NR": 0.50988575,
    # additions, neutral by default; constants written in the equations
    "chi": 1, "g_bg": 0, "x_GK": 1, "transport_on": 0, "gsis_r3_bas": 0, "gsis_r20": 0.006,
    "f_MgADP": 0.165, "f_ADP3": 0.135, "f_ATP4": 0.05, "o_a": 0.08, "o_b": 0.89, "RT_F": 23.537, "K_in": 120,
    "k_F6P": 0.3, "ins_per_granule": 9,
}


def _for_profile(value, profile: str) -> float:
    return float(value[PROFILES.index(profile)]) if isinstance(value, tuple) else float(value)


def _hill(x: float, K: float, n: float) -> float:
    return x ** n / (K ** n + x ** n)


def _entry(name="slow.K_P", **over):
    entry = {"name": name, "default": 3.8, "unit": "1", "bounds": [2.0, 8.0], "role": "baseline",
             "provenance": {"tag": "CAL", "ref": "S12"}, "doc": "test"}
    entry.update(over)
    return {k: v for k, v in entry.items() if v is not ...}


# ---------------------------------------------------------------------------------------------------------------------
# N01: the registry loads and is complete
# ---------------------------------------------------------------------------------------------------------------------
def test_n01_registry_loads_for_both_profiles(reg):
    assert len(reg) > 300
    assert len(set(reg.names)) == len(reg.names)
    for spec in reg:
        assert spec.name.split(".")[0] in NAMESPACES
        assert spec.unit in units.ALLOWED_UNITS, spec.name
        assert spec.role in ROLES, spec.name
        assert isinstance(spec.provenance.tag, Tag), spec.name
        assert math.isfinite(spec.default), spec.name
        assert spec.lo <= spec.default <= spec.hi, spec.name
        assert spec.lo <= spec.domain_lo <= spec.default <= spec.domain_hi <= spec.hi, spec.name
        assert spec.doc, f"{spec.name} has no doc line"


def test_n01_same_names_in_both_profiles(reg_human, reg_mouse):
    assert reg_human.names == reg_mouse.names
    assert reg_human.profile == "human" and reg_mouse.profile == "mouse"


def test_n01_no_equation_module_reads_an_unregistered_name(reg_human, reg_mouse):
    """AST check over every module of the package (it covers modules added by later build units)."""
    root = Path(betacell.__file__).parent
    offenders = {}
    for path in sorted(root.rglob("*.py")):
        names = param_names_in_source(path.read_text(encoding="utf-8"))
        missing = sorted(n for n in names if n not in reg_human or n not in reg_mouse)
        if missing:
            offenders[str(path.relative_to(root))] = missing
    assert not offenders, f"unregistered parameter names read in: {offenders}"


def test_param_names_in_source_finds_reads_and_ignores_other_strings():
    src = (
        'x = p["slow.K_P"] * p["fast.kappa"]\n'
        'q = p.replace({"fast.serca": 0.02})\n'
        'dt = p.scalar("num.dt")\n'
        'mod = "fast.reduced"\n'              # a plain string, not a parameter read
        'y = table["not a param"]\n'
    )
    assert param_names_in_source(src) == {"slow.K_P", "fast.kappa", "fast.serca", "num.dt"}


def test_package_data_is_loadable_via_importlib_resources():
    base = resources.files("betacell").joinpath("data")
    for parts in (("params", "registry.yaml"), ("params", "profile_human.yaml"), ("params", "profile_mouse.yaml"),
                  ("environments.toml",)):
        assert base.joinpath(*parts).is_file(), parts
        assert data_path(*parts).read_bytes()
    assert base.joinpath("genes").is_dir() and base.joinpath("validation").is_dir()


# ---------------------------------------------------------------------------------------------------------------------
# registry content against the SPEC
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("table", [SPEC_DEFAULTS, SPEC_DEFAULTS_EXTRA], ids=["prototype", "spec_text"])
def test_defaults_equal_the_validated_values(reg, profile, table):
    wrong = {}
    for name, value in table.items():
        assert name in reg, f"{name} is not registered"
        expected = _for_profile(value, profile)
        if not math.isclose(reg[name].default, expected, rel_tol=1e-12, abs_tol=0.0):
            wrong[name] = (reg[name].default, expected)
    assert not wrong


def test_appendix_b_changes_are_in_the_registry(reg_human, reg_mouse):
    for reg in (reg_human, reg_mouse):
        assert "fast.D_s" not in reg                       # B.1 item 1: the old plateau constant no longer exists
        assert reg["fast.D_sat"].default == 5.6 and reg["fast.w_sat"].default == 0.05
        assert reg["fast.g_Kbg"].default == 0.002          # B.1 item 2
        assert reg["slow.tau_U_h"].default == 0.2          # B.1 item 6
        assert reg["init.B0"].is_gene_handle               # B.1 item 8
        assert reg["num.imm_lo"].default == -6.0           # B.1 item 10
        for name in ("fast.D_sat", "fast.w_sat", "fast.g_Kbg", "slow.tau_U_h"):
            assert reg[name].provenance.tag is Tag.CALIBRATED
    assert reg_human["fast.isr_scale"].default == pytest.approx(1 / 586.222, rel=1e-14)    # B.1 item 3
    assert reg_mouse["fast.isr_scale"].default == pytest.approx(3 / 451.632, rel=1e-14)


def test_bounds_equal_the_spec_tables(reg):
    wrong = {n: (reg[n].bounds, b) for n, b in SPEC_BOUNDS.items()
             if not (math.isclose(reg[n].lo, b[0], rel_tol=1e-12, abs_tol=1e-15)
                     and math.isclose(reg[n].hi, b[1], rel_tol=1e-12))}
    assert not wrong


def test_profile_specific_and_relative_bounds(reg_human, reg_mouse):
    assert reg_human["slow.h0"].bounds == (0.5e-4, 5e-4) and reg_mouse["slow.h0"].bounds == (0.5e-2, 3e-2)
    assert reg_human["slow.rho0"].bounds == (0.5e-4, 5e-4) and reg_mouse["slow.rho0"].bounds == (0.5e-2, 3e-2)
    assert reg_human["org.G_fast_ref"].bounds == (4.3, 5.6) and reg_mouse["org.G_fast_ref"].bounds == (5.0, 7.0)
    # "x0.5-x2" follows the profile's default
    assert reg_human["slow.tau_C"].bounds == pytest.approx((16.5, 66.0))
    assert reg_mouse["slow.tau_C"].bounds == pytest.approx((5.0, 20.0))
    assert reg_human["slow.tau_U_h"].bounds == pytest.approx((0.1, 0.4))
    assert reg_human["slow.k_re"].bounds == pytest.approx((0.3 / 60, 3 / 60))
    assert reg_human["slow.K_P"].domain == (2.5, 6.0)      # the SPEC 8.2 example entry


def test_fixed_parameters_are_fixed_and_not_sampled(reg):
    for name in SPEC_FIXED:
        assert reg[name].fixed, name
        assert not reg[name].ensemble, name
    for spec in reg:
        if spec.namespace == "fastF" and spec.short not in ("x_GK", "chi", "g_bg", "transport_on"):
            assert spec.fixed and spec.role == "constant", spec.name


def test_gene_handles_are_exactly_those_of_spec_8_2(reg):
    decoys = tuple(f"num.decoy_{i}" for i in range(1, 6))
    assert set(reg.gene_handles()) == set(SPEC_GENE_HANDLES) | set(decoys)
    for name in reg.gene_handles():
        assert not reg[name].fixed and not reg[name].ensemble, name


def test_every_catalog_handle_of_spec_6_6_is_a_registered_gene_handle(reg):
    missing = [n for n in CATALOG_HANDLES_6_6 if n not in reg]
    assert not missing, f"catalog handles missing from the registry: {missing}"
    not_handles = [n for n in CATALOG_HANDLES_6_6 if reg[n].role != "gene_handle"]
    assert not not_handles, f"catalog targets without role gene_handle: {not_handles}"


def test_single_catalog_alleles_stay_inside_the_hard_bounds(reg):
    clipped = []
    for name, kind, magnitude in CATALOG_EXTREMES_6_6:
        spec = reg[name]
        value = {"scale": spec.default * magnitude, "shift": spec.default + magnitude, "set": magnitude}[kind]
        if not spec.lo <= value <= spec.hi:
            clipped.append((name, kind, magnitude, spec.bounds))
    assert not clipped


def test_drug_clamps_stay_inside_the_hard_bounds(reg):
    for name, value in (("fast.gbar_KATP", 0.02), ("fast.f_ATP", 10.0), ("fast.g_Ca", 0.1), ("fast.serca", 0.02)):
        assert reg[name].lo <= value <= reg[name].hi, name


def test_tier_f_parameters_are_the_author_file_values(reg):
    for short, value in TIER_F_TABLE.items():
        assert reg[f"fastF.{short}"].default == pytest.approx(value, rel=1e-12, abs=0.0), short
    assert set(reg.namespace("fastF")) == {f"fastF.{s}" for s in TIER_F_TABLE} | {"fastF.g_bg_up"}
    # V_K of the file: 23.537 ln(5/120) = -74.8 mV (SPEC 4.2 table)
    v_k = reg["fastF.RT_F"].default * math.log(reg["fastF.K_o"].default / reg["fastF.K_in"].default)
    assert v_k == pytest.approx(-74.8, abs=0.05)


def test_shares_sum_to_one(reg):
    d = reg.defaults()
    assert d.scalar("slow.i_6") + d.scalar("slow.i_4") + d.scalar("slow.i_X") == pytest.approx(1.0)
    assert d.scalar("slow.g_M") + d.scalar("slow.g_2") + d.scalar("slow.g_X") == pytest.approx(1.0)
    assert d.scalar("slow.rho_m") + d.scalar("slow.rho_er") + d.scalar("slow.rho_tx") == pytest.approx(1.0)
    assert d.scalar("slow.k_de") / d.scalar("slow.k_re") == pytest.approx(1.5)
    assert d.scalar("fast.phi_ref") == d.scalar("fast.phi_G6PC2")


def test_derived_numbers_of_the_spec_follow_from_the_registry(reg, profile, runv_reference, printed_close):
    """Closed-form numbers quoted in SPEC 4.1, 4.4, 4.6 (RUN-V / DERIVED) recomputed from registry values."""
    d = reg.defaults()
    g = d.scalar
    ref = runv_reference[profile]
    # 4.6 step 1: J_th and K_TJ
    assert printed_close(_hill(g("fast.G_thr"), g("fast.K_GK"), g("fast.n_GK")), *ref["J_th"])
    assert printed_close(_hill(g("fast.G_T"), g("fast.K_GK"), g("fast.n_GK")), *ref["K_TJ"])
    # 4.6 step 2: I_ref = (R0/G_fast_ref - E_G0)/S_I (the renal term is negligible there)
    i_ref = (g("org.R0") / g("org.G_fast_ref") - g("org.E_G0")) / g("org.S_I")
    assert printed_close(i_ref, *ref["I_ref"])
    # 4.4: renal cap of glucose without insulin, 14.51 mM fasting and 22.2 mM fed in both profiles
    cap = (g("org.R0") + g("org.k_ren") * g("org.G_ren")) / (g("org.E_G0") + g("org.k_ren"))
    cap_fed = (g("org.meal") * g("org.R0") + g("org.k_ren") * g("org.G_ren")) / (g("org.E_G0") + g("org.k_ren"))
    assert cap == pytest.approx(14.51, abs=0.005) and cap_fed == pytest.approx(22.2, abs=0.06)
    assert g("org.G_dx11") < cap                           # dx11 must be reachable
    # 4.1 (R5): g_Kbg bounds D by ln(g_Ca/g_Kbg) = 6.2, above D_sat; a TALK-1 gain caps PF at 0.88 / 0.79
    d_max = math.log(g("fast.g_Ca") / g("fast.g_Kbg"))
    assert d_max == pytest.approx(6.2, abs=0.05) and d_max > g("fast.D_sat")
    assert math.log(1 / (3.6 * g("fast.g_Kbg"))) / g("fast.D_sat") == pytest.approx(0.88, abs=0.005)
    assert math.log(1 / (6.0 * g("fast.g_Kbg"))) / g("fast.D_sat") == pytest.approx(0.79, abs=0.005)
    # 4.6 step 6: ROS_ref = rho_m + rho_er + rho_tx = 1
    assert g("slow.rho_m") + g("slow.rho_er") + g("slow.rho_tx") == pytest.approx(1.0)
    # 4.4 (O3): reference HbA1c estimate 4.86% from fasting 5.00 and fed 5.38 mM (human)
    if profile == "human":
        gbar = (1 - g("org.w_fed")) * 5.00 + g("org.w_fed") * 5.38
        assert (gbar + g("org.a1c_a")) / g("org.a1c_b") == pytest.approx(4.86, abs=0.005)
    # R0 = 864 mg/dl/day over 18.016
    assert g("org.R0") == pytest.approx(864 / units.MGDL_PER_MM, abs=0.005)


def test_ensemble_parameters_have_a_prior(reg):
    names = reg.ensemble_names()
    assert 80 <= len(names) <= 130
    for name in names:
        spec = reg[name]
        assert spec.role == "baseline" and spec.default > 0 and spec.hi > spec.lo, name
        assert spec.prior_gsd >= 1.0, name
    # constants the SPEC says are always in the ensemble (11.3 risks 2, 3, 5)
    for name in ("slow.gam_max", "slow.F_rho", "slow.tau_C", "slow.h0", "slow.K_P", "slow.h_max",
                 "slow.d_mito", "slow.delta_M", "slow.n_N", "slow.k_de", "slow.k_re"):
        assert name in names, name
    # the SPEC 8.2 gsd override rule: the tag default applies unless the entry overrides it
    assert reg["fast.n_GK"].prior_gsd == DEFAULT_GSD[Tag.SRC_FILE_PLUS] == 1.15
    assert reg["slow.K_P"].prior_gsd == 1.5


def test_mouse_overlay_overrides_provenance_not_structure(reg_human, reg_mouse):
    assert reg_human["slow.h0"].provenance.tag is Tag.DERIVED
    assert reg_mouse["slow.h0"].provenance.tag is Tag.RECALLED
    assert reg_mouse["org.A1c_dx"].default == 1e9          # "off"
    assert reg_mouse["slow.c_inf"].default == 1.0 and reg_human["slow.c_inf"].default == 0.5
    for spec_h, spec_m in zip(reg_human, reg_mouse):
        assert (spec_h.name, spec_h.unit, spec_h.role) == (spec_m.name, spec_m.unit, spec_m.role)


def test_registry_lookup_api(reg_human):
    assert "slow.K_P" in reg_human and "slow.nope" not in reg_human
    assert reg_human.names[reg_human.index("slow.K_P")] == "slow.K_P"
    with pytest.raises(KeyError, match="unregistered parameter"):
        reg_human["slow.nope"]
    with pytest.raises(ValueError):
        reg_human.by_role("nonsense")
    assert set(reg_human.by_role("derived")) == {"fast.isr_scale"}
    assert all(n.startswith("num.") for n in reg_human.by_role("numeric"))
    assert reg_human["slow.K_P"].short == "K_P" and reg_human["slow.K_P"].namespace == "slow"
    frame = reg_human.to_frame()
    assert list(frame["name"]) == list(reg_human.names)
    assert {"default", "unit", "lo", "hi", "role", "tag", "ref", "doc"} <= set(frame.columns)
    assert len(reg_human.sha256) == 64 and set(reg_human.sources) == {"registry.yaml", "profile_human.yaml"}


def test_load_is_memoised_and_rejects_unknown_profiles(reg_human):
    assert ParamRegistry.load("human", calibrated=False) is reg_human
    with pytest.raises(RegistryError, match="unknown profile"):
        ParamRegistry.load("rat")


def test_load_applies_a_calibrated_overlay_last_when_present(tmp_path, monkeypatch, reg_human):
    """SPEC 3.4: `calibrated_<profile>.yaml` (written by the calibration unit) is applied last if present."""
    from betacell import params as params_mod

    pdir = tmp_path / "params"
    pdir.mkdir()
    for fname in ("registry.yaml", "profile_human.yaml", "profile_mouse.yaml"):
        (pdir / fname).write_bytes(data_path("params", fname).read_bytes())
    (pdir / "calibrated_human.yaml").write_text(
        "profile: human\noverrides:\n"
        "  - name: slow.lambda_vitro\n    default: 12.0\n"
        "    provenance: {tag: CAL, ref: S06, note: 'residual 0.02'}\n", encoding="utf-8")
    monkeypatch.setattr(params_mod, "data_path", lambda *parts: tmp_path.joinpath(*parts))
    cal = ParamRegistry.load("human")
    assert cal.calibrated and cal["slow.lambda_vitro"].default == 12.0
    assert cal["slow.lambda_vitro"].provenance.ref == "S06" and "calibrated_human.yaml" in cal.sources
    assert cal["slow.K_P"].default == reg_human["slow.K_P"].default
    plain = ParamRegistry.load("human", calibrated=False)
    assert not plain.calibrated and plain["slow.lambda_vitro"].default == 1.0
    assert not ParamRegistry.load("mouse").calibrated            # no mouse overlay in this directory
    (pdir / "calibrated_human.yaml").write_text("profile: mouse\noverrides: []\n", encoding="utf-8")
    with pytest.raises(RegistryError, match="overlay is for profile"):
        ParamRegistry.load("human")
    (pdir / "calibrated_human.yaml").write_text("overrides: []\nextra: 1\n", encoding="utf-8")
    with pytest.raises(RegistryError, match="unknown keys"):
        ParamRegistry.load("human")


def test_model_version_is_a_hash_of_registry_and_equations():
    assert betacell.MODEL_VERSION == model_version()
    assert len(betacell.MODEL_VERSION) == 16 and int(betacell.MODEL_VERSION, 16) >= 0
    assert betacell.EQUATIONS_VERSION


# ---------------------------------------------------------------------------------------------------------------------
# loader validation (SPEC 8.2: "raises on unknown keys, missing provenance, defaults outside bounds, bad unit")
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("over, message", [
    ({"colour": "blue"}, "unknown keys"),
    ({"provenance": ...}, "missing provenance"),
    ({"provenance": None}, "missing provenance"),
    ({"provenance": {"tag": "GUESSED"}}, "unknown provenance tag"),
    ({"provenance": {"ref": "x"}}, "without a tag"),
    ({"default": 9.0}, "outside bounds"),
    ({"default": "abc"}, "expected a number"),
    ({"unit": "furlong"}, "allowed list"),
    ({"role": "decoration"}, "role"),
    ({"bounds": ...}, "missing bounds"),
    ({"bounds": [8.0, 2.0]}, "lo"),
    ({"bounds": "loose"}, "fixed"),
    ({"bounds_rel": [0.5, 2.0]}, "either bounds or bounds_rel"),
    ({"domain": [1.0, 6.0]}, "not inside the bounds"),
    ({"domain": [4.0, 6.0]}, "outside its calibrated domain"),
    ({"name": "weird.K_P"}, "namespace"),
    ({"name": "slow.K P"}, "namespace"),
    ({"gsd": 0.9}, "gsd"),
    ({"ensemble": "yes"}, "ensemble"),
    ({"default": {"human": 3.8}}, "no value for profile"),
    ({"default": {"human": 3.8, "rat": 1.0}}, "unknown profile keys"),
    ({"role": "gene_handle", "bounds": "fixed"}, "gene handle"),
    ({"ensemble": True, "bounds": "fixed"}, "ensemble parameter"),
    ({"ensemble": True, "provenance": {"tag": "HPO"}}, "no default GSD"),
])
def test_loader_rejects_bad_entries(over, message):
    with pytest.raises(RegistryError, match=message):
        ParamRegistry.from_entries([_entry(**over)], "mouse")


def test_loader_rejects_duplicates_and_empty_registries():
    with pytest.raises(RegistryError, match="registered twice"):
        ParamRegistry.from_entries([_entry(), _entry()])
    with pytest.raises(RegistryError, match="non-empty list"):
        ParamRegistry.from_entries([])


def test_loader_resolves_profiles_fixed_and_relative_bounds():
    entries = [
        _entry("slow.a", default={"human": 2.0, "mouse": 4.0}, bounds=..., bounds_rel=[0.5, 2.0]),
        _entry("slow.b", default=7.0, bounds="fixed", role="constant"),
        _entry("slow.c", default="1.0e9", bounds={"human": [0.0, "2e9"], "mouse": "fixed"}, role="constant"),
    ]
    human = ParamRegistry.from_entries(entries, "human")
    mouse = ParamRegistry.from_entries(entries, "mouse")
    assert human["slow.a"].bounds == (1.0, 4.0) and mouse["slow.a"].bounds == (2.0, 8.0)
    assert human["slow.b"].fixed and human["slow.b"].bounds == (7.0, 7.0)
    assert human["slow.c"].default == 1e9 and human["slow.c"].bounds == (0.0, 2e9)     # numeric strings accepted
    assert mouse["slow.c"].fixed
    assert human["slow.a"].ensemble and not human["slow.b"].ensemble                  # default: role == baseline
    assert human["slow.a"].domain == human["slow.a"].bounds                          # no domain given


def test_profile_overlay_overrides_and_is_validated():
    reg = ParamRegistry.from_entries(
        [_entry()], "human",
        profile_overrides=[{"name": "slow.K_P", "default": 5.0, "provenance": "ASSUMED: test", "gsd": 1.2}])
    spec = reg["slow.K_P"]
    assert spec.default == 5.0 and spec.provenance == Provenance(Tag.ASSUMED, "test") and spec.prior_gsd == 1.2
    with pytest.raises(RegistryError, match="not a registered parameter"):
        ParamRegistry.from_entries([_entry()], profile_overrides=[{"name": "slow.other", "default": 1.0}])
    with pytest.raises(RegistryError, match="non-overridable"):
        ParamRegistry.from_entries([_entry()], profile_overrides=[{"name": "slow.K_P", "unit": "mM"}])
    with pytest.raises(RegistryError, match="overridden twice"):
        ParamRegistry.from_entries([_entry()], profile_overrides=[{"name": "slow.K_P"}, {"name": "slow.K_P"}])
    with pytest.raises(RegistryError, match="outside bounds"):
        ParamRegistry.from_entries([_entry()], profile_overrides=[{"name": "slow.K_P", "default": 9.0}])


def test_calibrated_overlay_is_applied_last_needs_provenance_and_keeps_the_bounds():
    entries = [_entry("slow.tau", default=10.0, unit="day", bounds=..., bounds_rel=[0.5, 2.0])]
    cal = [{"name": "slow.tau", "default": 18.0, "provenance": {"tag": "CAL", "ref": "S05", "note": "residual 0.01"}}]
    reg = ParamRegistry.from_entries(entries, calibrated_overrides=cal)
    assert reg.calibrated and reg["slow.tau"].default == 18.0
    assert reg["slow.tau"].bounds == (5.0, 20.0)           # relative bounds stay anchored on the registry default
    assert reg["slow.tau"].provenance.ref == "S05"
    with pytest.raises(RegistryError, match="needs a provenance block"):
        ParamRegistry.from_entries(entries, calibrated_overrides=[{"name": "slow.tau", "default": 18.0}])
    with pytest.raises(RegistryError, match="outside bounds"):
        ParamRegistry.from_entries(entries, calibrated_overrides=[dict(cal[0], default=25.0)])


# ---------------------------------------------------------------------------------------------------------------------
# ParamSet (SPEC 8.4)
# ---------------------------------------------------------------------------------------------------------------------
def test_paramset_getitem_shape_dtype_readonly(p_human):
    assert p_human.n == len(p_human) == 1
    v = p_human["slow.K_P"]
    assert v.shape == (1, 1) and v.dtype == np.float64 and float(v[0, 0]) == 3.8
    with pytest.raises(ValueError):
        v[0, 0] = 1.0
    with pytest.raises(KeyError, match="unregistered parameter"):
        p_human["slow.K_p_typo"]
    assert "slow.K_P" in p_human and "nope" not in p_human
    assert p_human.profile == "human" and p_human.names == p_human.registry.names
    assert p_human.as_dict()["org.R0"] == 47.96


def test_paramset_replace_broadcasts_and_is_immutable(p_human):
    q = p_human.replace({"fast.v_GK": [1.0, 0.7, 0.05], "slow.chop": 0.0})
    assert q.n == 3 and p_human.n == 1
    assert q["fast.v_GK"].shape == (3, 1) and q["slow.chop"].shape == (3, 1) and q["slow.K_P"].shape == (3, 1)
    np.testing.assert_array_equal(q["fast.v_GK"][:, 0], [1.0, 0.7, 0.05])
    np.testing.assert_array_equal(q["slow.chop"], np.zeros((3, 1)))
    assert float(p_human["fast.v_GK"][0, 0]) == 1.0 and float(p_human["slow.chop"][0, 0]) == 1.0
    assert not q["fast.v_GK"].flags.writeable
    assert set(q.varying()) == {"fast.v_GK"}
    # broadcasting against slow-state (N, K) and fast-output (2, N, K) arrays
    assert (q["fast.v_GK"] * np.ones((3, 5))).shape == (3, 5)
    assert (q["fast.v_GK"] * np.ones((2, 3, 5))).shape == (2, 3, 5)
    # (M, 1) input, further replace on N rows with a scalar or N values
    r = q.replace({"slow.perk": np.array([[1.0], [0.81], [0.02]]), "fast.mt": 0.76})
    assert r.n == 3 and r["slow.perk"][2, 0] == 0.02 and np.all(r["fast.mt"] == 0.76)
    # the caller's array is copied
    arr = np.array([1.0, 2.0, 3.0])
    s = q.replace({"slow.rep": arr})
    arr[:] = 9.0
    np.testing.assert_array_equal(s["slow.rep"][:, 0], [1.0, 2.0, 3.0])


def test_paramset_replace_rejects_bad_input(p_human):
    with pytest.raises(KeyError, match="unregistered parameter"):
        p_human.replace({"fast.D_s": 3.5})
    q = p_human.replace({"fast.v_GK": [1.0, 0.7, 0.05]})
    with pytest.raises(ValueError, match="do not broadcast"):
        q.replace({"slow.chop": [0.0, 1.0]})
    with pytest.raises(ValueError, match="do not broadcast"):
        p_human.replace({"slow.chop": [0.0, 1.0], "slow.bim": [0.0, 1.0, 2.0]})
    with pytest.raises(ValueError, match="NaN"):
        p_human.replace({"slow.chop": float("nan")})
    with pytest.raises(ValueError, match="shape"):
        p_human.replace({"slow.chop": np.ones((2, 2))})


def test_paramset_replace_does_not_enforce_bounds_but_flags_them(p_human):
    reg = p_human.registry
    q = p_human.replace({"fast.gbar_KATP": [1.0, 0.0, 0.5], "slow.K_P": [3.8, 3.8, 7.0], "slow.rep": [1.0, 1.0, 9.0]})
    np.testing.assert_array_equal(q.out_of_bounds(), [False, True, True])
    np.testing.assert_array_equal(q.extrapolated(), [False, True, True])       # K_P 7.0 leaves the domain [2.5, 6]
    np.testing.assert_array_equal(q.extrapolated(["slow.K_P"]), [False, False, True])
    clipped, flag = q.clip()
    np.testing.assert_array_equal(flag, [False, True, True])
    np.testing.assert_array_equal(clipped["fast.gbar_KATP"][:, 0], [1.0, reg["fast.gbar_KATP"].lo, 0.5])
    np.testing.assert_array_equal(clipped["slow.rep"][:, 0], [1.0, 1.0, reg["slow.rep"].hi])
    np.testing.assert_array_equal(clipped["slow.K_P"][:, 0], [3.8, 3.8, 7.0])  # inside the hard bounds: untouched
    assert not clipped.out_of_bounds().any()
    same, none = p_human.clip()
    assert same is p_human and not none.any()
    with pytest.raises(KeyError):
        q.clip(["slow.nope"])


def test_paramset_scale_shift_scalar(p_human):
    q = p_human.scale({"fast.gbar_KATP": 0.02, "fast.f_ATP": [1.0, 10.0]}).shift({"fast.gi_tone": 0.05})
    assert q.n == 2
    np.testing.assert_allclose(q["fast.gbar_KATP"][:, 0], [0.02, 0.02])
    np.testing.assert_allclose(q["fast.f_ATP"][:, 0], [1.0, 10.0])
    assert q.scalar("fast.gi_tone") == 0.05 and q.scalar("num.dt") == 5.0
    with pytest.raises(ValueError, match="differs between rows"):
        q.scalar("fast.f_ATP")
    with pytest.raises(KeyError):
        q.scalar("num.nope")


def test_paramset_tile_repeat_take_concat(p_human):
    q = p_human.replace({"fast.v_GK": [1.0, 0.7, 0.05], "slow.chop": [1.0, 0.5, 0.0]})
    np.testing.assert_array_equal(q.tile(2)["fast.v_GK"][:, 0], [1.0, 0.7, 0.05, 1.0, 0.7, 0.05])
    np.testing.assert_array_equal(q.repeat(2)["fast.v_GK"][:, 0], [1.0, 1.0, 0.7, 0.7, 0.05, 0.05])
    assert q.tile(2).n == q.repeat(2).n == 6 and q.tile(4)["slow.K_P"].shape == (12, 1)
    assert p_human.tile(5).n == 5 and p_human.tile(5)["slow.K_P"].shape == (5, 1)
    np.testing.assert_array_equal(q.take([2, 0])["slow.chop"][:, 0], [0.0, 1.0])
    np.testing.assert_array_equal(q.take(np.array([True, False, True]))["fast.v_GK"][:, 0], [1.0, 0.05])
    np.testing.assert_array_equal(q.take(slice(1, None))["fast.v_GK"][:, 0], [0.7, 0.05])
    assert q.take(1).n == 1
    cat = ParamSet.concat([q, p_human, q.take([1])])
    assert cat.n == 5
    np.testing.assert_array_equal(cat["fast.v_GK"][:, 0], [1.0, 0.7, 0.05, 1.0, 0.7])
    assert set(cat.varying()) == {"fast.v_GK", "slow.chop"}
    np.testing.assert_array_equal(cat.to_matrix(["slow.chop", "slow.K_P"]),
                                  [[1.0, 3.8], [0.5, 3.8], [0.0, 3.8], [1.0, 3.8], [0.5, 3.8]])
    assert cat.to_matrix().shape == (5, len(p_human.registry))
    assert list(cat.to_frame().columns) == list(cat.varying())
    with pytest.raises(ValueError):
        q.tile(0)
    with pytest.raises(ValueError):
        ParamSet.concat([])


def test_paramset_concat_rejects_other_registries(p_human, p_mouse):
    with pytest.raises(ValueError, match="different registries"):
        ParamSet.concat([p_human, p_mouse])


def test_paramset_pickles(p_human):
    q = p_human.replace({"fast.v_GK": [1.0, 0.7], "slow.chop": 0.0})
    q["fast.v_GK"]                                          # populate the view cache
    r = pickle.loads(pickle.dumps(q))
    assert r.n == 2 and r.profile == "human"
    np.testing.assert_array_equal(r.to_matrix(), q.to_matrix())
    np.testing.assert_array_equal(r.row_keys(), q.row_keys())
    assert not r["fast.v_GK"].flags.writeable


def test_row_keys_identify_equal_models(p_human, p_mouse):
    q = p_human.replace({"fast.gbar_KATP": [1.0, 0.5, 0.5, 0.5 * (1 + 1e-13), 0.5 * (1 + 1e-6)],
                         "slow.chop": [1.0, 1.0, 1.0, 1.0, 1.0]})
    keys = q.row_keys()
    assert keys.shape == (5,) and all(len(k) == 64 for k in keys)
    assert keys[1] == keys[2] == keys[3]                   # equal, and equal after rounding of ln to 9 decimals
    assert len({keys[0], keys[1], keys[4]}) == 3
    assert keys[0] == p_human.row_keys()[0]                # storage per row or shared makes no difference
    assert p_human.row_keys()[0] != p_mouse.row_keys()[0]  # the profile is part of the key
    assert p_human.row_keys(extra="STD")[0] != keys[0]


def test_row_keys_are_batch_independent(p_human, rng):
    """A row's key must not depend on which other rows share its batch (the dedup analogue of N07)."""
    n = 300
    q = p_human.replace({"fast.v_GK": rng.uniform(0.05, 1.5, n), "slow.chop": rng.choice([0.0, 0.5, 1.0], n),
                         "fast.gi_tone": rng.choice([0.0, 0.025, 0.05], n)})
    keys = q.row_keys(chunk=64)
    np.testing.assert_array_equal(keys, q.row_keys())
    for i in (0, 63, 64, 199, 299):
        assert q.take([i]).row_keys()[0] == keys[i]
    np.testing.assert_array_equal(q.take(np.arange(n)[::-1]).row_keys(), keys[::-1])


def test_row_keys_handle_zero_and_sign(p_human):
    q = p_human.replace({"fast.gi_tone": [0.0, 1e-12, 0.05, 1.0], "num.ladder_lo": [-1.0, -1.0, -1.0, -1.0]})
    keys = q.row_keys()
    assert len(set(keys)) == 4                             # zero is not confused with a tiny positive value
    a = p_human.replace({"num.ladder_lo": -0.5}).row_keys()[0]
    b = p_human.replace({"num.ladder_lo": float(np.exp(-0.5))}).row_keys()[0]
    assert a != b                                          # a negative value never collides with ln of a positive one


# ---------------------------------------------------------------------------------------------------------------------
# provenance and units
# ---------------------------------------------------------------------------------------------------------------------
def test_tags_and_default_gsd():
    assert {t.value for t in Tag} == {"SRC-FILE", "SRC-FILE+", "HPO", "SNIPPET", "RECALLED", "DERIVED", "RUN-P",
                                      "RUN-S", "RUN-V", "CAL", "CALIBRATED", "ASSUMED"}
    # SPEC 7.7 item 1
    assert default_gsd(Tag.SRC_FILE) == 1.15 and default_gsd(Tag.SNIPPET) == 1.3
    assert default_gsd(Tag.RECALLED) == default_gsd(Tag.ASSUMED) == default_gsd(Tag.CAL) == 1.5
    with pytest.raises(ProvenanceError):
        default_gsd(Tag.HPO)
    assert Tag.CAL.is_free_constant and Tag.ASSUMED.is_free_constant and not Tag.SRC_FILE.is_free_constant


def test_provenance_parsing():
    prov = Provenance.from_obj({"tag": "CAL", "ref": "S12,S13,G09", "note": "3.8 gives 3x"})
    assert prov.tag is Tag.CAL and prov.ref == "S12,S13,G09" and prov.note.startswith("3.8")
    assert Provenance.from_obj("CALIBRATED: F05") == Provenance(Tag.CALIBRATED, "F05")
    assert Provenance.from_obj("SRC-FILE+").tag is Tag.SRC_FILE_PLUS
    assert Provenance.from_obj(prov) is prov
    assert prov.to_dict() == {"tag": "CAL", "ref": "S12,S13,G09", "note": "3.8 gives 3x"}
    assert str(Provenance(Tag.HPO, "HPO 2026-09-02")) == "HPO: HPO 2026-09-02"
    for bad in (None, {}, {"tag": ""}, {"tag": "CAL", "source": "x"}, {"tag": "MADE-UP"}, "MADE-UP: x", 3):
        with pytest.raises(ProvenanceError):
            Provenance.from_obj(bad, where="gene X")


def test_standing_disclaimer_is_the_spec_text():
    assert STANDING_DISCLAIMER.startswith("Model-generated hypotheses.")
    assert "no validated relation to any clinical index" in STANDING_DISCLAIMER
    assert STANDING_DISCLAIMER.endswith("were put in.")
    assert betacell.STANDING_DISCLAIMER is STANDING_DISCLAIMER and len(betacell.LIMITATIONS) == 6


def test_units_constants_and_conversions():
    assert units.MGDL_PER_MM == 18.016 and units.MS_PER_MIN == 60000 and units.H_PER_DAY == 24
    assert units.D_PER_Y == 365.0
    assert units.mm_to_mgdl(5.0) == pytest.approx(90.08) and units.mgdl_to_mm(90.08) == pytest.approx(5.0)
    assert units.years_to_days(40) == 14600 and units.days_to_years(14600) == 40
    assert units.hours_to_days(96) == 4 and units.days_to_hours(2.76) == pytest.approx(66.24)
    assert units.min_to_ms(80) == 4.8e6 and units.ms_to_min(4.8e6) == 80
    assert units.per_s_to_per_ms(2000.0) == 2.0 and units.weeks_to_days(12) == 84
    np.testing.assert_allclose(units.mm_to_mgdl(np.array([7.0, 11.1])), [126.112, 199.9776])


# ---------------------------------------------------------------------------------------------------------------------
# data/environments.toml (SPEC 4.5)
# ---------------------------------------------------------------------------------------------------------------------
def test_environments_file_has_the_standard_scenarios(reg_human, reg_mouse):
    env = load_environments()
    scen = env["scenario"]
    assert {"REF", "DEM", "STD", "OB", "IMM", "PX50", "M-REF", "M-HFD", "M-PX60", "M-PX90"} <= set(scen)
    assert any(k.startswith("VITRO-") for k in scen)
    for sid, tab in scen.items():
        assert set(tab["profiles"]) <= set(PROFILES) and tab["profiles"], sid
        assert tab["mode"] in ("days", "hours"), sid
        assert tab.get("ffa_mode", "off") in FFA_MODES, sid
        for ev in tab.get("events", []) + tab.get("stimuli", []):
            assert ev["kind"] in EVENT_KINDS, sid
            if ev["kind"] != "remove_cells":
                assert ev["name"] in reg_human and ev["name"] in reg_mouse, (sid, ev["name"])
        if tab["mode"] == "hours":
            assert tab["glucose_mM"] > 0 and tab["hours"] > 0, sid
    assert scen["REF"]["profiles"] == ["human", "mouse"] and scen["REF"]["S_target"] == 1.0
    assert scen["STD"]["S_target"] == 2.0
    assert scen["OB"]["ffa_mode"] == "obesity" and scen["OB"]["ladder"] == scen["DEM"]["ladder"]
    assert scen["PX50"]["events"] == [{"t_years": 10.0, "kind": "remove_cells", "value": 0.5}]
    assert scen["M-HFD"]["S_target"] == 3.0 and scen["M-HFD"]["FFA"] == 0.5 and scen["M-HFD"]["ramp_y"] == 0.1
    assert scen["M-PX60"]["events"][0]["value"] == 0.6 and scen["M-PX90"]["events"][0]["value"] == 0.9
    assert {scen[k]["glucose_mM"] for k in ("VITRO-G5", "VITRO-G11", "VITRO-G25")} == {5.5, 11.0, 25.0}


def test_scenario_ladders_agree_with_the_registry(reg_human):
    scen = load_environments()["scenario"]
    g = reg_human.defaults().scalar
    dem, imm = scen["DEM"]["ladder"], scen["IMM"]["ladder"]
    assert dem == {"knob": "S_target", "log2_lo": g("num.ladder_lo"), "log2_hi": g("num.ladder_hi"),
                   "log2_step": g("num.ladder_step")}
    assert imm == {"knob": "E", "log2_lo": g("num.imm_lo"), "log2_hi": g("num.imm_hi"),
                   "log2_step": g("num.imm_step")}
    levels = np.arange(dem["log2_lo"], dem["log2_hi"] + 1e-9, dem["log2_step"])
    assert len(levels) == 12 and levels[4] == 1.0          # 12 levels; level log2 S = 1 is scenario STD
    assert len(np.arange(imm["log2_lo"], imm["log2_hi"] + 1e-9, imm["log2_step"])) == 7
    assert scen["DEM"]["ramp_y"] == g("env.ramp_y") and scen["DEM"]["horizon_y"] == g("num.horizon_y")
    # the ladder must fit inside the hard bounds of the knobs
    knob = reg_human["env.S_target"]
    assert knob.lo <= 2.0 ** dem["log2_lo"] and 2.0 ** dem["log2_hi"] <= knob.hi
    assert 2.0 ** imm["log2_hi"] <= reg_human["env.E"].hi


def test_drug_clamps_are_the_calibrated_sizes(reg_human):
    drug = load_environments()["drug"]
    assert (drug["sulfonylurea"]["name"], drug["sulfonylurea"]["value"]) == ("fast.gbar_KATP", 0.02)   # B.1 item 9
    assert (drug["diazoxide"]["name"], drug["diazoxide"]["value"]) == ("fast.f_ATP", 10.0)
    assert (drug["nifedipine"]["name"], drug["nifedipine"]["value"]) == ("fast.g_Ca", 0.1)
    assert (drug["thapsigargin"]["kind"], drug["thapsigargin"]["value"]) == ("set_param", 0.02)
    assert drug["diazoxide"]["tierF"]["name"] == "fastF.k_tt" and drug["kcl"]["value"] == 30.0
    for name, tab in drug.items():
        for clamp in (tab, tab.get("tierF", {})):
            if clamp.get("kind") in ("set_param", "scale_param"):
                assert clamp["name"] in reg_human, (name, clamp["name"])
    assert drug["glp1"]["kind"] == "incretin"
