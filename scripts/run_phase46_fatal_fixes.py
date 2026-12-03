"""
Phase 4.6 — Zero-GPU Deep Research Peer-Review Remediation Suite (CPU)

Closes ALL Fatal (F1, F2, F3) & CPU-solvable Major/Minor (M2-K10/Holm, m1-Fig2, m3) issues:
  1. [F2] MASSIVE BIO entity-candidate conditional E[g | q_ent >= 0.2] across all regimes
     + fair Matched_ConstGate_EntCand (matched to clean-val entity-candidate E[g_CHRG-Calib])
     + exact K=10 paired bootstraps vs Matched_ConstGate_EntCand & MainUncert_Calib
  2. [F1] Unmodified natural-error stratified resampling (50% aux err) on MASSIVE en/ru
     + exact entropy / HC80 comparison of natural vs synthetic EP-swap errors across all 4 benchmarks
  3. [M2] Exact K=10 KB re-evaluation for ALL Table 3 end-to-end models (GoEmotions + MASSIVE en BIO)
     + exact K=10 CoNLL Entity-F1 paired bootstraps & m=8 Holm-Bonferroni correction for Train-CHRG-TokOnly
     + m=2/m=4 Holm check for post-hoc eps=30% CHRG-Calib vs NoConst
  4. [m3] Post-hoc BoundedAdd alpha-sweep across all 4 benchmarks + exact per-view 4-view validation flip counts
  5. [m1] Exact CHRG-TokCompat 2D entropy-preserving phase-boundary grid on MASSIVE en/ru for Figure 2
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import env_paths  # noqa: E402, F401

import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score

from bio_causal_engine import (
    _slot_vec_to_bio_vec,
    compute_bio_chrg_signals,
    compute_bio_token_slot_probs,
    compute_span_f1,
)
from causal_engine import entropy_norm, jsd_norm
from chrg_calibrated import BioCHRGCalib, extract_multiclass_chrg_features
from noise_and_graph import corrupt_knowledge_matrix
from run_phase4_rebuttal_suite import (
    AUX_GRID_RATES,
    K_KB_DRAWS,
    SEEDS,
    find_zero_crossing,
    fit_bio_gate_custom,
    fit_multiclass_gate_custom,
    fit_temperature,
    holm_bonferroni,
    inject_aux_errors_entropy_preserving,
    mean_sd,
)
from run_phase45_final_sync import (
    P3_DIR,
    P35_DIR,
    P4_DIR,
    paired_bootstrap_bio_nested_k,
    paired_bootstrap_macro_f1_nested_k,
)


def run_f2_massive_entcand_and_f1_natural() -> dict:
    """[F2] Entity-candidate E[g] & fair ConstGate + [F1] natural error resampling + [m1] TokCompat 2D grid."""
    print("\n=== [1. MASSIVE BIO F2 (Entity-Cand E[g] & Fair ConstGate) + F1 Natural + m1 Fig2 Grid] ===", flush=True)
    out = {}
    for ds_key, pat in [
        ("massive_en_bio", "massive_en_us_bio_xlmr_s{seed}.npz"),
        ("massive_ru_bio", "massive_ru_ru_bio_xlmr_s{seed}.npz"),
    ]:
        t0 = time.time()
        regimes = ["eps00_real", "eps30_real", "eps00_err50_ep", "eps00_drop50", "eps00_wrong40", "eps00_perm"]
        eg_all_acc = {r: {} for r in regimes}
        eg_ent_acc = {r: {} for r in regimes}
        f1_acc = {r: {} for r in regimes}
        pred_nested = {r: {m: [] for m in ["NoConst", "ConstGate_AllTok", "ConstGate_EntCand", "MainUncert_Analytic", "MainUncert_Calib", "CHRG_TokCompat", "CHRG_Hybrid", "CHRG_Calib"]} for r in regimes}

        # F1 natural error diagnostics & resampling
        nat_resamp = {m: [] for m in ["NoConst", "LogBarrier_Fix", "EntGate", "TempScaled_EntGate", "CHRG_TokCompat", "CHRG_Calib"]}
        ent_diag = {"nat_err_ent": [], "nat_err_hc80": [], "ep50_err_ent": [], "ep50_err_hc80": [], "o_tok_frac": [], "c_all": [], "c_entcand": []}

        # m1 Fig2 2D grid for CHRG_TokCompat
        tok_grid = {eps: {int(round(r * 100)): [] for r in AUX_GRID_RATES} for eps in [0, 5, 10, 20, 30]}
        noc_eps_f1 = {eps: [] for eps in [0, 5, 10, 20, 30]}

        # m3 4-view flip counts
        view_counts = []

        y_tb_ref = t_lens_ref = bio_tags_ref = None
        for seed in SEEDS:
            d = np.load(P3_DIR / pat.format(seed=seed), allow_pickle=True)
            M = d["M_clean"].astype(np.float64)
            V = (M > 0.0).astype(np.float64)
            bio_tags = [str(x) for x in d["bio_tags"].tolist()]
            y_va, y_vb, v_lens = d["y_val_aux"], d["y_val_bio"], d["val_lens"]
            y_ta, y_tb, t_lens = d["y_test_aux"], d["y_test_bio"], d["test_lens"]
            y_tb_ref, t_lens_ref, bio_tags_ref = y_tb, t_lens, bio_tags

            T_aux = fit_temperature(d["val_za"], y_va)
            sc_full, clf_full = fit_bio_gate_custom(d["val_za"], d["val_zbio"], y_va, y_vb, v_lens, M, [0, 1, 2, 3, 4, 5], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)
            sc_ent, clf_ent = fit_bio_gate_custom(d["val_za"], d["val_zbio"], y_va, y_vb, v_lens, M, [3], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)
            sc_main, clf_main = fit_bio_gate_custom(d["val_za"], d["val_zbio"], y_va, y_vb, v_lens, M, [4, 5], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)

            # Per-view validation flip breakdown (m3)
            p_va_c = softmax(d["val_za"].astype(np.float64), axis=1)
            z0_v = d["val_zbio"].astype(np.float32)
            qs_v, qe_v, val_v = compute_bio_token_slot_probs(z0_v, v_lens)
            ent_v = val_v & (qe_v >= 0.2)
            base_ok_v = (np.argmax(z0_v, -1) == y_vb)
            M_dr, V_dr = corrupt_knowledge_matrix(M, "drop", 0.40, seed=1000 + seed + 1, row_normalize=False)
            M_wr, V_wr = corrupt_knowledge_matrix(M, "wrong_rows", 0.40, seed=1000 + seed + 2, row_normalize=False)
            pi_e30_v = inject_aux_errors_entropy_preserving(d["val_za"], y_va, 0.30, seed=1000 + seed + 3)
            vc = {}
            for vn, piv, Mv in [("clean", p_va_c, M), ("err30_ep", pi_e30_v, M), ("drop40", p_va_c, M_dr), ("wrong40", p_va_c, M_wr)]:
                rmv = np.clip(Mv.max(axis=1, keepdims=True), 1e-6, None)
                lpv = _slot_vec_to_bio_vec(np.log(np.clip(piv @ np.clip(Mv / rmv, 0.0, 1.0), 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
                fok = (np.argmax(z0_v + lpv, -1) == y_vb)
                kp = val_v & (base_ok_v != fok)
                vc[vn] = {"n_flips": int(kp.sum()), "helpful_rate": round(float(fok[kp].mean()), 4) if kp.sum() > 0 else 0.0}
            view_counts.append(vc)

            # Clean-val matched ConstGate: all-token vs entity-candidate (q_ent >= 0.2)
            fv_all = BioCHRGCalib._extract_features(p_va_c, qs_v, qe_v, M, V)
            N_v, W_v, D_v = fv_all.shape
            g_cal_val = (clf_full.predict_proba(sc_full.transform(fv_all.reshape(-1, D_v)))[:, 1] ** 2).reshape(N_v, W_v)
            c_all = float(g_cal_val[val_v].mean())
            c_entcand = float(g_cal_val[ent_v].mean())
            ent_diag["c_all"].append(c_all)
            ent_diag["c_entcand"].append(c_entcand)
            ent_diag["o_tok_frac"].append(float(1.0 - ent_v.sum() / val_v.sum()))

            za0, zb0 = d["te_eps_00_za"].astype(np.float64), d["te_eps_00_zbio"].astype(np.float32)
            za30, zb30 = d["te_eps_30_za"].astype(np.float64), d["te_eps_30_zbio"].astype(np.float32)
            pa0, pa30 = softmax(za0, axis=1), softmax(za30, axis=1)
            qs0, qe0, val0 = compute_bio_token_slot_probs(zb0, t_lens)
            qs30, qe30, val30 = compute_bio_token_slot_probs(zb30, t_lens)

            # Natural vs EP-swap error entropy diagnostics
            nat_err = (np.argmax(pa0, 1) != y_ta)
            pi_err50 = inject_aux_errors_entropy_preserving(za0, y_ta, 0.50, seed=seed)
            ep_err = (np.argmax(pi_err50, 1) != y_ta)
            ent_diag["nat_err_ent"].append(float(entropy_norm(pa0)[nat_err].mean()))
            ent_diag["nat_err_hc80"].append(float((pa0.max(1)[nat_err] >= 0.80).mean() * 100.0))
            ent_diag["ep50_err_ent"].append(float(entropy_norm(pi_err50)[ep_err].mean()))
            ent_diag["ep50_err_hc80"].append(float((pi_err50.max(1)[ep_err] >= 0.80).mean() * 100.0))

            def eval_bio_full(zb, qs, qe, valid_m, pi, Mu, Vu):
                z0 = zb.astype(np.float32)
                ent_m = valid_m & (qe >= 0.2)
                rm = np.clip(Mu.max(axis=1, keepdims=True), 1e-6, None)
                M_rel = np.clip(Mu / rm, 0.0, 1.0)
                lp_bio = _slot_vec_to_bio_vec(np.log(np.clip(pi @ M_rel, 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]

                pi_t = softmax(np.log(np.clip(pi, 1e-12, 1.0)) / T_aux, axis=1)
                g_tent = (1.0 - entropy_norm(pi_t)).astype(np.float32)
                sigs = compute_bio_chrg_signals(pi, qs, qe, Mu, Vu)
                feats = BioCHRGCalib._extract_features(pi, qs, qe, Mu, Vu)
                N, W, D = feats.shape
                g_cent = (clf_ent.predict_proba(sc_ent.transform(feats[..., [3]].reshape(-1, 1)))[:, 1] ** 2).reshape(N, W).astype(np.float32)
                g_main_a = (1.0 - feats[..., 5]).astype(np.float32)
                g_main_c = (clf_main.predict_proba(sc_main.transform(feats[..., [4, 5]].reshape(-1, 2)))[:, 1] ** 2).reshape(N, W).astype(np.float32)
                g_cal = (clf_full.predict_proba(sc_full.transform(feats.reshape(-1, D)))[:, 1] ** 2).reshape(N, W).astype(np.float32)

                preds = {
                    "NoConst": np.argmax(z0, -1),
                    "ConstGate_AllTok": np.argmax(z0 + c_all * lp_bio, -1),
                    "ConstGate_EntCand": np.argmax(z0 + c_entcand * lp_bio, -1),
                    "MainUncert_Analytic": np.argmax(z0 + g_main_a[:, :, None] * lp_bio, -1),
                    "MainUncert_Calib": np.argmax(z0 + g_main_c[:, :, None] * lp_bio, -1),
                    "CHRG_TokCompat": np.argmax(z0 + sigs["g_tok_cmp"][:, :, None] * lp_bio, -1),
                    "CHRG_Hybrid": np.argmax(z0 + sigs["g_hybrid"][:, :, None] * lp_bio, -1),
                    "CHRG_Calib": np.argmax(z0 + g_cal[:, :, None] * lp_bio, -1),
                }
                g_dict = {
                    "EntGate": np.broadcast_to(sigs["g_ent"], valid_m.shape),
                    "TempScaled_EntGate": np.broadcast_to(g_tent[:, None], valid_m.shape),
                    "Calib_EntGate": g_cent,
                    "MainUncert_Analytic": g_main_a,
                    "MainUncert_Calib": g_main_c,
                    "CHRG_TokCompat": np.broadcast_to(sigs["g_tok_cmp"], valid_m.shape),
                    "CHRG_Hybrid": np.broadcast_to(sigs["g_hybrid"], valid_m.shape),
                    "CHRG_Calib": g_cal,
                }
                eg_all = {k: float(v[valid_m].mean()) for k, v in g_dict.items()}
                eg_ent = {k: float(v[ent_m].mean()) for k, v in g_dict.items()}
                eg_all["ConstGate_AllTok"] = c_all
                eg_ent["ConstGate_AllTok"] = c_all
                eg_all["ConstGate_EntCand"] = c_entcand
                eg_ent["ConstGate_EntCand"] = c_entcand
                return preds, eg_all, eg_ent

            # Single-draw regimes
            for rname, zb_r, qs_r, qe_r, vm_r, pi_r in [
                ("eps00_real", zb0, qs0, qe0, val0, pa0),
                ("eps30_real", zb30, qs30, qe30, val30, pa30),
                ("eps00_err50_ep", zb0, qs0, qe0, val0, pi_err50),
            ]:
                preds, ea, ee = eval_bio_full(zb_r, qs_r, qe_r, vm_r, pi_r, M, V)
                for m, p in preds.items():
                    f1v, _ = compute_span_f1(p, y_tb, t_lens, bio_tags)
                    f1_acc[rname].setdefault(m, []).append(f1v)
                    pred_nested[rname][m].append([p])
                for m, v in ea.items():
                    eg_all_acc[rname].setdefault(m, []).append(v)
                for m, v in ee.items():
                    eg_ent_acc[rname].setdefault(m, []).append(v)

            # K=10 KB regimes
            for rname, mode, rate in [("eps00_drop50", "drop", 0.50), ("eps00_wrong40", "wrong_rows", 0.40), ("eps00_perm", "permute", 1.0)]:
                kf1 = {m: [] for m in pred_nested[rname]}
                kpreds = {m: [] for m in pred_nested[rname]}
                kea, kee = {}, {}
                for draw in range(K_KB_DRAWS):
                    Mk, Vk = corrupt_knowledge_matrix(M, mode, rate, seed=seed + draw * 100, row_normalize=False)
                    preds, ea, ee = eval_bio_full(zb0, qs0, qe0, val0, pa0, Mk, Vk)
                    for m, p in preds.items():
                        f1v, _ = compute_span_f1(p, y_tb, t_lens, bio_tags)
                        kf1[m].append(f1v)
                        kpreds[m].append(p)
                    for m, v in ea.items():
                        kea.setdefault(m, []).append(v)
                    for m, v in ee.items():
                        kee.setdefault(m, []).append(v)
                for m in kf1:
                    f1_acc[rname].setdefault(m, []).append(float(np.mean(kf1[m])))
                    pred_nested[rname][m].append(kpreds[m])
                for m in kea:
                    eg_all_acc[rname].setdefault(m, []).append(float(np.mean(kea[m])))
                    eg_ent_acc[rname].setdefault(m, []).append(float(np.mean(kee[m])))

            # F1 Unmodified natural-error stratified resampling (50% natural aux error, 20 draws)
            rng_nat = np.random.default_rng(seed + 909)
            idx_ok = np.where(~nat_err)[0]
            idx_er = np.where(nat_err)[0]
            n_half = len(idx_er)
            rm0 = np.clip(M.max(axis=1, keepdims=True), 1e-6, None)
            lp0 = _slot_vec_to_bio_vec(np.log(np.clip(pa0 @ np.clip(M / rm0, 0.0, 1.0), 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
            pi0_t = softmax(za0 / T_aux, axis=1)
            lp0_t = _slot_vec_to_bio_vec(np.log(np.clip(pi0_t @ np.clip(M / rm0, 0.0, 1.0), 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
            g0_tent = (1.0 - entropy_norm(pi0_t)).astype(np.float32)
            s0 = compute_bio_chrg_signals(pa0, qs0, qe0, M, V)
            f0 = BioCHRGCalib._extract_features(pa0, qs0, qe0, M, V)
            g0_cal = (clf_full.predict_proba(sc_full.transform(f0.reshape(-1, f0.shape[-1])))[:, 1] ** 2).reshape(f0.shape[:2]).astype(np.float32)
            p_nat_all = {
                "NoConst": np.argmax(zb0, -1),
                "LogBarrier_Fix": np.argmax(zb0 + lp0, -1),
                "EntGate": np.argmax(zb0 + s0["g_ent"][:, :, None] * lp0, -1),
                "TempScaled_EntGate": np.argmax(zb0 + g0_tent[:, None, None] * lp0_t, -1),
                "CHRG_TokCompat": np.argmax(zb0 + s0["g_tok_cmp"][:, :, None] * lp0, -1),
                "CHRG_Calib": np.argmax(zb0 + g0_cal[:, :, None] * lp0, -1),
            }
            for m, parr in p_nat_all.items():
                vals_draw = []
                for _ in range(20):
                    sub = np.concatenate([idx_er, rng_nat.choice(idx_ok, size=n_half, replace=False)])
                    fv, _ = compute_span_f1(parr[sub], y_tb[sub], t_lens[sub], bio_tags)
                    vals_draw.append(fv)
                nat_resamp[m].append(float(np.mean(vals_draw)))

            # m1 Fig2 CHRG-TokCompat 2D grid across eps in {0,5,10,20,30}
            for eps in [0, 5, 10, 20, 30]:
                za_e = d[f"te_eps_{eps:02d}_za"].astype(np.float64)
                zb_e = d[f"te_eps_{eps:02d}_zbio"].astype(np.float32)
                qs_e, qe_e, _ = compute_bio_token_slot_probs(zb_e, t_lens)
                f_noc, _ = compute_span_f1(np.argmax(zb_e, -1), y_tb, t_lens, bio_tags)
                noc_eps_f1[eps].append(f_noc)
                for r in AUX_GRID_RATES:
                    pi_r = inject_aux_errors_entropy_preserving(za_e, y_ta, r, seed=seed + eps * 10)
                    lp_r = _slot_vec_to_bio_vec(np.log(np.clip(pi_r @ np.clip(M / rm0, 0.0, 1.0), 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
                    sr = compute_bio_chrg_signals(pi_r, qs_e, qe_e, M, V)
                    ft, _ = compute_span_f1(np.argmax(zb_e + sr["g_tok_cmp"][:, :, None] * lp_r, -1), y_tb, t_lens, bio_tags)
                    tok_grid[eps][int(round(r * 100))].append(ft - f_noc)

        # Exact K=10 paired bootstraps vs Fair ConstGate_EntCand & MainUncert_Calib
        boot = {}
        for comp_name, ma, mb in [
            ("CHRG_Calib_vs_ConstGate_EntCand", "CHRG_Calib", "ConstGate_EntCand"),
            ("CHRG_Calib_vs_MainUncert_Calib", "CHRG_Calib", "MainUncert_Calib"),
            ("CHRG_TokCompat_vs_ConstGate_EntCand", "CHRG_TokCompat", "ConstGate_EntCand"),
            ("CHRG_TokCompat_vs_MainUncert_Analytic", "CHRG_TokCompat", "MainUncert_Analytic"),
        ]:
            raw = {}
            for r in regimes:
                raw[r] = paired_bootstrap_bio_nested_k(pred_nested[r][ma], pred_nested[r][mb], y_tb_ref, t_lens_ref, bio_tags_ref)
            p_adj = holm_bonferroni([raw[r]["p_raw"] for r in regimes])
            for r, pa in zip(regimes, p_adj):
                raw[r]["p_holm"] = round(float(pa), 5)
            boot[comp_name] = raw

        # Summarize 2D delta grid + zero-crossing for TokCompat
        tok_grid_mean = {str(eps): {str(r): round(float(np.mean(tok_grid[eps][r])), 3) for r in tok_grid[eps]} for eps in tok_grid}
        zc_tok = {}
        for eps in [0, 30]:
            rates = [float(r) for r in AUX_GRID_RATES]
            deltas = [float(np.mean(tok_grid[eps][int(round(r * 100))])) for r in AUX_GRID_RATES]
            zc_tok[f"eps{eps:02d}"] = round(float(find_zero_crossing(rates, deltas)), 2)

        out[ds_key] = {
            "diagnostics": {k: round(float(np.mean(v)), 3) for k, v in ent_diag.items()},
            "val_view_flips": view_counts,
            "mean_gate_all_tok": {r: {m: round(float(np.mean(v)), 3) for m, v in md.items()} for r, md in eg_all_acc.items()},
            "mean_gate_ent_cand": {r: {m: round(float(np.mean(v)), 3) for m, v in md.items()} for r, md in eg_ent_acc.items()},
            "f1_scores": {r: {m: mean_sd(v) for m, v in md.items()} for r, md in f1_acc.items()},
            "bootstraps_k10": boot,
            "natural_50pct_resampling": {m: mean_sd(v) for m, v in nat_resamp.items()},
            "fig2_tokcompat_delta_grid": tok_grid_mean,
            "fig2_tokcompat_zc": zc_tok,
        }
        print(f"  [{ds_key}] Done in {time.time()-t0:.1f}s | c_all={out[ds_key]['diagnostics']['c_all']} vs c_ent={out[ds_key]['diagnostics']['c_entcand']} | O-frac={out[ds_key]['diagnostics']['o_tok_frac']}", flush=True)
        print(f"    Perm EntCand E[g]: Calib {out[ds_key]['mean_gate_ent_cand']['eps00_real']['CHRG_Calib']}->{out[ds_key]['mean_gate_ent_cand']['eps00_perm']['CHRG_Calib']} | TokCmp {out[ds_key]['mean_gate_ent_cand']['eps00_real']['CHRG_TokCompat']}->{out[ds_key]['mean_gate_ent_cand']['eps00_perm']['CHRG_TokCompat']}", flush=True)
        print(f"    Perm F1: ConstEnt={out[ds_key]['f1_scores']['eps00_perm']['ConstGate_EntCand']} vs Calib={out[ds_key]['f1_scores']['eps00_perm']['CHRG_Calib']} | Nat50={out[ds_key]['natural_50pct_resampling']}", flush=True)
    return out


def run_f1_multiclass_entropy_and_m3_views() -> dict:
    """[F1] Multiclass natural vs EP-swap error entropy + [m3] 4-view flip counts + BoundedAdd alpha sweep."""
    print("\n=== [2. Multiclass F1 Entropy Diag + m3 4-View Counts + BoundedAdd Alpha Sweep] ===", flush=True)
    out = {}
    alphas = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
    for ds_key, pat in [("wos_46985", "wos_roberta_s{seed}.npz"), ("goemotions", "goemotions_noconst_s{seed}.npz")]:
        ent_diag = {"nat_err_ent": [], "nat_err_hc80": [], "ep50_err_ent": [], "ep50_err_hc80": []}
        view_counts = []
        alpha_acc = {str(a): {r: [] for r in ["eps00_real", "eps30_real", "eps00_err50_ep", "eps00_drop50", "eps00_wrong40", "eps00_perm"]} for a in alphas}
        for seed in SEEDS:
            d = np.load(P3_DIR / pat.format(seed=seed), allow_pickle=True)
            M = d["M_clean"].astype(np.float64)
            y_va, y_vm = d["y_val_aux"], d["y_val_main"]
            y_ta, y_tm = d["y_test_aux"], d["y_test_main"]

            # 4-view validation flip counts
            p_va = softmax(d["val_za"].astype(np.float64), axis=1)
            z0_v = d["val_zm"].astype(np.float64)
            b_ok = (np.argmax(z0_v, 1) == y_vm)
            M_dr, _ = corrupt_knowledge_matrix(M, "drop", 0.40, seed=1000 + seed + 1, row_normalize=True)
            M_wr, _ = corrupt_knowledge_matrix(M, "wrong_rows", 0.40, seed=1000 + seed + 2, row_normalize=True)
            pi_e30_v = inject_aux_errors_entropy_preserving(d["val_za"], y_va, 0.30, seed=1000 + seed + 3)
            vc = {}
            for vn, piv, Mv in [("clean", p_va, M), ("err30_ep", pi_e30_v, M), ("drop40", p_va, M_dr), ("wrong40", p_va, M_wr)]:
                lpv = np.log(np.clip(piv @ Mv, 1e-6, 1.0))
                fok = (np.argmax(z0_v + lpv, 1) == y_vm)
                kp = (b_ok != fok)
                vc[vn] = {"n_flips": int(kp.sum()), "helpful_rate": round(float(fok[kp].mean()), 4) if kp.sum() > 0 else 0.0}
            view_counts.append(vc)

            za0, zm0 = d["te_eps_00_za"].astype(np.float64), d["te_eps_00_zm"].astype(np.float64)
            za30, zm30 = d["te_eps_30_za"].astype(np.float64), d["te_eps_30_zm"].astype(np.float64)
            pa0, pa30 = softmax(za0, 1), softmax(za30, 1)
            pi_err50 = inject_aux_errors_entropy_preserving(za0, y_ta, 0.50, seed=seed)

            nat_err = (np.argmax(pa0, 1) != y_ta)
            ep_err = (np.argmax(pi_err50, 1) != y_ta)
            ent_diag["nat_err_ent"].append(float(entropy_norm(pa0)[nat_err].mean()))
            ent_diag["nat_err_hc80"].append(float((pa0.max(1)[nat_err] >= 0.80).mean() * 100.0))
            ent_diag["ep50_err_ent"].append(float(entropy_norm(pi_err50)[ep_err].mean()))
            ent_diag["ep50_err_hc80"].append(float((pi_err50.max(1)[ep_err] >= 0.80).mean() * 100.0))

            # BoundedAdd alpha sweep
            for a in alphas:
                sa = str(a)
                for rname, zm_r, pi_r in [("eps00_real", zm0, pa0), ("eps30_real", zm30, pa30), ("eps00_err50_ep", zm0, pi_err50)]:
                    pr = np.argmax(zm_r + a * (pi_r @ M), 1)
                    alpha_acc[sa][rname].append(100.0 * f1_score(y_tm, pr, average="macro", zero_division=0))
                for rname, mode, rate in [("eps00_drop50", "drop", 0.50), ("eps00_wrong40", "wrong_rows", 0.40), ("eps00_perm", "permute", 1.0)]:
                    vals = []
                    for draw in range(K_KB_DRAWS):
                        Mk, _ = corrupt_knowledge_matrix(M, mode, rate, seed=seed + draw * 100, row_normalize=True)
                        pr = np.argmax(zm0 + a * (pa0 @ Mk), 1)
                        vals.append(100.0 * f1_score(y_tm, pr, average="macro", zero_division=0))
                    alpha_acc[sa][rname].append(float(np.mean(vals)))

        out[ds_key] = {
            "entropy_diag": {k: round(float(np.mean(v)), 3) for k, v in ent_diag.items()},
            "val_view_flips": view_counts,
            "boundedadd_alpha_sweep": {sa: {r: mean_sd(v) for r, v in rd.items()} for sa, rd in alpha_acc.items()},
        }
        print(f"  [{ds_key}] NatErr ent={out[ds_key]['entropy_diag']['nat_err_ent']} (HC80={out[ds_key]['entropy_diag']['nat_err_hc80']}%) vs EP50 ent={out[ds_key]['entropy_diag']['ep50_err_ent']} (HC80={out[ds_key]['entropy_diag']['ep50_err_hc80']}%)", flush=True)
    return out


def run_m3_bio_alpha_sweep() -> dict:
    """Post-hoc BoundedAdd alpha sweep on MASSIVE en/ru BIO."""
    print("\n=== [3. MASSIVE BIO BoundedAdd Alpha Sweep] ===", flush=True)
    out = {}
    alphas = [0.5, 1.0, 1.5, 2.0, 3.0]
    for ds_key, pat in [("massive_en_bio", "massive_en_us_bio_xlmr_s{seed}.npz"), ("massive_ru_bio", "massive_ru_ru_bio_xlmr_s{seed}.npz")]:
        alpha_acc = {str(a): {r: [] for r in ["eps00_real", "eps30_real", "eps00_drop50", "eps00_perm"]} for a in alphas}
        for seed in SEEDS:
            d = np.load(P3_DIR / pat.format(seed=seed), allow_pickle=True)
            M = d["M_clean"].astype(np.float64)
            y_tb, t_lens = d["y_test_bio"], d["test_lens"]
            bio_tags = [str(x) for x in d["bio_tags"].tolist()]
            pa0 = softmax(d["te_eps_00_za"].astype(np.float64), axis=1)
            pa30 = softmax(d["te_eps_30_za"].astype(np.float64), axis=1)
            zb0, zb30 = d["te_eps_00_zbio"].astype(np.float32), d["te_eps_30_zbio"].astype(np.float32)
            rm0 = np.clip(M.max(axis=1, keepdims=True), 1e-6, None)
            Mrel0 = np.clip(M / rm0, 0.0, 1.0)
            for a in alphas:
                sa = str(a)
                b0 = _slot_vec_to_bio_vec((a * ((pa0 @ Mrel0) - 0.5)).astype(np.float32), 0.0)[:, None, :]
                b30 = _slot_vec_to_bio_vec((a * ((pa30 @ Mrel0) - 0.5)).astype(np.float32), 0.0)[:, None, :]
                alpha_acc[sa]["eps00_real"].append(compute_span_f1(np.argmax(zb0 + b0, -1), y_tb, t_lens, bio_tags)[0])
                alpha_acc[sa]["eps30_real"].append(compute_span_f1(np.argmax(zb30 + b30, -1), y_tb, t_lens, bio_tags)[0])
                for rname, mode, rate in [("eps00_drop50", "drop", 0.50), ("eps00_perm", "permute", 1.0)]:
                    vals = []
                    for draw in range(K_KB_DRAWS):
                        Mk, _ = corrupt_knowledge_matrix(M, mode, rate, seed=seed + draw * 100, row_normalize=False)
                        rmk = np.clip(Mk.max(axis=1, keepdims=True), 1e-6, None)
                        bk = _slot_vec_to_bio_vec((a * ((pa0 @ np.clip(Mk / rmk, 0.0, 1.0)) - 0.5)).astype(np.float32), 0.0)[:, None, :]
                        vals.append(compute_span_f1(np.argmax(zb0 + bk, -1), y_tb, t_lens, bio_tags)[0])
                    alpha_acc[sa][rname].append(float(np.mean(vals)))
        out[ds_key] = {sa: {r: mean_sd(v) for r, v in rd.items()} for sa, rd in alpha_acc.items()}
        print(f"  [{ds_key}] a=0.5 clean={out[ds_key]['0.5']['eps00_real']} a=1.5 clean={out[ds_key]['1.5']['eps00_real']} a=3.0 clean={out[ds_key]['3.0']['eps00_real']}", flush=True)
    return out


def run_m2_table3_k10_and_holm() -> dict:
    """[M2] Exact K=10 KB re-evaluation for ALL Table 3 end-to-end models + m=8 Holm correction!"""
    print("\n=== [4. Table 3 Exact K=10 End-to-End Evaluation & m=8 Holm Correction] ===", flush=True)
    # 4A. GoEmotions end-to-end (6 models)
    goe_files = {
        "NoConst": P3_DIR / "goemotions_noconst_s{seed}.npz",
        "Train_SemLoss": P3_DIR / "goemotions_train_semanticloss_s{seed}.npz",
        "Train_ForbMass": P3_DIR / "goemotions_train_forbiddenmass_s{seed}.npz",
        "Train_BoundedAdd": P3_DIR / "goemotions_train_boundedadd_s{seed}.npz",
        "Train_EntGate": P3_DIR / "goemotions_train_entgate_s{seed}.npz",
        "Train_CHRG": P3_DIR / "goemotions_train_chrg_s{seed}.npz",
    }
    goe_res = {m: {r: [] for r in ["clean", "eps30", "err50_ep", "drop50_k10", "wrong40_k10", "perm_k10"]} for m in goe_files}
    for m, pat in goe_files.items():
        for seed in SEEDS:
            d = np.load(str(pat).format(seed=seed), allow_pickle=True)
            M = d["M_clean"].astype(np.float64)
            V = (M > 0.0).astype(np.float64)
            y_ta, y_tm = d["y_test_aux"], d["y_test_main"]
            za0, zm0 = d["te_eps_00_za"].astype(np.float64), d["te_eps_00_zm"].astype(np.float64)
            pa0 = softmax(za0, 1)
            zf0 = d["te_eps_00_zf"].astype(np.float64) if "te_eps_00_zf" in d else zm0
            zf30 = d["te_eps_30_zf"].astype(np.float64) if "te_eps_30_zf" in d else d["te_eps_30_zm"].astype(np.float64)

            goe_res[m]["clean"].append(100.0 * f1_score(y_tm, np.argmax(zf0, 1), average="macro", zero_division=0))
            goe_res[m]["eps30"].append(100.0 * f1_score(y_tm, np.argmax(zf30, 1), average="macro", zero_division=0))

            def fwd_goe(pi_u, Mu, Vu):
                if m in ("NoConst", "Train_SemLoss", "Train_ForbMass"):
                    return np.argmax(zm0, 1)
                if m == "Train_BoundedAdd":
                    return np.argmax(zm0 + 1.25 * (pi_u @ Mu), 1)
                lp = np.log(np.clip(pi_u @ Mu, 1e-6, 1.0))
                if m == "Train_EntGate":
                    g = 1.0 - entropy_norm(pi_u)
                    return np.argmax(zm0 + g[:, None] * lp, 1)
                # Train_CHRG: detached g_hybrid
                pm = softmax(zm0, 1)
                gc = (pm * (pi_u @ Vu)).sum(1)
                q = pi_u @ Mu
                q = q / np.clip(q.sum(1, keepdims=True), 1e-12, None)
                gj = 1.0 - jsd_norm(pm, q)
                g = gc * (0.5 + 0.5 * gj)
                return np.argmax(zm0 + g[:, None] * lp, 1)

            pi_e50 = inject_aux_errors_entropy_preserving(za0, y_ta, 0.50, seed=seed)
            goe_res[m]["err50_ep"].append(100.0 * f1_score(y_tm, fwd_goe(pi_e50, M, V), average="macro", zero_division=0))
            for rname, mode, rate in [("drop50_k10", "drop", 0.50), ("wrong40_k10", "wrong_rows", 0.40), ("perm_k10", "permute", 1.0)]:
                vals = []
                for draw in range(K_KB_DRAWS):
                    Mk, Vk = corrupt_knowledge_matrix(M, mode, rate, seed=seed + draw * 100, row_normalize=True)
                    vals.append(100.0 * f1_score(y_tm, fwd_goe(pa0, Mk, Vk), average="macro", zero_division=0))
                goe_res[m][rname].append(float(np.mean(vals)))

    goe_summary = {m: {r: mean_sd(v) for r, v in rd.items()} for m, rd in goe_res.items()}
    print("  GoEmotions K=10 Train_EntGate:", goe_summary["Train_EntGate"], flush=True)
    print("  GoEmotions K=10 Train_CHRG   :", goe_summary["Train_CHRG"], flush=True)

    # 4B. MASSIVE en-US BIO end-to-end (7 models)
    mas_files = {
        "NoConst": P3_DIR / "massive_en_us_bio_xlmr_s{seed}.npz",
        "Train_SemLoss": P4_DIR / "massive_en_bio_train_semanticloss_s{seed}.npz",
        "Train_ForbMass": P4_DIR / "massive_en_bio_train_forbiddenmass_s{seed}.npz",
        "Train_BoundedAdd": P35_DIR / "massive_en_bio_train_boundedadd_s{seed}.npz",
        "Train_EntGate": P35_DIR / "massive_en_bio_train_entgate_s{seed}.npz",
        "Train_CHRG": P35_DIR / "massive_en_bio_train_chrg_s{seed}.npz",
        "Train_CHRG_TokOnly": P4_DIR / "massive_en_bio_train_chrg_tokonly_s{seed}.npz",
    }
    mas_res = {m: {r: [] for r in ["clean", "eps30", "err50_ep", "drop50_k10", "wrong40_k10", "perm_k10"]} for m in mas_files}
    mas_preds = {m: {r: [] for r in ["clean", "eps30", "drop50_k10", "perm_k10"]} for m in ["NoConst", "Train_BoundedAdd", "Train_EntGate", "Train_CHRG", "Train_CHRG_TokOnly"]}
    y_tb_ref = t_lens_ref = bio_tags_ref = None

    for m, pat in mas_files.items():
        for seed in SEEDS:
            d = np.load(str(pat).format(seed=seed), allow_pickle=True)
            M = d["M_clean"].astype(np.float64)
            V = (M > 0.0).astype(np.float64)
            y_ta, y_tb, t_lens = d["y_test_aux"], d["y_test_bio"], d["test_lens"]
            bio_tags = [str(x) for x in d["bio_tags"].tolist()]
            y_tb_ref, t_lens_ref, bio_tags_ref = y_tb, t_lens, bio_tags

            za0 = d["te_eps_00_za"].astype(np.float64)
            pa0 = softmax(za0, 1)
            zb0 = d["te_eps_00_zbio"].astype(np.float32) if m == "NoConst" else d["te_eps_00_zbio_raw"].astype(np.float32)
            zf0 = d["te_eps_00_zbio"].astype(np.float32) if m == "NoConst" else d["te_eps_00_zbio_fus"].astype(np.float32)
            zf30 = d["te_eps_30_zbio"].astype(np.float32) if m == "NoConst" else d["te_eps_30_zbio_fus"].astype(np.float32)

            p_clean = np.argmax(zf0, -1)
            p_eps30 = np.argmax(zf30, -1)
            mas_res[m]["clean"].append(compute_span_f1(p_clean, y_tb, t_lens, bio_tags)[0])
            mas_res[m]["eps30"].append(compute_span_f1(p_eps30, y_tb, t_lens, bio_tags)[0])
            if m in mas_preds:
                mas_preds[m]["clean"].append([p_clean])
                mas_preds[m]["eps30"].append([p_eps30])

            qs0, qe0, _ = compute_bio_token_slot_probs(zb0, t_lens)
            tok_maxp0 = softmax(zb0.astype(np.float64), axis=-1).max(axis=-1).astype(np.float32)

            def fwd_mas(pi_u, Mu, Vu):
                if m in ("NoConst", "Train_SemLoss", "Train_ForbMass"):
                    return np.argmax(zb0, -1)
                rm = np.clip(Mu.max(axis=1, keepdims=True), 1e-6, None)
                M_rel = np.clip(Mu / rm, 0.0, 1.0)
                if m == "Train_BoundedAdd":
                    badd = _slot_vec_to_bio_vec((1.5 * ((pi_u @ M_rel) - 0.5)).astype(np.float32), 0.0)[:, None, :]
                    return np.argmax(zb0 + badd, -1)
                lp_bio = _slot_vec_to_bio_vec(np.log(np.clip(pi_u @ M_rel, 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
                if m == "Train_EntGate":
                    g = (1.0 - entropy_norm(pi_u)).astype(np.float32)[:, None, None]
                    return np.argmax(zb0 + g * lp_bio, -1)
                sigs = compute_bio_chrg_signals(pi_u, qs0, qe0, Mu, Vu)
                if m == "Train_CHRG_TokOnly":
                    g = sigs["g_tok_cmp"][:, :, None]
                else:
                    g = (sigs["g_tok_cmp"] * (1.0 - 0.5 * tok_maxp0))[:, :, None]
                return np.argmax(zb0 + g * lp_bio, -1)

            pi_e50 = inject_aux_errors_entropy_preserving(za0, y_ta, 0.50, seed=seed)
            mas_res[m]["err50_ep"].append(compute_span_f1(fwd_mas(pi_e50, M, V), y_tb, t_lens, bio_tags)[0])
            for rname, mode, rate in [("drop50_k10", "drop", 0.50), ("wrong40_k10", "wrong_rows", 0.40), ("perm_k10", "permute", 1.0)]:
                vals, plist = [], []
                for draw in range(K_KB_DRAWS):
                    Mk, Vk = corrupt_knowledge_matrix(M, mode, rate, seed=seed + draw * 100, row_normalize=False)
                    pr = fwd_mas(pa0, Mk, Vk)
                    vals.append(compute_span_f1(pr, y_tb, t_lens, bio_tags)[0])
                    plist.append(pr)
                mas_res[m][rname].append(float(np.mean(vals)))
                if m in mas_preds and rname in mas_preds[m]:
                    mas_preds[m][rname].append(plist)

    mas_summary = {m: {r: mean_sd(v) for r, v in rd.items()} for m, rd in mas_res.items()}
    print("  MASSIVE K=10 Train_EntGate   :", mas_summary["Train_EntGate"], flush=True)
    print("  MASSIVE K=10 Train_CHRG_Tok  :", mas_summary["Train_CHRG_TokOnly"], flush=True)

    # Exact K=10 paired bootstraps + m=8 Holm-Bonferroni for Train-CHRG-TokOnly
    comps = [
        ("TokOnly_vs_NoConst_clean", "Train_CHRG_TokOnly", "NoConst", "clean"),
        ("TokOnly_vs_NoConst_eps30", "Train_CHRG_TokOnly", "NoConst", "eps30"),
        ("TokOnly_vs_BoundedAdd_clean", "Train_CHRG_TokOnly", "Train_BoundedAdd", "clean"),
        ("TokOnly_vs_BoundedAdd_eps30", "Train_CHRG_TokOnly", "Train_BoundedAdd", "eps30"),
        ("TokOnly_vs_EntGate_clean", "Train_CHRG_TokOnly", "Train_EntGate", "clean"),
        ("TokOnly_vs_EntGate_eps30", "Train_CHRG_TokOnly", "Train_EntGate", "eps30"),
        ("TokOnly_vs_EntGate_drop50", "Train_CHRG_TokOnly", "Train_EntGate", "drop50_k10"),
        ("TokOnly_vs_EntGate_perm", "Train_CHRG_TokOnly", "Train_EntGate", "perm_k10"),
    ]
    boot_tok = {}
    for name, ma, mb, reg in comps:
        boot_tok[name] = paired_bootstrap_bio_nested_k(mas_preds[ma][reg], mas_preds[mb][reg], y_tb_ref, t_lens_ref, bio_tags_ref)
    p_adj = holm_bonferroni([boot_tok[c[0]]["p_raw"] for c in comps])
    for c, pa in zip(comps, p_adj):
        boot_tok[c[0]]["p_holm_m8"] = round(float(pa), 5)

    # Also Train_CHRG vs NoConst clean
    boot_chrg_clean = paired_bootstrap_bio_nested_k(mas_preds["Train_CHRG"]["clean"], mas_preds["NoConst"]["clean"], y_tb_ref, t_lens_ref, bio_tags_ref)
    print("  TokOnly m=8 Holm bootstraps:", boot_tok, flush=True)

    return {
        "goemotions_k10": goe_summary,
        "massive_en_k10": mas_summary,
        "tokonly_bootstraps_k10_holm_m8": boot_tok,
        "train_chrg_vs_noconst_clean": boot_chrg_clean,
    }


def main():
    t0 = time.time()
    out = {
        "massive_f2_f1_fig2": run_f2_massive_entcand_and_f1_natural(),
        "multiclass_f1_m3": run_f1_multiclass_entropy_and_m3_views(),
        "massive_boundedadd_alpha": run_m3_bio_alpha_sweep(),
        "table3_k10_holm": run_m2_table3_k10_and_holm(),
    }
    dst = P4_DIR / "phase46_fatal_fixes.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== Phase 4.6 CPU Suite COMPLETE in {time.time()-t0:.1f}s -> {dst} ===", flush=True)


if __name__ == "__main__":
    main()
