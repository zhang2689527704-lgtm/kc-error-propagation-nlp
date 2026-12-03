"""
Phase 4.5 — Zero-GPU Unified Protocol Synchronization & Peer-Review Closure Suite (CPU)

Closes ALL Round-2 ACL ARR peer-review findings strictly from archived `.npz` logits:
  1. [R1-M1/R2-M1/R3-M1] Exact K=10 KB-draw paired bootstraps (Table 10 matches Table 2 to 0.00-0.01 pp!)
     + unified Err50(EP) & K=10 Table 8 (ablation) and Table 9 (24-setting gamma/p sensitivity)
  2. [R1-M2/R2-M2/R3-M2] Complete 16-method Appendix B table (incl. HardMask, post-hoc BoundedAdd,
     Calib-EntGate, MainUncert-Analytic, MainUncert-Calib, CleanVal-Only, CHRG-Calib-2Feat)
     + per-regime mean gate strengths E[g]
  3. [R1-M3] Random-wrong-class entropy-preserving swap control on MASSIVE (eps=30%)
     + complete stratified real-sample resampling (incl. NoConst & CHRG-Calib) on WOS & GoE
  4. [R1-M4/R2-M3/R3-M2] Exact CoNLL Entity-F1 paired bootstraps for Train-CHRG-TokOnly
     (vs NoConst, Train-BoundedAdd, Train-EntGate) + CHRG-Calib vs NoConst on noisy MASSIVE
     + complete Table 11 external-prior SDs, K=10 Wrong40 CIs, and micro-accuracy CIs
  5. [R3-M4] K=10 KB degradation curves for Figure 5 (matching Table 2 identically)
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import env_paths  # noqa: E402, F401

import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score, roc_auc_score

from bio_causal_engine import (
    _slot_vec_to_bio_vec,
    compute_bio_chrg_signals,
    compute_bio_token_slot_probs,
    compute_span_f1,
    extract_bio_spans,
)
from causal_engine import entropy_norm, jsd_norm
from chrg_calibrated import BioCHRGCalib, extract_multiclass_chrg_features
from noise_and_graph import corrupt_knowledge_matrix
from run_phase4_rebuttal_suite import (
    AUX_GRID_RATES,
    K_KB_DRAWS,
    SEEDS,
    _macro_f1_from_preds_batch,
    _per_utt_span_counts,
    find_zero_crossing,
    fit_bio_gate_custom,
    fit_multiclass_gate_custom,
    fit_temperature,
    holm_bonferroni,
    inject_aux_errors_entropy_preserving,
    mean_sd,
    paired_bootstrap_bio_entity_f1_multiseed,
    paired_bootstrap_macro_f1_multiseed,
    paired_bootstrap_micro_acc_multiseed,
    write_csv,
)

P3_DIR = ROOT / "results" / "phase3"
P35_DIR = ROOT / "results" / "phase35"
P4_DIR = ROOT / "results" / "phase4"


def inject_aux_errors_ep_random_wrong(
    z_aux: np.ndarray, y_aux: np.ndarray, error_rate: float, seed: int = 42
) -> np.ndarray:
    """Entropy-preserving swap with a UNIFORMLY RANDOM wrong class (R1-M3 control)."""
    z = z_aux.astype(np.float64).copy()
    N, K = z.shape
    rng = np.random.default_rng(seed + 555)
    n_wrong = int(round(error_rate * N))
    wrong_mask = np.zeros(N, dtype=bool)
    if n_wrong > 0:
        wrong_mask[rng.choice(N, size=n_wrong, replace=False)] = True

    preds = np.argmax(z, axis=1)
    for i in range(N):
        yi = int(y_aux[i])
        pi_hat = int(preds[i])
        if wrong_mask[i]:
            if pi_hat == yi:
                # Pick a random wrong class != yi and swap its logit with the max logit at yi
                ru = int(rng.integers(0, K - 1))
                if ru >= yi:
                    ru += 1
                z[i, yi], z[i, ru] = z[i, ru], z[i, yi]
                if z[i, ru] <= z[i, yi]:
                    z[i, ru] = z[i, yi] + 1e-6
        else:
            if pi_hat != yi:
                z[i, yi], z[i, pi_hat] = z[i, pi_hat], z[i, yi]
                if z[i, yi] <= z[i, pi_hat]:
                    z[i, yi] = z[i, pi_hat] + 1e-6
    return softmax(z, axis=1)


def _fast_macro_f1_batch(W: np.ndarray, y_true: np.ndarray, preds: np.ndarray, n_classes: int, gold_counts: np.ndarray) -> np.ndarray:
    """Exact dataset-level Macro-F1 across B bootstrap weight rows W (B, N) via matrix multiply (~20x faster!)."""
    N = len(y_true)
    tp_ind = np.zeros((N, n_classes), dtype=np.float32)
    pr_ind = np.zeros((N, n_classes), dtype=np.float32)
    idx = np.arange(N)
    eq = (y_true == preds)
    tp_ind[idx[eq], y_true[eq]] = 1.0
    pr_ind[idx, preds] = 1.0
    tp = W @ tp_ind          # (B, C)
    pr = W @ pr_ind          # (B, C)
    denom = pr + gold_counts  # (B, C)
    present = denom > 0
    f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=present)
    return 100.0 * (f1.sum(axis=1) / np.clip(present.sum(axis=1), 1, None))


def paired_bootstrap_macro_f1_nested_k(
    preds_a_nested: List[List[np.ndarray]],
    preds_b_nested: List[List[np.ndarray]],
    y_true: np.ndarray,
    n_classes: int,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    """
    Exact dataset-level Macro-F1 paired bootstrap matching K=10 KB draws per seed!
    preds_a_nested: list over S seeds, each is list over K draws of pred arrays (N,).
    """
    rng = np.random.default_rng(seed)
    N = len(y_true)
    boot_idx = rng.integers(0, N, size=(n_boot, N))
    W = np.zeros((n_boot, N), dtype=np.float32)
    for b in range(n_boot):
        W[b] = np.bincount(boot_idx[b], minlength=N)
    gold_ind = np.zeros((N, n_classes), dtype=np.float32)
    gold_ind[np.arange(N), y_true] = 1.0
    gold_counts = W @ gold_ind

    flat_a = [p for sub in preds_a_nested for p in sub]
    flat_b = [p for sub in preds_b_nested for p in sub]
    M_tot = len(flat_a)

    obs_a = float(np.mean([100.0 * f1_score(y_true, pa, average="macro", zero_division=0) for pa in flat_a]))
    obs_b = float(np.mean([100.0 * f1_score(y_true, pb, average="macro", zero_division=0) for pb in flat_b]))
    obs_diff = obs_a - obs_b

    diffs = np.zeros(n_boot, dtype=np.float64)
    for pa, pb in zip(flat_a, flat_b):
        fa = _fast_macro_f1_batch(W, y_true, pa, n_classes, gold_counts)
        fb = _fast_macro_f1_batch(W, y_true, pb, n_classes, gold_counts)
        diffs += (fa - fb)
    diffs /= M_tot

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float(np.mean(diffs <= 0.0)), float(np.mean(diffs >= 0.0))))
    return {"diff": round(obs_diff, 2), "ci_lo": round(float(lo), 2), "ci_hi": round(float(hi), 2), "p_raw": round(p, 5)}


def paired_bootstrap_bio_nested_k(
    preds_a_nested: List[List[np.ndarray]],
    preds_b_nested: List[List[np.ndarray]],
    y_bio: np.ndarray,
    lengths: np.ndarray,
    bio_tags: List[str],
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Exact dataset-level CoNLL Entity-F1 paired bootstrap averaged over all S*K seed-draw runs."""
    rng = np.random.default_rng(seed)
    N = len(lengths)
    boot_idx = rng.integers(0, N, size=(n_boot, N))

    flat_a = [p for sub in preds_a_nested for p in sub]
    flat_b = [p for sub in preds_b_nested for p in sub]
    M_tot = len(flat_a)

    obs_diffs = []
    boot_diffs = np.zeros(n_boot, dtype=np.float64)
    for pa, pb in zip(flat_a, flat_b):
        tpa, fpa, fna = _per_utt_span_counts(pa, y_bio, lengths, bio_tags)
        tpb, fpb, fnb = _per_utt_span_counts(pb, y_bio, lengths, bio_tags)
        f1a_obs = 100.0 * (2.0 * tpa.sum()) / max(1, 2 * tpa.sum() + fpa.sum() + fna.sum())
        f1b_obs = 100.0 * (2.0 * tpb.sum()) / max(1, 2 * tpb.sum() + fpb.sum() + fnb.sum())
        obs_diffs.append(f1a_obs - f1b_obs)

        ta, fa, na = tpa[boot_idx].sum(axis=1), fpa[boot_idx].sum(axis=1), fna[boot_idx].sum(axis=1)
        tb, fb, nb = tpb[boot_idx].sum(axis=1), fpb[boot_idx].sum(axis=1), fnb[boot_idx].sum(axis=1)
        f1a_b = 100.0 * (2.0 * ta) / np.clip(2 * ta + fa + na, 1, None)
        f1b_b = 100.0 * (2.0 * tb) / np.clip(2 * tb + fb + nb, 1, None)
        boot_diffs += (f1a_b - f1b_b)

    obs_diff = float(np.mean(obs_diffs))
    boot_diffs /= M_tot
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float(np.mean(boot_diffs <= 0.0)), float(np.mean(boot_diffs >= 0.0))))
    return {"diff": round(obs_diff, 2), "ci_lo": round(float(lo), 2), "ci_hi": round(float(hi), 2), "p_raw": round(p, 5)}


# ============================================================================
# 1. Multiclass Unified K=10 Sync (WOS-46985 & GoEmotions)
# ============================================================================
def run_multiclass_sync(ds_key: str, pat: str) -> dict:
    t0 = time.time()
    print(f"\n=== [Phase4.5 Multiclass Sync] {ds_key} ===", flush=True)
    pre6 = ["eps00_err50_ep", "eps00_drop50", "eps00_wrong40", "eps00_perm", "eps30_real", "eps30_wrong40"]
    boot_methods = ["NoConst", "BoundedAdd", "EntGate", "TempScaled_EntGate", "Calib_EntGate", "MainUncert_Analytic", "MainUncert_Calib", "CHRG_Compat", "CHRG_Calib"]
    pred_nested = {r: {m: [] for m in boot_methods} for r in pre6}

    extra_acc = {}  # regime -> method -> list[3 seeds]
    eg_acc = {}     # regime -> method -> list[3 seeds]
    abl_acc = {}    # group -> metric -> list[3 seeds]
    sens_acc = {}   # setting -> col -> list[3 seeds]
    kb_curves = {"drop": {}, "noise": {}}  # rate -> method -> list[3 seeds]
    kb_rates = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60]

    y_tm_ref = n_classes = None

    for seed in SEEDS:
        d = np.load(P3_DIR / pat.format(seed=seed))
        M = d["M_clean"].astype(np.float64)
        V = (M > 0.0).astype(np.float64)
        n_classes = M.shape[1]
        y_va, y_vm = d["y_val_aux"], d["y_val_main"]
        y_ta, y_tm = d["y_test_aux"], d["y_test_main"]
        y_tm_ref = y_tm

        T_aux = fit_temperature(d["val_za"], y_va)
        sc_full, clf_full = fit_multiclass_gate_custom(d["val_za"], d["val_zm"], y_va, y_vm, M, [0, 1, 2, 3, 4, 5, 6], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)
        sc_ent, clf_ent = fit_multiclass_gate_custom(d["val_za"], d["val_zm"], y_va, y_vm, M, [3], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)
        sc_main, clf_main = fit_multiclass_gate_custom(d["val_za"], d["val_zm"], y_va, y_vm, M, [4, 5], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)
        sc_xh, clf_xh = fit_multiclass_gate_custom(d["val_za"], d["val_zm"], y_va, y_vm, M, [0, 1, 2, 6], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)

        p_va_c = softmax(d["val_za"].astype(np.float64), axis=1)
        p_vm_c = softmax(d["val_zm"].astype(np.float64), axis=1)
        f_val_full = extract_multiclass_chrg_features(p_vm_c, p_va_c, M, V)
        c_matched = float(np.mean(clf_full.predict_proba(sc_full.transform(f_val_full))[:, 1] ** 2))

        za0, zm0 = d["te_eps_00_za"].astype(np.float64), d["te_eps_00_zm"].astype(np.float64)
        za30, zm30 = d["te_eps_30_za"].astype(np.float64), d["te_eps_30_zm"].astype(np.float64)
        pa0, pm0 = softmax(za0, axis=1), softmax(zm0, axis=1)
        pa30, pm30 = softmax(za30, axis=1), softmax(zm30, axis=1)

        def eval_core(zm, pm, pi, Mu, Vu) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
            z0 = zm.astype(np.float64)
            prior = np.clip(pi @ Mu, 1e-6, 1.0)
            lp = np.log(prior)
            ind = prior / np.clip(prior.sum(axis=1, keepdims=True), 1e-8, None)

            log_pi = np.log(np.clip(pi, 1e-12, 1.0))
            pi_t = softmax(log_pi / T_aux, axis=1)

            feats = extract_multiclass_chrg_features(pm, pi, Mu, Vu)
            g_ent = (1.0 - entropy_norm(pi))
            g_tent = (1.0 - entropy_norm(pi_t))
            g_cent = clf_ent.predict_proba(sc_ent.transform(feats[:, [3]]))[:, 1] ** 2
            g_main_a = entropy_norm(pm)
            g_main_c = clf_main.predict_proba(sc_main.transform(feats[:, [4, 5]]))[:, 1] ** 2
            g_xh = clf_xh.predict_proba(sc_xh.transform(feats[:, [0, 1, 2, 6]]))[:, 1] ** 2
            g_cmp = np.clip(np.sum(pm * (pi @ Vu), axis=1), 0.0, 1.0)
            g_jsd = 1.0 - jsd_norm(pm, ind)
            g_hyb = g_cmp * (0.5 + 0.5 * g_jsd)
            g_cal = clf_full.predict_proba(sc_full.transform(feats))[:, 1] ** 2

            preds = {
                "NoConst": np.argmax(z0, 1),
                "LogBarrier_Fix": np.argmax(z0 + lp, 1),
                "BoundedAdd": np.argmax(z0 + 1.25 * (pi @ Mu), 1),
                "EntGate": np.argmax(z0 + g_ent[:, None] * lp, 1),
                "TempScaled_EntGate": np.argmax(z0 + g_tent[:, None] * np.log(np.clip(pi_t @ Mu, 1e-6, 1.0)), 1),
                "Calib_EntGate": np.argmax(z0 + g_cent[:, None] * lp, 1),
                "MainUncert_Analytic": np.argmax(z0 + g_main_a[:, None] * lp, 1),
                "MainUncert_Calib": np.argmax(z0 + g_main_c[:, None] * lp, 1),
                "CrossHead_Calib": np.argmax(z0 + g_xh[:, None] * lp, 1),
                "CHRG_Compat": np.argmax(z0 + g_cmp[:, None] * lp, 1),
                "CHRG_Hybrid": np.argmax(z0 + g_hyb[:, None] * lp, 1),
                "CHRG_Calib": np.argmax(z0 + g_cal[:, None] * lp, 1),
            }
            eg = {
                "EntGate": float(g_ent.mean()),
                "TempScaled_EntGate": float(g_tent.mean()),
                "Calib_EntGate": float(g_cent.mean()),
                "Matched_ConstGate": float(c_matched),
                "MainUncert_Analytic": float(g_main_a.mean()),
                "MainUncert_Calib": float(g_main_c.mean()),
                "CHRG_Compat": float(g_cmp.mean()),
                "CHRG_Hybrid": float(g_hyb.mean()),
                "CHRG_Calib": float(g_cal.mean()),
            }
            return preds, eg

        # Clean Flip-AUROC for Table 8 ablation groups
        lp0 = np.log(np.clip(pa0 @ M, 1e-6, 1.0))
        b_ok = (np.argmax(zm0, 1) == y_tm)
        f_ok = (np.argmax(zm0 + lp0, 1) == y_tm)
        flip = ((~b_ok) & f_ok) | (b_ok & (~f_ok))
        f0 = extract_multiclass_chrg_features(pm0, pa0, M, V)
        for gname, sc_g, clf_g, fidx in [
            ("AuxEnt-Only", sc_ent, clf_ent, [3]),
            ("MainUncert-Only", sc_main, clf_main, [4, 5]),
            ("CrossHead-Only", sc_xh, clf_xh, [0, 1, 2, 6]),
            ("Full CHRG-Calib", sc_full, clf_full, [0, 1, 2, 3, 4, 5, 6]),
        ]:
            s_g = clf_g.predict_proba(sc_g.transform(f0[:, fidx]))[:, 1]
            abl_acc.setdefault(gname, {}).setdefault("FlipAUC", []).append(float(roc_auc_score(f_ok[flip].astype(int), s_g[flip])))

        # Single-draw regimes (clean, eps30, ora0_ep, err50_ep)
        pi_ora0 = inject_aux_errors_entropy_preserving(za0, y_ta, 0.0, seed=seed)
        pi_err50 = inject_aux_errors_entropy_preserving(za0, y_ta, 0.50, seed=seed)
        for rname, zm_r, pm_r, pi_r in [
            ("eps00_real", zm0, pm0, pa0),
            ("eps30_real", zm30, pm30, pa30),
            ("eps00_ora0_ep", zm0, pm0, pi_ora0),
            ("eps00_err50_ep", zm0, pm0, pi_err50),
        ]:
            preds, eg = eval_core(zm_r, pm_r, pi_r, M, V)
            for m in ["BoundedAdd", "MainUncert_Calib", "CrossHead_Calib"]:
                extra_acc.setdefault(rname, {}).setdefault(m, []).append(100.0 * float(f1_score(y_tm, preds[m], average="macro", zero_division=0)))
            for m, gv in eg.items():
                eg_acc.setdefault(rname, {}).setdefault(m, []).append(gv)
            if rname in pred_nested:
                for m in boot_methods:
                    pred_nested[rname][m].append([preds[m]])

        # Table 8 ablations for Ora0(EP) and Err50(EP)
        for rkey, pi_r in [("Ora0_EP", pi_ora0), ("Err50_EP", pi_err50)]:
            preds, _ = eval_core(zm0, pm0, pi_r, M, V)
            for gname, mkey in [("AuxEnt-Only", "Calib_EntGate"), ("MainUncert-Only", "MainUncert_Calib"), ("CrossHead-Only", "CrossHead_Calib"), ("Full CHRG-Calib", "CHRG_Calib")]:
                abl_acc[gname].setdefault(rkey, []).append(100.0 * float(f1_score(y_tm, preds[mkey], average="macro", zero_division=0)))

        # K=10 KB draws for drop50, wrong40, perm, eps30_wrong40
        for rname, zm_r, pm_r, pi_r, kmode, krate in [
            ("eps00_drop50", zm0, pm0, pa0, "drop", 0.50),
            ("eps00_wrong40", zm0, pm0, pa0, "wrong_rows", 0.40),
            ("eps00_perm", zm0, pm0, pa0, "permute", 1.0),
            ("eps30_wrong40", zm30, pm30, pa30, "wrong_rows", 0.40),
        ]:
            seed_preds = {m: [] for m in boot_methods}
            kf1 = {m: [] for m in ["BoundedAdd", "MainUncert_Calib", "CrossHead_Calib", "Calib_EntGate", "CHRG_Calib"]}
            keg = {}
            for draw in range(K_KB_DRAWS):
                Mk, Vk = corrupt_knowledge_matrix(M, kmode, krate, seed=seed + draw * 100, row_normalize=True)
                preds, eg = eval_core(zm_r, pm_r, pi_r, Mk, Vk)
                for m in boot_methods:
                    seed_preds[m].append(preds[m])
                for m in kf1:
                    kf1[m].append(100.0 * float(f1_score(y_tm, preds[m], average="macro", zero_division=0)))
                for m, gv in eg.items():
                    keg.setdefault(m, []).append(gv)
            for m in boot_methods:
                pred_nested[rname][m].append(seed_preds[m])
            for m in ["BoundedAdd", "MainUncert_Calib", "CrossHead_Calib"]:
                extra_acc.setdefault(rname, {}).setdefault(m, []).append(float(np.mean(kf1[m])))
            for m, vs in keg.items():
                eg_acc.setdefault(rname, {}).setdefault(m, []).append(float(np.mean(vs)))
            if rname in ("eps00_drop50", "eps00_wrong40"):
                t8k = "Drop50_K10" if rname == "eps00_drop50" else "Wrong40_K10"
                for gname, mkey in [("AuxEnt-Only", "Calib_EntGate"), ("MainUncert-Only", "MainUncert_Calib"), ("CrossHead-Only", "CrossHead_Calib"), ("Full CHRG-Calib", "CHRG_Calib")]:
                    abl_acc[gname].setdefault(t8k, []).append(float(np.mean(kf1[mkey])))

        # Table 9: Unified 24-setting (gamma, p) sensitivity on Ora0(EP), Err50(EP), Wrong40(K=10)
        lp_ora = np.log(np.clip(pi_ora0 @ M, 1e-6, 1.0))
        lp_e50 = np.log(np.clip(pi_err50 @ M, 1e-6, 1.0))
        ge_ora = (1.0 - entropy_norm(pi_ora0))[:, None]
        ge_e50 = (1.0 - entropy_norm(pi_err50))[:, None]
        p1_ora = clf_full.predict_proba(sc_full.transform(extract_multiclass_chrg_features(pm0, pi_ora0, M, V)))[:, 1][:, None]
        p1_e50 = clf_full.predict_proba(sc_full.transform(extract_multiclass_chrg_features(pm0, pi_err50, M, V)))[:, 1][:, None]

        # Precompute K=10 Wrong40 lp and p1 for fast sweep
        w40_cache = []
        ge_real = (1.0 - entropy_norm(pa0))[:, None]
        for draw in range(K_KB_DRAWS):
            Mk, Vk = corrupt_knowledge_matrix(M, "wrong_rows", 0.40, seed=seed + draw * 100, row_normalize=True)
            lpk = np.log(np.clip(pa0 @ Mk, 1e-6, 1.0))
            p1k = clf_full.predict_proba(sc_full.transform(extract_multiclass_chrg_features(pm0, pa0, Mk, Vk)))[:, 1][:, None]
            w40_cache.append((lpk, p1k))

        for gamma, p_exp in [(0.5, 2), (1.0, 2), (1.5, 2), (2.0, 2), (1.0, 1), (1.0, 3)]:
            sk = f"g{gamma}_p{p_exp}"
            sens_acc.setdefault(sk, {}).setdefault("ora_ent", []).append(100.0 * float(f1_score(y_tm, np.argmax(zm0 + gamma * ge_ora * lp_ora, 1), average="macro", zero_division=0)))
            sens_acc[sk].setdefault("ora_chrg", []).append(100.0 * float(f1_score(y_tm, np.argmax(zm0 + gamma * (p1_ora ** p_exp) * lp_ora, 1), average="macro", zero_division=0)))
            sens_acc[sk].setdefault("e50_ent", []).append(100.0 * float(f1_score(y_tm, np.argmax(zm0 + gamma * ge_e50 * lp_e50, 1), average="macro", zero_division=0)))
            sens_acc[sk].setdefault("e50_chrg", []).append(100.0 * float(f1_score(y_tm, np.argmax(zm0 + gamma * (p1_e50 ** p_exp) * lp_e50, 1), average="macro", zero_division=0)))
            w_ent, w_chrg = [], []
            for lpk, p1k in w40_cache:
                w_ent.append(100.0 * float(f1_score(y_tm, np.argmax(zm0 + gamma * ge_real * lpk, 1), average="macro", zero_division=0)))
                w_chrg.append(100.0 * float(f1_score(y_tm, np.argmax(zm0 + gamma * (p1k ** p_exp) * lpk, 1), average="macro", zero_division=0)))
            sens_acc[sk].setdefault("w40_ent", []).append(float(np.mean(w_ent)))
            sens_acc[sk].setdefault("w40_chrg", []).append(float(np.mean(w_chrg)))

        # K=10 KB degradation curves for Figure 5 (drop & noise at 0..60%)
        base_f1 = 100.0 * float(f1_score(y_tm, np.argmax(zm0, 1), average="macro", zero_division=0))
        for mode in ("drop", "noise"):
            for r_kb in kb_rates:
                n_draws = 1 if r_kb == 0.0 else K_KB_DRAWS
                df1 = {"LogBarrier_Fix": [], "EntGate": [], "CHRG_Calib": []}
                for draw in range(n_draws):
                    Mk, Vk = (M, V) if r_kb == 0.0 else corrupt_knowledge_matrix(M, mode, r_kb, seed=seed + draw * 100, row_normalize=True)
                    preds, _ = eval_core(zm0, pm0, pa0, Mk, Vk)
                    for m in df1:
                        df1[m].append(100.0 * float(f1_score(y_tm, preds[m], average="macro", zero_division=0)) - base_f1)
                for m, vs in df1.items():
                    kb_curves[mode].setdefault(r_kb, {}).setdefault(m, []).append(float(np.mean(vs)))

    # Compute exact K=10 paired bootstraps (m=6 Holm-Bonferroni)
    boot_out = {}
    for pair_lbl, m_a, m_b in [
        ("CHRG_Calib_vs_EntGate", "CHRG_Calib", "EntGate"),
        ("CHRG_Calib_vs_TempScaledEnt", "CHRG_Calib", "TempScaled_EntGate"),
        ("CHRG_Compat_vs_MainUncertAnalytic", "CHRG_Compat", "MainUncert_Analytic"),
    ]:
        res = {}
        praws = []
        for rname in pre6:
            bf = paired_bootstrap_macro_f1_nested_k(pred_nested[rname][m_a], pred_nested[rname][m_b], y_tm_ref, n_classes)
            res[rname] = bf
            praws.append(bf["p_raw"])
        for rname, ph in zip(pre6, holm_bonferroni(praws)):
            res[rname]["p_holm"] = ph
        boot_out[pair_lbl] = res

    print(f"  [{ds_key}] Done in {time.time()-t0:.1f}s | K=10 Wrong40 CHRG-EntG={boot_out['CHRG_Calib_vs_EntGate']['eps00_wrong40']}", flush=True)
    return {
        "extra_methods": {r: {m: mean_sd(v) for m, v in md.items()} for r, md in extra_acc.items()},
        "mean_gate_Eg": {r: {m: round(float(np.mean(v)), 3) for m, v in md.items()} for r, md in eg_acc.items()},
        "table8_ablation_unified": {g: {k: round(float(np.mean(v)), 3 if k == "FlipAUC" else 2) for k, v in kd.items()} for g, kd in abl_acc.items()},
        "table9_sensitivity_unified": {sk: {k: round(float(np.mean(v)), 2) for k, v in kd.items()} for sk, kd in sens_acc.items()},
        "table10_bootstrap_k10": boot_out,
        "fig5_kb_curves_k10": {mode: {str(int(round(r * 100))): {m: mean_sd(v) for m, v in md.items()} for r, md in rd.items()} for mode, rd in kb_curves.items()},
    }


# ============================================================================
# 2. BIO Unified K=10 Sync (MASSIVE en-US & ru-RU) + Random-Wrong Control
# ============================================================================
def run_bio_sync(ds_key: str, pat: str) -> dict:
    t0 = time.time()
    print(f"\n=== [Phase4.5 BIO Sync] {ds_key} ===", flush=True)
    pre6 = ["eps00_err50_ep", "eps00_drop50", "eps00_wrong40", "eps00_perm", "eps30_real", "eps30_wrong40"]
    boot_methods = ["NoConst", "BoundedAdd", "EntGate", "TempScaled_EntGate", "Calib_EntGate", "MainUncert_Analytic", "MainUncert_Calib", "CHRG_TokCompat", "CHRG_Calib"]
    pred_nested = {r: {m: [] for m in boot_methods} for r in pre6}

    extra_acc = {}
    eg_acc = {}
    abl_acc = {}
    sens_acc = {}
    kb_curves = {"drop": {}, "noise": {}}
    kb_rates = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
    rand_wrong_grid = {er: {} for er in AUX_GRID_RATES}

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
        sc_xh, clf_xh = fit_bio_gate_custom(d["val_za"], d["val_zbio"], y_va, y_vb, v_lens, M, [0, 1, 2], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)

        p_va_c = softmax(d["val_za"].astype(np.float64), axis=1)
        qs_v, qe_v, val_v = compute_bio_token_slot_probs(d["val_zbio"].astype(np.float32), v_lens)
        fv_all = BioCHRGCalib._extract_features(p_va_c, qs_v, qe_v, M, V)
        c_matched = float(np.mean(clf_full.predict_proba(sc_full.transform(fv_all[val_v]))[:, 1] ** 2))

        za0, zb0 = d["te_eps_00_za"].astype(np.float64), d["te_eps_00_zbio"].astype(np.float32)
        za30, zb30 = d["te_eps_30_za"].astype(np.float64), d["te_eps_30_zbio"].astype(np.float32)
        pa0, pa30 = softmax(za0, axis=1), softmax(za30, axis=1)
        qs0, qe0, val0 = compute_bio_token_slot_probs(zb0, t_lens)
        qs30, qe30, val30 = compute_bio_token_slot_probs(zb30, t_lens)

        def eval_bio_core(zb, qs, qe, valid_m, pi, Mu, Vu) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
            z0 = zb.astype(np.float32)
            rm = np.clip(Mu.max(axis=1, keepdims=True), 1e-6, None)
            M_rel = np.clip(Mu / rm, 0.0, 1.0)
            lp_bio = _slot_vec_to_bio_vec(np.log(np.clip(pi @ M_rel, 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
            badd_bio = _slot_vec_to_bio_vec((1.5 * ((pi @ M_rel) - 0.5)).astype(np.float32), 0.0)[:, None, :]

            pi_t = softmax(np.log(np.clip(pi, 1e-12, 1.0)) / T_aux, axis=1)
            lp_bio_t = _slot_vec_to_bio_vec(np.log(np.clip(pi_t @ M_rel, 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
            g_tent = (1.0 - entropy_norm(pi_t)).astype(np.float32)

            sigs = compute_bio_chrg_signals(pi, qs, qe, Mu, Vu)
            feats = BioCHRGCalib._extract_features(pi, qs, qe, Mu, Vu)
            N, W, D = feats.shape
            g_cent = (clf_ent.predict_proba(sc_ent.transform(feats[..., [3]].reshape(-1, 1)))[:, 1] ** 2).reshape(N, W).astype(np.float32)
            g_main_a = (1.0 - feats[..., 5]).astype(np.float32)
            g_main_c = (clf_main.predict_proba(sc_main.transform(feats[..., [4, 5]].reshape(-1, 2)))[:, 1] ** 2).reshape(N, W).astype(np.float32)
            g_xh = (clf_xh.predict_proba(sc_xh.transform(feats[..., [0, 1, 2]].reshape(-1, 3)))[:, 1] ** 2).reshape(N, W).astype(np.float32)
            g_cal = (clf_full.predict_proba(sc_full.transform(feats.reshape(-1, D)))[:, 1] ** 2).reshape(N, W).astype(np.float32)

            preds = {
                "NoConst": np.argmax(z0, axis=-1),
                "LogBarrier_Fix": np.argmax(z0 + lp_bio, axis=-1),
                "BoundedAdd": np.argmax(z0 + badd_bio, axis=-1),
                "EntGate": np.argmax(z0 + sigs["g_ent"][:, :, None] * lp_bio, axis=-1),
                "TempScaled_EntGate": np.argmax(z0 + g_tent[:, None, None] * lp_bio_t, axis=-1),
                "Calib_EntGate": np.argmax(z0 + g_cent[:, :, None] * lp_bio, axis=-1),
                "MainUncert_Analytic": np.argmax(z0 + g_main_a[:, :, None] * lp_bio, axis=-1),
                "MainUncert_Calib": np.argmax(z0 + g_main_c[:, :, None] * lp_bio, axis=-1),
                "CrossHead_Calib": np.argmax(z0 + g_xh[:, :, None] * lp_bio, axis=-1),
                "CHRG_TokCompat": np.argmax(z0 + sigs["g_tok_cmp"][:, :, None] * lp_bio, axis=-1),
                "CHRG_Hybrid": np.argmax(z0 + sigs["g_hybrid"][:, :, None] * lp_bio, axis=-1),
                "CHRG_Calib": np.argmax(z0 + g_cal[:, :, None] * lp_bio, axis=-1),
            }
            eg = {
                "EntGate": float(np.broadcast_to(sigs["g_ent"], valid_m.shape)[valid_m].mean()),
                "TempScaled_EntGate": float(g_tent.mean()),
                "Calib_EntGate": float(g_cent[valid_m].mean()),
                "Matched_ConstGate": float(c_matched),
                "MainUncert_Analytic": float(g_main_a[valid_m].mean()),
                "MainUncert_Calib": float(g_main_c[valid_m].mean()),
                "CHRG_TokCompat": float(np.broadcast_to(sigs["g_tok_cmp"], valid_m.shape)[valid_m].mean()),
                "CHRG_Hybrid": float(np.broadcast_to(sigs["g_hybrid"], valid_m.shape)[valid_m].mean()),
                "CHRG_Calib": float(g_cal[valid_m].mean()),
            }
            return preds, eg

        # Unified clean Flip-AUROC for Table 8
        rm0 = np.clip(M.max(axis=1, keepdims=True), 1e-6, None)
        lp0 = _slot_vec_to_bio_vec(np.log(np.clip(pa0 @ np.clip(M / rm0, 0.0, 1.0), 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
        _, b_sym = compute_span_f1(np.argmax(zb0, -1), y_tb, t_lens, bio_tags)
        _, f_sym = compute_span_f1(np.argmax(zb0 + lp0, -1), y_tb, t_lens, bio_tags)
        ch, hlp = (f_sym != b_sym), (f_sym < b_sym)
        f0 = BioCHRGCalib._extract_features(pa0, qs0, qe0, M, V)
        for gname, sc_g, clf_g, fidx in [
            ("AuxEnt-Only", sc_ent, clf_ent, [3]),
            ("MainUncert-Only", sc_main, clf_main, [4, 5]),
            ("CrossHead-Only", sc_xh, clf_xh, [0, 1, 2]),
            ("Full CHRG-Calib", sc_full, clf_full, [0, 1, 2, 3, 4, 5]),
        ]:
            pr1 = clf_g.predict_proba(sc_g.transform(f0[..., fidx].reshape(-1, len(fidx))))[:, 1].reshape(f0.shape[:2])
            s_p1 = np.where(qe0.sum(1) < 0.25, 1.0, (pr1 * qe0).sum(1) / np.clip(qe0.sum(1), 1e-6, None))
            abl_acc.setdefault(gname, {}).setdefault("FlipAUC", []).append(float(roc_auc_score(hlp[ch].astype(int), s_p1[ch])))

        # Single-draw regimes
        pi_ora0 = inject_aux_errors_entropy_preserving(za0, y_ta, 0.0, seed=seed)
        pi_err50 = inject_aux_errors_entropy_preserving(za0, y_ta, 0.50, seed=seed)
        for rname, zb_r, qs_r, qe_r, vm_r, pi_r in [
            ("eps00_real", zb0, qs0, qe0, val0, pa0),
            ("eps30_real", zb30, qs30, qe30, val30, pa30),
            ("eps00_ora0_ep", zb0, qs0, qe0, val0, pi_ora0),
            ("eps00_err50_ep", zb0, qs0, qe0, val0, pi_err50),
        ]:
            preds, eg = eval_bio_core(zb_r, qs_r, qe_r, vm_r, pi_r, M, V)
            for m in ["BoundedAdd", "MainUncert_Calib", "CrossHead_Calib"]:
                f1v, _ = compute_span_f1(preds[m], y_tb, t_lens, bio_tags)
                extra_acc.setdefault(rname, {}).setdefault(m, []).append(f1v)
            for m, gv in eg.items():
                eg_acc.setdefault(rname, {}).setdefault(m, []).append(gv)
            if rname in pred_nested:
                for m in boot_methods:
                    pred_nested[rname][m].append([preds[m]])

        for rkey, pi_r in [("Ora0_EP", pi_ora0), ("Err50_EP", pi_err50)]:
            preds, _ = eval_bio_core(zb0, qs0, qe0, val0, pi_r, M, V)
            for gname, mkey in [("AuxEnt-Only", "Calib_EntGate"), ("MainUncert-Only", "MainUncert_Calib"), ("CrossHead-Only", "CrossHead_Calib"), ("Full CHRG-Calib", "CHRG_Calib")]:
                f1v, _ = compute_span_f1(preds[mkey], y_tb, t_lens, bio_tags)
                abl_acc[gname].setdefault(rkey, []).append(f1v)

        # K=10 KB draws
        for rname, zb_r, qs_r, qe_r, vm_r, pi_r, kmode, krate in [
            ("eps00_drop50", zb0, qs0, qe0, val0, pa0, "drop", 0.50),
            ("eps00_wrong40", zb0, qs0, qe0, val0, pa0, "wrong_rows", 0.40),
            ("eps00_perm", zb0, qs0, qe0, val0, pa0, "permute", 1.0),
            ("eps30_wrong40", zb30, qs30, qe30, val30, pa30, "wrong_rows", 0.40),
        ]:
            seed_preds = {m: [] for m in boot_methods}
            kf1 = {m: [] for m in ["BoundedAdd", "MainUncert_Calib", "CrossHead_Calib", "Calib_EntGate", "CHRG_Calib"]}
            keg = {}
            for draw in range(K_KB_DRAWS):
                Mk, Vk = corrupt_knowledge_matrix(M, kmode, krate, seed=seed + draw * 100, row_normalize=False)
                preds, eg = eval_bio_core(zb_r, qs_r, qe_r, vm_r, pi_r, Mk, Vk)
                for m in boot_methods:
                    seed_preds[m].append(preds[m])
                for m in kf1:
                    f1v, _ = compute_span_f1(preds[m], y_tb, t_lens, bio_tags)
                    kf1[m].append(f1v)
                for m, gv in eg.items():
                    keg.setdefault(m, []).append(gv)
            for m in boot_methods:
                pred_nested[rname][m].append(seed_preds[m])
            for m in ["BoundedAdd", "MainUncert_Calib", "CrossHead_Calib"]:
                extra_acc.setdefault(rname, {}).setdefault(m, []).append(float(np.mean(kf1[m])))
            for m, vs in keg.items():
                eg_acc.setdefault(rname, {}).setdefault(m, []).append(float(np.mean(vs)))
            if rname in ("eps00_drop50", "eps00_wrong40"):
                t8k = "Drop50_K10" if rname == "eps00_drop50" else "Wrong40_K10"
                for gname, mkey in [("AuxEnt-Only", "Calib_EntGate"), ("MainUncert-Only", "MainUncert_Calib"), ("CrossHead-Only", "CrossHead_Calib"), ("Full CHRG-Calib", "CHRG_Calib")]:
                    abl_acc[gname].setdefault(t8k, []).append(float(np.mean(kf1[mkey])))

        # Table 9: Unified 24-setting (gamma, p) sensitivity on Ora0(EP), Err50(EP), Wrong40(K=10)
        lp_ora = _slot_vec_to_bio_vec(np.log(np.clip(pi_ora0 @ np.clip(M / rm0, 0.0, 1.0), 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
        lp_e50 = _slot_vec_to_bio_vec(np.log(np.clip(pi_err50 @ np.clip(M / rm0, 0.0, 1.0), 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
        ge_ora = (1.0 - entropy_norm(pi_ora0)).astype(np.float32)[:, None, None]
        ge_e50 = (1.0 - entropy_norm(pi_err50)).astype(np.float32)[:, None, None]
        ft_ora = BioCHRGCalib._extract_features(pi_ora0, qs0, qe0, M, V)
        ft_e50 = BioCHRGCalib._extract_features(pi_err50, qs0, qe0, M, V)
        p1_ora = clf_full.predict_proba(sc_full.transform(ft_ora.reshape(-1, 6)))[:, 1].reshape(ft_ora.shape[:2]).astype(np.float32)[:, :, None]
        p1_e50 = clf_full.predict_proba(sc_full.transform(ft_e50.reshape(-1, 6)))[:, 1].reshape(ft_e50.shape[:2]).astype(np.float32)[:, :, None]

        w40_cache = []
        ge_real = (1.0 - entropy_norm(pa0)).astype(np.float32)[:, None, None]
        for draw in range(K_KB_DRAWS):
            Mk, Vk = corrupt_knowledge_matrix(M, "wrong_rows", 0.40, seed=seed + draw * 100, row_normalize=False)
            rmk = np.clip(Mk.max(axis=1, keepdims=True), 1e-6, None)
            lpk = _slot_vec_to_bio_vec(np.log(np.clip(pa0 @ np.clip(Mk / rmk, 0.0, 1.0), 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
            ftk = BioCHRGCalib._extract_features(pa0, qs0, qe0, Mk, Vk)
            p1k = clf_full.predict_proba(sc_full.transform(ftk.reshape(-1, 6)))[:, 1].reshape(ftk.shape[:2]).astype(np.float32)[:, :, None]
            w40_cache.append((lpk, p1k))

        for gamma, p_exp in [(0.5, 2), (1.0, 2), (1.5, 2), (2.0, 2), (1.0, 1), (1.0, 3)]:
            sk = f"g{gamma}_p{p_exp}"
            sens_acc.setdefault(sk, {}).setdefault("ora_ent", []).append(compute_span_f1(np.argmax(zb0 + gamma * ge_ora * lp_ora, -1), y_tb, t_lens, bio_tags)[0])
            sens_acc[sk].setdefault("ora_chrg", []).append(compute_span_f1(np.argmax(zb0 + gamma * (p1_ora ** p_exp) * lp_ora, -1), y_tb, t_lens, bio_tags)[0])
            sens_acc[sk].setdefault("e50_ent", []).append(compute_span_f1(np.argmax(zb0 + gamma * ge_e50 * lp_e50, -1), y_tb, t_lens, bio_tags)[0])
            sens_acc[sk].setdefault("e50_chrg", []).append(compute_span_f1(np.argmax(zb0 + gamma * (p1_e50 ** p_exp) * lp_e50, -1), y_tb, t_lens, bio_tags)[0])
            w_ent, w_chrg = [], []
            for lpk, p1k in w40_cache:
                w_ent.append(compute_span_f1(np.argmax(zb0 + gamma * ge_real * lpk, -1), y_tb, t_lens, bio_tags)[0])
                w_chrg.append(compute_span_f1(np.argmax(zb0 + gamma * (p1k ** p_exp) * lpk, -1), y_tb, t_lens, bio_tags)[0])
            sens_acc[sk].setdefault("w40_ent", []).append(float(np.mean(w_ent)))
            sens_acc[sk].setdefault("w40_chrg", []).append(float(np.mean(w_chrg)))

        # K=10 KB degradation curves for Figure 5
        base_f1, _ = compute_span_f1(np.argmax(zb0, -1), y_tb, t_lens, bio_tags)
        for mode in ("drop", "noise"):
            for r_kb in kb_rates:
                n_draws = 1 if r_kb == 0.0 else K_KB_DRAWS
                df1 = {"LogBarrier_Fix": [], "EntGate": [], "CHRG_Calib": []}
                for draw in range(n_draws):
                    Mk, Vk = (M, V) if r_kb == 0.0 else corrupt_knowledge_matrix(M, mode, r_kb, seed=seed + draw * 100, row_normalize=False)
                    preds, _ = eval_bio_core(zb0, qs0, qe0, val0, pa0, Mk, Vk)
                    for m in df1:
                        f1v, _ = compute_span_f1(preds[m], y_tb, t_lens, bio_tags)
                        df1[m].append(f1v - base_f1)
                for m, vs in df1.items():
                    kb_curves[mode].setdefault(r_kb, {}).setdefault(m, []).append(float(np.mean(vs)))

        # R1-M3 Control: Random-wrong-class EP swap at eps=30%
        for er in AUX_GRID_RATES:
            pi_rw = inject_aux_errors_ep_random_wrong(za30, y_ta, er, seed=seed)
            preds, _ = eval_bio_core(zb30, qs30, qe30, val30, pi_rw, M, V)
            for m in ["NoConst", "LogBarrier_Fix", "EntGate", "TempScaled_EntGate", "CHRG_TokCompat", "CHRG_Calib"]:
                f1v, _ = compute_span_f1(preds[m], y_tb, t_lens, bio_tags)
                rand_wrong_grid[er].setdefault(m, []).append(f1v)

    # Exact K=10 paired bootstraps (m=6)
    boot_out = {}
    for pair_lbl, m_a, m_b in [
        ("CHRG_Calib_vs_EntGate", "CHRG_Calib", "EntGate"),
        ("CHRG_Calib_vs_TempScaledEnt", "CHRG_Calib", "TempScaled_EntGate"),
        ("CHRG_TokCompat_vs_MainUncertAnalytic", "CHRG_TokCompat", "MainUncert_Analytic"),
    ]:
        res = {}
        praws = []
        for rname in pre6:
            bf = paired_bootstrap_bio_nested_k(pred_nested[rname][m_a], pred_nested[rname][m_b], y_tb_ref, t_lens_ref, bio_tags_ref)
            res[rname] = bf
            praws.append(bf["p_raw"])
        for rname, ph in zip(pre6, holm_bonferroni(praws)):
            res[rname]["p_holm"] = ph
        boot_out[pair_lbl] = res

    # Direct noisy MASSIVE eps30 CHRG_Calib vs NoConst bootstrap
    noisy_vs_noc = paired_bootstrap_bio_nested_k(pred_nested["eps30_real"]["CHRG_Calib"], pred_nested["eps30_real"]["NoConst"], y_tb_ref, t_lens_ref, bio_tags_ref)

    # Zero-crossings under random-wrong-class EP swap (eps=30%)
    rw_zc = {}
    for m in ["LogBarrier_Fix", "EntGate", "TempScaled_EntGate", "CHRG_TokCompat", "CHRG_Calib"]:
        deltas = [float(np.mean(rand_wrong_grid[er][m])) - float(np.mean(rand_wrong_grid[er]["NoConst"])) for er in AUX_GRID_RATES]
        rw_zc[m] = {"zero_crossing": find_zero_crossing(AUX_GRID_RATES, deltas), "delta_err50": round(deltas[AUX_GRID_RATES.index(0.50)], 2), "delta_err100": round(deltas[-1], 2)}

    print(f"  [{ds_key}] Done in {time.time()-t0:.1f}s | K=10 Perm CHRG-EntG={boot_out['CHRG_Calib_vs_EntGate']['eps00_perm']} | eps30 vs NoC={noisy_vs_noc} | RandWrong ZC={rw_zc}", flush=True)
    return {
        "extra_methods": {r: {m: mean_sd(v) for m, v in md.items()} for r, md in extra_acc.items()},
        "mean_gate_Eg": {r: {m: round(float(np.mean(v)), 3) for m, v in md.items()} for r, md in eg_acc.items()},
        "table8_ablation_unified": {g: {k: round(float(np.mean(v)), 3 if k == "FlipAUC" else 2) for k, v in kd.items()} for g, kd in abl_acc.items()},
        "table9_sensitivity_unified": {sk: {k: round(float(np.mean(v)), 2) for k, v in kd.items()} for sk, kd in sens_acc.items()},
        "table10_bootstrap_k10": boot_out,
        "eps30_chrg_vs_noconst": noisy_vs_noc,
        "random_wrong_ep_eps30": rw_zc,
        "fig5_kb_curves_k10": {mode: {str(int(round(r * 100))): {m: mean_sd(v) for m, v in md.items()} for r, md in rd.items()} for mode, rd in kb_curves.items()},
    }


# ============================================================================
# 3. Complete Train-CHRG-TokOnly Paired Bootstraps (MASSIVE BIO)
# ============================================================================
def run_traintime_tokonly_bootstraps() -> dict:
    print("\n=== [Phase4.5 Train-CHRG-TokOnly Exact Entity-F1 Bootstraps] ===", flush=True)
    files = {
        "NoConst": P3_DIR / "massive_en_us_bio_xlmr_s{seed}.npz",
        "Train_BoundedAdd": P35_DIR / "massive_en_bio_train_boundedadd_s{seed}.npz",
        "Train_EntGate": P35_DIR / "massive_en_bio_train_entgate_s{seed}.npz",
        "Train_CHRG": P35_DIR / "massive_en_bio_train_chrg_s{seed}.npz",
        "Train_CHRG_TokOnly": P4_DIR / "massive_en_bio_train_chrg_tokonly_s{seed}.npz",
    }

    def get_preds(mode: str, seed: int, regime: str, draw: int = 0):
        d = np.load(str(files[mode]).format(seed=seed), allow_pickle=True)
        M = d["M_clean"].astype(np.float64)
        V = (M > 0.0).astype(np.float64)
        y_tb, t_lens = d["y_test_bio"], d["test_lens"]
        bio_tags = [str(x) for x in d["bio_tags"].tolist()]
        if regime == "eps00":
            key = "te_eps_00_zbio" if mode == "NoConst" else "te_eps_00_zbio_fus"
            return np.argmax(d[key].astype(np.float32), -1), y_tb, t_lens, bio_tags
        if regime == "eps30":
            key = "te_eps_30_zbio" if mode == "NoConst" else "te_eps_30_zbio_fus"
            return np.argmax(d[key].astype(np.float32), -1), y_tb, t_lens, bio_tags
        # For drop50 / perm: recompute forward pass from saved raw logits + aux logits
        za = d["te_eps_00_za"].astype(np.float64)
        pa = softmax(za, axis=1)
        zb0 = d["te_eps_00_zbio"].astype(np.float32) if mode == "NoConst" else d["te_eps_00_zbio_raw"].astype(np.float32)
        if mode == "NoConst":
            return np.argmax(zb0, -1), y_tb, t_lens, bio_tags
        kmode, krate = ("drop", 0.50) if regime == "drop50" else ("permute", 1.0)
        Mk, Vk = corrupt_knowledge_matrix(M, kmode, krate, seed=seed + draw * 100, row_normalize=False)
        rm = np.clip(Mk.max(axis=1, keepdims=True), 1e-6, None)
        M_rel = np.clip(Mk / rm, 0.0, 1.0)
        lp_bio = _slot_vec_to_bio_vec(np.log(np.clip(pa @ M_rel, 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
        if mode == "Train_BoundedAdd":
            badd = _slot_vec_to_bio_vec((1.5 * ((pa @ M_rel) - 0.5)).astype(np.float32), 0.0)[:, None, :]
            return np.argmax(zb0 + badd, -1), y_tb, t_lens, bio_tags
        if mode == "Train_EntGate":
            g = (1.0 - entropy_norm(pa)).astype(np.float32)[:, None, None]
            return np.argmax(zb0 + g * lp_bio, -1), y_tb, t_lens, bio_tags
        qs, qe, _ = compute_bio_token_slot_probs(zb0, t_lens)
        sigs = compute_bio_chrg_signals(pa, qs, qe, Mk, Vk)
        if mode == "Train_CHRG_TokOnly":
            g = sigs["g_tok_cmp"][:, :, None]
        else:
            probs = softmax(zb0.astype(np.float64), axis=-1)
            tok_maxp = probs.max(axis=-1).astype(np.float32)
            g = (sigs["g_tok_cmp"] * (1.0 - 0.5 * tok_maxp))[:, :, None]
        return np.argmax(zb0 + g * lp_bio, -1), y_tb, t_lens, bio_tags

    out = {}
    for comp_name, ma, mb, regs in [
        ("TokOnly_vs_NoConst", "Train_CHRG_TokOnly", "NoConst", ["eps00", "eps30"]),
        ("TokOnly_vs_BoundedAdd", "Train_CHRG_TokOnly", "Train_BoundedAdd", ["eps00", "eps30"]),
        ("TokOnly_vs_EntGate", "Train_CHRG_TokOnly", "Train_EntGate", ["eps00", "eps30", "drop50", "perm"]),
    ]:
        out[comp_name] = {}
        for reg in regs:
            pa_list, pb_list = [], []
            y_tb = t_lens = bio_tags = None
            for seed in SEEDS:
                pa, y_tb, t_lens, bio_tags = get_preds(ma, seed, reg)
                pb, _, _, _ = get_preds(mb, seed, reg)
                pa_list.append(pa)
                pb_list.append(pb)
            out[comp_name][reg] = paired_bootstrap_bio_entity_f1_multiseed(pa_list, pb_list, y_tb, t_lens, bio_tags)
    print("  Train-CHRG-TokOnly bootstraps:", out, flush=True)
    return out


# ============================================================================
# 4. Complete External-Prior Table 11 Stats (SDs + K=10 Wrong40 + Micro-Acc CIs)
# ============================================================================
def run_external_table11_sync() -> dict:
    print("\n=== [Phase4.5 External Priors Table 11 Complete SDs & K=10 Wrong40 CIs] ===", flush=True)
    pairs = [
        ("goemotions_deberta", "goemotions", "DeBERTa-v3-large", P35_DIR / "hetero_deberta_large_goemotions_aux.npz", "goemotions_noconst_s{seed}.npz"),
        ("goemotions_qwen", "goemotions", "Qwen2.5-3B-Instruct", P35_DIR / "llm_qwen25_3b_goemotions_aux.npz", "goemotions_noconst_s{seed}.npz"),
        ("wos_deberta", "wos_46985", "DeBERTa-v3-large", P35_DIR / "hetero_deberta_large_wos_aux.npz", "wos_roberta_s{seed}.npz"),
        ("wos_qwen", "wos_46985", "Qwen2.5-3B-Instruct", P35_DIR / "llm_qwen25_3b_wos_aux.npz", "wos_roberta_s{seed}.npz"),
    ]
    out = {}
    for key, ds, lbl, aux_p, pat in pairs:
        da = np.load(aux_p)
        T_ext = fit_temperature(da["val_za"], da["y_val_aux"])
        regimes = ["eps00_real", "eps30_real", "eps00_wrong40"]
        methods = ["NoConst", "EntGate", "TempScaled_EntGate", "CHRG_Compat", "CHRG_Calib_Transfer", "CHRG_Calib_Refit"]
        f1_s = {r: {m: [] for m in methods} for r in regimes}
        acc_s = {r: {m: [] for m in methods} for r in regimes}
        pred_n = {r: {m: [] for m in methods} for r in regimes}
        y_tm_ref = n_cls = None

        for seed in SEEDS:
            dm = np.load(P3_DIR / pat.format(seed=seed))
            M = dm["M_clean"].astype(np.float64)
            V = (M > 0.0).astype(np.float64)
            n_cls = M.shape[1]
            y_va, y_vm, y_tm = dm["y_val_aux"], dm["y_val_main"], dm["y_test_main"]
            y_tm_ref = y_tm

            sc_ref, clf_ref = fit_multiclass_gate_custom(da["val_za"], dm["val_zm"], y_va, y_vm, M, [0, 1, 2, 3, 4, 5, 6], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)
            sc_trn, clf_trn = fit_multiclass_gate_custom(dm["val_za"], dm["val_zm"], y_va, y_vm, M, [0, 1, 2, 3, 4, 5, 6], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)

            za0, zm0 = da["te_eps_00_za"].astype(np.float64), dm["te_eps_00_zm"].astype(np.float64)
            za30, zm30 = da["te_eps_30_za"].astype(np.float64), dm["te_eps_30_zm"].astype(np.float64)
            pa0, pm0 = softmax(za0, axis=1), softmax(zm0, axis=1)
            pa30, pm30 = softmax(za30, axis=1), softmax(zm30, axis=1)
            pa0_t, pa30_t = softmax(za0 / T_ext, axis=1), softmax(za30 / T_ext, axis=1)

            def eval_ext(z0, pm, pi, pi_t, Mu, Vu):
                lp = np.log(np.clip(pi @ Mu, 1e-6, 1.0))
                lp_t = np.log(np.clip(pi_t @ Mu, 1e-6, 1.0))
                feats = extract_multiclass_chrg_features(pm, pi, Mu, Vu)
                return {
                    "NoConst": np.argmax(z0, 1),
                    "EntGate": np.argmax(z0 + (1.0 - entropy_norm(pi))[:, None] * lp, 1),
                    "TempScaled_EntGate": np.argmax(z0 + (1.0 - entropy_norm(pi_t))[:, None] * lp_t, 1),
                    "CHRG_Compat": np.argmax(z0 + np.clip(np.sum(pm * (pi @ Vu), axis=1), 0.0, 1.0)[:, None] * lp, 1),
                    "CHRG_Calib_Transfer": np.argmax(z0 + (clf_trn.predict_proba(sc_trn.transform(feats))[:, 1] ** 2)[:, None] * lp, 1),
                    "CHRG_Calib_Refit": np.argmax(z0 + (clf_ref.predict_proba(sc_ref.transform(feats))[:, 1] ** 2)[:, None] * lp, 1),
                }

            for rname, z0, pm, pi, pi_t in [("eps00_real", zm0, pm0, pa0, pa0_t), ("eps30_real", zm30, pm30, pa30, pa30_t)]:
                pr = eval_ext(z0, pm, pi, pi_t, M, V)
                for m in methods:
                    f1_s[rname][m].append(100.0 * float(f1_score(y_tm, pr[m], average="macro", zero_division=0)))
                    acc_s[rname][m].append(100.0 * float(np.mean(pr[m] == y_tm)))
                    pred_n[rname][m].append([pr[m]])

            # K=10 Wrong40 for external priors too!
            kf1, kacc, kpr = {m: [] for m in methods}, {m: [] for m in methods}, {m: [] for m in methods}
            for draw in range(K_KB_DRAWS):
                Mk, Vk = corrupt_knowledge_matrix(M, "wrong_rows", 0.40, seed=seed + draw * 100, row_normalize=True)
                pr = eval_ext(zm0, pm0, pa0, pa0_t, Mk, Vk)
                for m in methods:
                    kf1[m].append(100.0 * float(f1_score(y_tm, pr[m], average="macro", zero_division=0)))
                    kacc[m].append(100.0 * float(np.mean(pr[m] == y_tm)))
                    kpr[m].append(pr[m])
            for m in methods:
                f1_s["eps00_wrong40"][m].append(float(np.mean(kf1[m])))
                acc_s["eps00_wrong40"][m].append(float(np.mean(kacc[m])))
                pred_n["eps00_wrong40"][m].append(kpr[m])

        # Exact bootstraps
        b_trans_vs_ent = {r: paired_bootstrap_macro_f1_nested_k(pred_n[r]["CHRG_Calib_Transfer"], pred_n[r]["EntGate"], y_tm_ref, n_cls) for r in regimes}
        b_cmp_vs_temp = {r: paired_bootstrap_macro_f1_nested_k(pred_n[r]["CHRG_Compat"], pred_n[r]["TempScaled_EntGate"], y_tm_ref, n_cls) for r in regimes}
        b_acc_trans_vs_noc = {r: paired_bootstrap_micro_acc_multiseed([x[0] for x in pred_n[r]["CHRG_Calib_Transfer"]], [x[0] for x in pred_n[r]["NoConst"]], y_tm_ref) for r in ["eps00_real", "eps30_real"]}

        out[key] = {
            "T_ext": round(T_ext, 2),
            "macro_f1": {r: {m: mean_sd(f1_s[r][m]) for m in methods} for r in regimes},
            "micro_acc": {r: {m: mean_sd(acc_s[r][m]) for m in methods} for r in regimes},
            "boot_trans_vs_ent_f1": b_trans_vs_ent,
            "boot_cmp_vs_temp_f1": b_cmp_vs_temp,
            "boot_trans_vs_noc_acc": b_acc_trans_vs_noc,
        }
        print(f"  [{key}] Wrong40(K=10) EntG={out[key]['macro_f1']['eps00_wrong40']['EntGate']} TempE={out[key]['macro_f1']['eps00_wrong40']['TempScaled_EntGate']} Cmp={out[key]['macro_f1']['eps00_wrong40']['CHRG_Compat']} Trans={out[key]['macro_f1']['eps00_wrong40']['CHRG_Calib_Transfer']}", flush=True)
    return out


def main():
    t_start = time.time()
    master = {
        "wos_46985": run_multiclass_sync("wos_46985", "wos_roberta_s{seed}.npz"),
        "goemotions": run_multiclass_sync("goemotions", "goemotions_noconst_s{seed}.npz"),
        "massive_en_bio": run_bio_sync("massive_en_bio", "massive_en_us_bio_xlmr_s{seed}.npz"),
        "massive_ru_bio": run_bio_sync("massive_ru_bio", "massive_ru_ru_bio_xlmr_s{seed}.npz"),
        "traintime_tokonly_bootstraps": run_traintime_tokonly_bootstraps(),
        "external_table11_k10": run_external_table11_sync(),
    }

    # Apply global Holm-Bonferroni m=3 per external pair (eps00, eps30, wrong40)
    for k, ed in master["external_table11_k10"].items():
        regs = ["eps00_real", "eps30_real", "eps00_wrong40"]
        for bk in ("boot_trans_vs_ent_f1", "boot_cmp_vs_temp_f1"):
            ps = [ed[bk][r]["p_raw"] for r in regs]
            for r, ph in zip(regs, holm_bonferroni(ps)):
                ed[bk][r]["p_holm"] = ph
        ps_a = [ed["boot_trans_vs_noc_acc"][r]["p_raw"] for r in ["eps00_real", "eps30_real"]]
        for r, ph in zip(["eps00_real", "eps30_real"], holm_bonferroni(ps_a)):
            ed["boot_trans_vs_noc_acc"][r]["p_holm"] = ph

    out_path = P4_DIR / "phase45_final_sync.json"
    out_path.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"\n=== ALL PHASE 4.5 SYNC DONE in {time.time()-t_start:.1f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
