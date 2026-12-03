"""
Phase 4 — Complete Peer-Review Hardening & Rebuttal Suite (Post-Hoc Causal, Fair Baselines & Exact Metric-Matched Stats)

Reads saved `.npz` raw logits from `--p3_dir`, `--p35_dir`, and `--p4_dir` (ZERO GPU retraining required here!)
and resolves ALL peer-review concerns cleanly:
  1. [R1-M1, R2-M1] Entropy-preserving do(p_aux) top-2 logit swap (+ stratified real-sample resampling check)
     -> Recomputes full 2D phase boundaries + Figure 1 (EntGate stays 100% active!)
  2. [R1-M2, R2-M1, R2-M2] Fair calibrated & strength-matched baselines under equal validation budget:
     - TempScaled_EntGate (Guo et al., 2017 NLL temperature scaling)
     - Calib_EntGate (AuxEnt-Only stress-calibrated + p=2)
     - Matched_ConstGate (constant gate matched to E[g_CHRG_Calib] on clean val)
     - MainUncert_Analytic (zero-param H(p_main)/log K or 1 - tok_maxp)
     - Zero-param CHRG_Compat, CHRG_TokCompat (BIO), CHRG_Hybrid
     - Non-collinear 2-feature CHRG_Calib_2Feat (+ standardized weights across all 12 runs)
     - Validation-view generalization: CHRG_Calib_CleanValOnly & Leave-One-Stress-Out (LOSO)
     - External priors (DeBERTa-v3-large, Qwen2.5-3B): both Refit AND Zero-Shot Transfer from RoBERTa-base!
  3. [R2-M3] Alternative constraint bases: Smoothed LogBarrier, Prior-Debiased LLR, ProbMix MoE
  4. [R1-m3] K=10 independent KB-corruption draws per seed to eliminate single-draw variance inflation
  5. [R1-M3, R2-M3, R3-M1] Exact dataset-level Macro-F1 & CoNLL Entity-F1 paired bootstrap (2,000 resamples,
     all 6 pre-registered regimes, Holm-Bonferroni m=6) + full Micro-Accuracy columns + Table 3 SDs/bootstrap
  6. [AUD-04] Unified BIO Flip-AUROC definition (entity-weighted mean of p^1)

Outputs into `--p4_dir`:
  - `phase4_master_rebuttal.json`
  - `phase4_2d_aux_grid_entpres.csv`
  - `phase4_fair_baselines_table.csv`
  - `phase4_alternative_bases_table.csv`
  - `phase4_external_priors_full.csv`
  - `phase4_traintime_full_table.csv`
  - `phase4_exact_bootstrap_table.csv`
  - `phase4_2feat_weights.csv`
  - `figures/fig1_2d_phase_boundary_entpres.{png,pdf,_gray.png,_gray.pdf}`
  - `figures/fig7_rebuttal_fair_baselines.{png,pdf,_gray.png,_gray.pdf}`
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import env_paths  # noqa: E402, F401

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from bio_causal_engine import (
    _slot_vec_to_bio_vec,
    compute_bio_chrg_signals,
    compute_bio_token_slot_probs,
    compute_span_f1,
    extract_bio_spans,
)
from causal_engine import entropy_norm, inject_aux_errors_multiclass, jsd_norm
from chrg_calibrated import BioCHRGCalib, MulticlassCHRGCalib, extract_multiclass_chrg_features
from noise_and_graph import corrupt_knowledge_matrix

SEEDS = [42, 43, 44]
EPS_VALS = [0, 5, 10, 20, 30]
EPS_TAGS = [f"eps_{e:02d}" for e in EPS_VALS]
AUX_GRID_RATES = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00]
K_KB_DRAWS = 10


# ============================================================================
# Utilities: Stats, Entropy-Preserving Intervention, Temperature Scaling
# ============================================================================
def mean_sd(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(arr.mean()), 2), "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 2)}


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    rmax = 0.0
    for rank, idx in enumerate(order):
        rmax = max(rmax, min(1.0, pvals[idx] * (m - rank)))
        adj[idx] = rmax
    return [round(float(x), 5) for x in adj]


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def inject_aux_errors_entropy_preserving(z_aux: np.ndarray, y_aux: np.ndarray, error_rate: float, seed: int = 42) -> np.ndarray:
    """
    Entropy-preserving top-2 logit swap intervention do(p_aux):
    Exact multiset of logits is preserved per sample -> EXACT identical Shannon entropy H(pi).
    EntGate remains 100% active across all error rates!
    """
    z = z_aux.astype(np.float64).copy()
    N = len(z)
    rng = np.random.default_rng(seed)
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
                row = z[i].copy()
                row[yi] = -1e18
                ru = int(np.argmax(row))
                z[i, yi], z[i, ru] = z[i, ru], z[i, yi]
                if z[i, ru] <= z[i, yi]:
                    z[i, ru] = z[i, yi] + 1e-6
        else:
            if pi_hat != yi:
                z[i, yi], z[i, pi_hat] = z[i, pi_hat], z[i, yi]
                if z[i, yi] <= z[i, pi_hat]:
                    z[i, yi] = z[i, pi_hat] + 1e-6
    return softmax(z, axis=1)


def fit_temperature(val_logits: np.ndarray, y_val: np.ndarray) -> float:
    """Standard NLL temperature scaling (Guo et al., 2017) fit strictly on validation."""
    z = val_logits.astype(np.float64)
    y = y_val.astype(np.int64)
    idx = np.arange(len(y))

    def nll(T: float) -> float:
        zt = z / T
        return float(np.mean(logsumexp(zt, axis=1) - zt[idx, y]))

    res = minimize_scalar(nll, bounds=(0.15, 10.0), method="bounded")
    return float(res.x)


def find_zero_crossing(rates: List[float], deltas: List[float]) -> float | None:
    for i in range(len(rates) - 1):
        if deltas[i] > 0.0 and deltas[i + 1] <= 0.0:
            t = deltas[i] / (deltas[i] - deltas[i + 1])
            return round(100.0 * (rates[i] + t * (rates[i + 1] - rates[i])), 1)
    if all(d <= 0.0 for d in deltas):
        return 0.0
    if all(d > 0.0 for d in deltas):
        return 100.0
    return None


# ============================================================================
# Exact Dataset-Level Paired Bootstrap: Macro-F1, Micro-Acc, CoNLL Entity-F1
# ============================================================================
def _macro_f1_from_preds_batch(y_true: np.ndarray, preds: np.ndarray, boot_idx: np.ndarray, n_classes: int) -> np.ndarray:
    """Fast exact dataset-level Macro-F1 over `boot_idx` of shape (B, N)."""
    B, N = boot_idx.shape
    # Precompute indicator arrays per sample (N, C) for fast matmul-like counting via bincount or one-hot
    # Since N <= 4700 and C <= 134, summing per-class counts via index is blazing fast!
    y_b = y_true[boot_idx]  # (B, N)
    p_b = preds[boot_idx]   # (B, N)
    f1s = np.zeros(B, dtype=np.float64)
    for b in range(B):
        yb, pb = y_b[b], p_b[b]
        tp = np.bincount(yb[yb == pb], minlength=n_classes).astype(np.float64)
        pred_c = np.bincount(pb, minlength=n_classes).astype(np.float64)
        gold_c = np.bincount(yb, minlength=n_classes).astype(np.float64)
        denom = pred_c + gold_c
        present = denom > 0
        c_f1 = np.zeros(n_classes, dtype=np.float64)
        c_f1[present] = 2.0 * tp[present] / denom[present]
        # sklearn average='macro' divides by number of classes present in union(y_true, y_pred)
        f1s[b] = 100.0 * float(c_f1[present].mean())
    return f1s


def paired_bootstrap_macro_f1_multiseed(
    preds_a_list: List[np.ndarray],
    preds_b_list: List[np.ndarray],
    y_true: np.ndarray,
    n_classes: int,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Exact paired bootstrap on 3-seed-averaged dataset-level Macro-F1 (preserves sample size N)."""
    rng = np.random.default_rng(seed)
    N = len(y_true)
    boot_idx = rng.integers(0, N, size=(n_boot, N))
    obs_a = np.mean([100.0 * f1_score(y_true, pa, average="macro", zero_division=0) for pa in preds_a_list])
    obs_b = np.mean([100.0 * f1_score(y_true, pb, average="macro", zero_division=0) for pb in preds_b_list])
    obs_diff = float(obs_a - obs_b)

    diffs = np.zeros(n_boot, dtype=np.float64)
    for pa, pb in zip(preds_a_list, preds_b_list):
        fa = _macro_f1_from_preds_batch(y_true, pa, boot_idx, n_classes)
        fb = _macro_f1_from_preds_batch(y_true, pb, boot_idx, n_classes)
        diffs += (fa - fb)
    diffs /= len(preds_a_list)

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float(np.mean(diffs <= 0.0)), float(np.mean(diffs >= 0.0))))
    return {"diff": round(obs_diff, 2), "ci_lo": round(float(lo), 2), "ci_hi": round(float(hi), 2), "p_raw": round(p, 5)}


def paired_bootstrap_micro_acc_multiseed(
    preds_a_list: List[np.ndarray],
    preds_b_list: List[np.ndarray],
    y_true: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    N = len(y_true)
    diff_per_sample = np.mean([(pa == y_true).astype(np.float64) - (pb == y_true).astype(np.float64) for pa, pb in zip(preds_a_list, preds_b_list)], axis=0)
    obs = 100.0 * float(diff_per_sample.mean())
    boots = 100.0 * diff_per_sample[rng.integers(0, N, size=(n_boot, N))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float(np.mean(boots <= 0.0)), float(np.mean(boots >= 0.0))))
    return {"diff": round(obs, 2), "ci_lo": round(float(lo), 2), "ci_hi": round(float(hi), 2), "p_raw": round(p, 5)}


def _per_utt_span_counts(pred_ids: np.ndarray, gold_ids: np.ndarray, lengths: np.ndarray, bio_tags: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = len(lengths)
    tp = np.zeros(N, dtype=np.int32)
    fp = np.zeros(N, dtype=np.int32)
    fn = np.zeros(N, dtype=np.int32)
    for i in range(N):
        L = int(lengths[i])
        ps = extract_bio_spans(pred_ids[i], L, bio_tags)
        gs = extract_bio_spans(gold_ids[i], L, bio_tags)
        inter = len(ps & gs)
        tp[i] = inter
        fp[i] = len(ps) - inter
        fn[i] = len(gs) - inter
    return tp, fp, fn


def paired_bootstrap_bio_entity_f1_multiseed(
    preds_a_list: List[np.ndarray],
    preds_b_list: List[np.ndarray],
    y_bio: np.ndarray,
    lengths: np.ndarray,
    bio_tags: List[str],
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Exact dataset-level CoNLL Entity-F1 paired bootstrap (vectorized over per-utterance TP/FP/FN!)."""
    rng = np.random.default_rng(seed)
    N = len(lengths)
    boot_idx = rng.integers(0, N, size=(n_boot, N))
    obs_diffs = []
    boot_diffs = np.zeros(n_boot, dtype=np.float64)
    for pa, pb in zip(preds_a_list, preds_b_list):
        tpa, fpa, fna = _per_utt_span_counts(pa, y_bio, lengths, bio_tags)
        tpb, fpb, fnb = _per_utt_span_counts(pb, y_bio, lengths, bio_tags)
        f1a_obs = 100.0 * (2.0 * tpa.sum()) / max(1, 2 * tpa.sum() + fpa.sum() + fna.sum())
        f1b_obs = 100.0 * (2.0 * tpb.sum()) / max(1, 2 * tpb.sum() + fpb.sum() + fnb.sum())
        obs_diffs.append(f1a_obs - f1b_obs)

        ta = tpa[boot_idx].sum(axis=1)
        fa = fpa[boot_idx].sum(axis=1)
        na = fna[boot_idx].sum(axis=1)
        tb = tpb[boot_idx].sum(axis=1)
        fb = fpb[boot_idx].sum(axis=1)
        nb = fnb[boot_idx].sum(axis=1)
        f1a_b = 100.0 * (2.0 * ta) / np.clip(2 * ta + fa + na, 1, None)
        f1b_b = 100.0 * (2.0 * tb) / np.clip(2 * tb + fb + nb, 1, None)
        boot_diffs += (f1a_b - f1b_b)

    obs_diff = float(np.mean(obs_diffs))
    boot_diffs /= len(preds_a_list)
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float(np.mean(boot_diffs <= 0.0)), float(np.mean(boot_diffs >= 0.0))))
    return {"diff": round(obs_diff, 2), "ci_lo": round(float(lo), 2), "ci_hi": round(float(hi), 2), "p_raw": round(p, 5)}


# ============================================================================
# Custom Flexible Calibrated Gate (Supports Subset Features, Clean-Val-Only, LOSO)
# ============================================================================
def fit_multiclass_gate_custom(
    val_za: np.ndarray,
    val_zm: np.ndarray,
    y_val_aux: np.ndarray,
    y_val_main: np.ndarray,
    M_clean: np.ndarray,
    feat_idx: List[int],
    view_names: List[str],
    seed: int = 1042,
    gamma: float = 1.0,
    C: float = 0.25,
) -> Tuple[StandardScaler, LogisticRegression]:
    p_aux = softmax(val_za.astype(np.float64), axis=1)
    p_main = softmax(val_zm.astype(np.float64), axis=1)
    z0 = val_zm.astype(np.float64)
    V_clean = (M_clean > 0.0).astype(np.float64)
    Md, Vd = corrupt_knowledge_matrix(M_clean, "drop", 0.40, seed=seed + 1, row_normalize=True)
    Mw, Vw = corrupt_knowledge_matrix(M_clean, "wrong_rows", 0.40, seed=seed + 2, row_normalize=True)
    pi_e30 = inject_aux_errors_entropy_preserving(val_za, y_val_aux, 0.30, seed=seed + 3)
    all_views = {"clean": (p_aux, M_clean, V_clean), "err30": (pi_e30, M_clean, V_clean), "drop40": (p_aux, Md, Vd), "wrong40": (p_aux, Mw, Vw)}

    b_ok = (np.argmax(z0, axis=1) == y_val_main)
    Xl, yl = [], []
    for vn in view_names:
        pi_v, M_v, V_v = all_views[vn]
        lp = np.log(np.clip(pi_v @ M_v, 1e-6, 1.0))
        f_ok = (np.argmax(z0 + gamma * lp, axis=1) == y_val_main)
        keep = ((~b_ok) & f_ok) | (b_ok & (~f_ok))
        if keep.sum() > 0:
            feats = extract_multiclass_chrg_features(p_main, pi_v, M_v, V_v)[:, feat_idx]
            Xl.append(feats[keep])
            yl.append(f_ok[keep].astype(np.int64))
    X = np.concatenate(Xl, axis=0)
    Y = np.concatenate(yl, axis=0)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=500).fit(sc.transform(X), Y)
    return sc, clf


def fit_bio_gate_custom(
    val_za: np.ndarray,
    val_zbio: np.ndarray,
    y_val_aux: np.ndarray,
    y_val_bio: np.ndarray,
    val_lens: np.ndarray,
    M_clean: np.ndarray,
    feat_idx: List[int],
    view_names: List[str],
    seed: int = 1042,
    gamma: float = 1.0,
    C: float = 0.25,
) -> Tuple[StandardScaler, LogisticRegression]:
    p_aux = softmax(val_za.astype(np.float64), axis=1)
    z0 = val_zbio.astype(np.float32)
    q_slot, q_ent, valid = compute_bio_token_slot_probs(z0, val_lens)
    V_clean = (M_clean > 0.0).astype(np.float64)
    Md, Vd = corrupt_knowledge_matrix(M_clean, "drop", 0.40, seed=seed + 1, row_normalize=False)
    Mw, Vw = corrupt_knowledge_matrix(M_clean, "wrong_rows", 0.40, seed=seed + 2, row_normalize=False)
    pi_e30 = inject_aux_errors_entropy_preserving(val_za, y_val_aux, 0.30, seed=seed + 3)
    all_views = {"clean": (p_aux, M_clean, V_clean), "err30": (pi_e30, M_clean, V_clean), "drop40": (p_aux, Md, Vd), "wrong40": (p_aux, Mw, Vw)}

    b_ok = (np.argmax(z0, axis=-1) == y_val_bio)
    Xl, yl = [], []
    for vn in view_names:
        pi_v, M_v, V_v = all_views[vn]
        rm = np.clip(M_v.max(axis=1, keepdims=True), 1e-6, None)
        lp_bio = _slot_vec_to_bio_vec(np.log(np.clip(pi_v @ np.clip(M_v / rm, 0.0, 1.0), 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
        f_ok = (np.argmax(z0 + gamma * lp_bio, axis=-1) == y_val_bio)
        keep = valid & (((~b_ok) & f_ok) | (b_ok & (~f_ok)))
        if keep.sum() > 0:
            feats = BioCHRGCalib._extract_features(pi_v, q_slot, q_ent, M_v, V_v)[..., feat_idx]
            Xl.append(feats[keep])
            yl.append(f_ok[keep].astype(np.int64))
    X = np.concatenate(Xl, axis=0)
    Y = np.concatenate(yl, axis=0)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=500).fit(sc.transform(X), Y)
    return sc, clf


# ============================================================================
# Part 1 & 2: Core Multiclass Benchmarks (WOS-46985 & GoEmotions)
# ============================================================================
def run_multiclass_hardening(ds_key: str, pat: str, p3_dir: Path, aux_grid_rows: list, fair_rows: list, alt_rows: list, boot_rows: list, w2_rows: list) -> dict:
    print(f"\n=== [Phase4 Multiclass Hardening] {ds_key} ===", flush=True)
    aux_grid_acc = {(ev, er): {} for ev in EPS_VALS for er in AUX_GRID_RATES}
    fair_acc = {}  # regime -> method -> list[macro_f1]
    fair_micro = {}
    alt_acc = {}   # base_name -> regime -> method -> list[macro_f1]
    strat_check = {r: {} for r in [0.10, 0.20, 0.30, 0.50]}

    # Store per-seed predictions for exact Macro-F1 & Micro-Acc paired bootstrap across ALL 6 pre-registered regimes!
    pre6 = ["eps00_err50_ep", "eps00_drop50", "eps00_wrong40", "eps00_perm", "eps30_real", "eps30_wrong40"]
    pred_store = {r: {m: [] for m in ["NoConst", "EntGate", "TempScaled_EntGate", "Calib_EntGate", "Matched_ConstGate", "CHRG_Compat", "CHRG_Calib"]} for r in pre6}
    y_test_ref = None
    n_classes = None

    for seed in SEEDS:
        d = np.load(p3_dir / pat.format(seed=seed))
        M = d["M_clean"].astype(np.float64)
        V = (M > 0.0).astype(np.float64)
        n_classes = M.shape[1]
        y_va, y_vm = d["y_val_aux"], d["y_val_main"]
        y_ta, y_tm = d["y_test_aux"], d["y_test_main"]
        y_test_ref = y_tm

        # Fit fair baselines strictly on validation
        T_aux = fit_temperature(d["val_za"], y_va)
        sc_full, clf_full = fit_multiclass_gate_custom(d["val_za"], d["val_zm"], y_va, y_vm, M, [0, 1, 2, 3, 4, 5, 6], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)
        sc_ent, clf_ent = fit_multiclass_gate_custom(d["val_za"], d["val_zm"], y_va, y_vm, M, [3], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)
        sc_2f, clf_2f = fit_multiclass_gate_custom(d["val_za"], d["val_zm"], y_va, y_vm, M, [4, 0], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)
        sc_cln, clf_cln = fit_multiclass_gate_custom(d["val_za"], d["val_zm"], y_va, y_vm, M, [0, 1, 2, 3, 4, 5, 6], ["clean"], seed=1000 + seed)
        # Leave-One-Stress-Out (LOSO) classifiers
        sc_no_err, clf_no_err = fit_multiclass_gate_custom(d["val_za"], d["val_zm"], y_va, y_vm, M, [0, 1, 2, 3, 4, 5, 6], ["clean", "drop40", "wrong40"], seed=1000 + seed)
        sc_no_drp, clf_no_drp = fit_multiclass_gate_custom(d["val_za"], d["val_zm"], y_va, y_vm, M, [0, 1, 2, 3, 4, 5, 6], ["clean", "err30", "wrong40"], seed=1000 + seed)
        sc_no_wrg, clf_no_wrg = fit_multiclass_gate_custom(d["val_za"], d["val_zm"], y_va, y_vm, M, [0, 1, 2, 3, 4, 5, 6], ["clean", "err30", "drop40"], seed=1000 + seed)

        w2_rows.append({
            "dataset": ds_key, "seed": seed,
            "w_main_neg_ent": round(float(clf_2f.coef_[0][0]), 4),
            "w_compat_V": round(float(clf_2f.coef_[0][1]), 4),
            "bias": round(float(clf_2f.intercept_[0]), 4),
            "T_aux": round(T_aux, 3),
        })

        # Matched mean constant gate c = E[g_CHRG_Calib] on clean validation
        p_va_c = softmax(d["val_za"].astype(np.float64), axis=1)
        p_vm_c = softmax(d["val_zm"].astype(np.float64), axis=1)
        f_val_full = extract_multiclass_chrg_features(p_vm_c, p_va_c, M, V)
        c_matched = float(np.mean(clf_full.predict_proba(sc_full.transform(f_val_full))[:, 1] ** 2))

        def eval_all_methods(zm, pm, za_for_temp, pi, Mu, Vu, loso_pair=None) -> Dict[str, np.ndarray]:
            z0 = zm.astype(np.float64)
            prior = np.clip(pi @ Mu, 1e-6, 1.0)
            lp = np.log(prior)
            ind = prior / np.clip(prior.sum(axis=1, keepdims=True), 1e-8, None)

            z_hm = z0.copy()
            mv = Vu[np.argmax(pi, axis=1)]
            for i in range(len(z_hm)):
                if mv[i].sum() > 0:
                    z_hm[i, mv[i] == 0.0] = -1e9

            # Temperature-scaled pi (apply T_aux to log(pi) so it works identically on real AND entropy-preserving swapped pi!)
            log_pi = np.log(np.clip(pi, 1e-12, 1.0))
            pi_temp = softmax(log_pi / T_aux, axis=1)

            feats = extract_multiclass_chrg_features(pm, pi, Mu, Vu)
            g_ent = (1.0 - entropy_norm(pi))[:, None]
            g_tent = (1.0 - entropy_norm(pi_temp))[:, None]
            g_cent = (clf_ent.predict_proba(sc_ent.transform(feats[:, [3]]))[:, 1] ** 2)[:, None]
            g_main = entropy_norm(pm)[:, None]
            g_cmp = np.clip(np.sum(pm * (pi @ Vu), axis=1), 0.0, 1.0)[:, None]
            g_jsd = (1.0 - jsd_norm(pm, ind))[:, None]
            g_hyb = g_cmp * (0.5 + 0.5 * g_jsd)
            g_cal = (clf_full.predict_proba(sc_full.transform(feats))[:, 1] ** 2)[:, None]
            g_2f = (clf_2f.predict_proba(sc_2f.transform(feats[:, [4, 0]]))[:, 1] ** 2)[:, None]
            g_cln = (clf_cln.predict_proba(sc_cln.transform(feats))[:, 1] ** 2)[:, None]

            preds = {
                "NoConst": np.argmax(z0, 1),
                "HardMask": np.argmax(z_hm, 1),
                "LogBarrier_Fix": np.argmax(z0 + lp, 1),
                "EntGate": np.argmax(z0 + g_ent * lp, 1),
                "TempScaled_EntGate": np.argmax(z0 + g_tent * np.log(np.clip(pi_temp @ Mu, 1e-6, 1.0)), 1),
                "Calib_EntGate": np.argmax(z0 + g_cent * lp, 1),
                "Matched_ConstGate": np.argmax(z0 + c_matched * lp, 1),
                "MainUncert_Analytic": np.argmax(z0 + g_main * lp, 1),
                "CHRG_Compat": np.argmax(z0 + g_cmp * lp, 1),
                "CHRG_Hybrid": np.argmax(z0 + g_hyb * lp, 1),
                "CHRG_Calib": np.argmax(z0 + g_cal * lp, 1),
                "CHRG_Calib_2Feat": np.argmax(z0 + g_2f * lp, 1),
                "CHRG_Calib_CleanVal": np.argmax(z0 + g_cln * lp, 1),
            }
            if loso_pair is not None:
                sc_l, clf_l = loso_pair
                g_loso = (clf_l.predict_proba(sc_l.transform(feats))[:, 1] ** 2)[:, None]
                preds["CHRG_Calib_LOSO"] = np.argmax(z0 + g_loso * lp, 1)
            return preds

        # --- 1. Full 2D Grid with ENTROPY-PRESERVING do(p_aux) ---
        for eps_val, etag in zip(EPS_VALS, EPS_TAGS):
            za = d[f"te_{etag}_za"].astype(np.float64)
            zm = d[f"te_{etag}_zm"].astype(np.float64)
            pm = softmax(zm, axis=1)
            for er in AUX_GRID_RATES:
                pi_ep = inject_aux_errors_entropy_preserving(za, y_ta, er, seed=seed)
                # Fast subset for 55-cell grid
                prior = np.clip(pi_ep @ M, 1e-6, 1.0)
                lp = np.log(prior)
                ind = prior / np.clip(prior.sum(axis=1, keepdims=True), 1e-8, None)
                g_ent = (1.0 - entropy_norm(pi_ep))[:, None]
                pi_t = softmax(np.log(np.clip(pi_ep, 1e-12, 1.0)) / T_aux, axis=1)
                g_tent = (1.0 - entropy_norm(pi_t))[:, None]
                g_cmp = np.clip(np.sum(pm * (pi_ep @ V), axis=1), 0.0, 1.0)[:, None]
                g_hyb = g_cmp * (0.5 + 0.5 * (1.0 - jsd_norm(pm, ind))[:, None])
                feats = extract_multiclass_chrg_features(pm, pi_ep, M, V)
                g_cal = (clf_full.predict_proba(sc_full.transform(feats))[:, 1] ** 2)[:, None]
                grid_preds = {
                    "NoConst": np.argmax(zm, 1),
                    "LogBarrier_Fix": np.argmax(zm + lp, 1),
                    "EntGate": np.argmax(zm + g_ent * lp, 1),
                    "TempScaled_EntGate": np.argmax(zm + g_tent * np.log(np.clip(pi_t @ M, 1e-6, 1.0)), 1),
                    "Matched_ConstGate": np.argmax(zm + c_matched * lp, 1),
                    "CHRG_Compat": np.argmax(zm + g_cmp * lp, 1),
                    "CHRG_Hybrid": np.argmax(zm + g_hyb * lp, 1),
                    "CHRG_Calib": np.argmax(zm + g_cal * lp, 1),
                }
                for m, pr in grid_preds.items():
                    f1v = 100.0 * float(f1_score(y_tm, pr, average="macro", zero_division=0))
                    aux_grid_acc[(eps_val, er)].setdefault(m, []).append(f1v)

        # --- 1b. Stratified Real-Sample Resampling Sanity Check (eps=00, untouched logits!) ---
        za0 = d["te_eps_00_za"].astype(np.float64)
        zm0 = d["te_eps_00_zm"].astype(np.float64)
        pa0, pm0 = softmax(za0, axis=1), softmax(zm0, axis=1)
        ok_idx = np.where(np.argmax(pa0, 1) == y_ta)[0]
        err_idx = np.where(np.argmax(pa0, 1) != y_ta)[0]
        preds_real0 = eval_all_methods(zm0, pm0, za0, pa0, M, V)
        rng_s = np.random.default_rng(7000 + seed)
        for r_t in [0.10, 0.20, 0.30, 0.50]:
            n_e = int(round(r_t * len(y_tm)))
            n_o = len(y_tm) - n_e
            s_idx = np.concatenate([rng_s.choice(ok_idx, n_o, replace=True), rng_s.choice(err_idx, n_e, replace=True)])
            for m in ["NoConst", "LogBarrier_Fix", "EntGate", "TempScaled_EntGate", "CHRG_Compat", "CHRG_Calib"]:
                f1v = 100.0 * float(f1_score(y_tm[s_idx], preds_real0[m][s_idx], average="macro", zero_division=0))
                strat_check[r_t].setdefault(m, []).append(f1v)

        # --- 2. Fair Baseline Regimes (including K=10 independent KB draws!) ---
        za30 = d["te_eps_30_za"].astype(np.float64)
        zm30 = d["te_eps_30_zm"].astype(np.float64)
        pa30, pm30 = softmax(za30, axis=1), softmax(zm30, axis=1)

        single_cfgs = [
            ("eps00_real", zm0, pm0, za0, pa0, M, V, (sc_cln, clf_cln)),
            ("eps30_real", zm30, pm30, za30, pa30, M, V, (sc_cln, clf_cln)),
            ("eps00_ora0_ep", zm0, pm0, za0, inject_aux_errors_entropy_preserving(za0, y_ta, 0.0, seed=seed), M, V, (sc_no_err, clf_no_err)),
            ("eps00_err30_ep", zm0, pm0, za0, inject_aux_errors_entropy_preserving(za0, y_ta, 0.30, seed=seed), M, V, (sc_no_err, clf_no_err)),
            ("eps00_err50_ep", zm0, pm0, za0, inject_aux_errors_entropy_preserving(za0, y_ta, 0.50, seed=seed), M, V, (sc_no_err, clf_no_err)),
        ]
        for rname, zm_r, pm_r, za_r, pi_r, Mu, Vu, lp_pair in single_cfgs:
            preds = eval_all_methods(zm_r, pm_r, za_r, pi_r, Mu, Vu, loso_pair=lp_pair)
            for m, pr in preds.items():
                fair_acc.setdefault(rname, {}).setdefault(m, []).append(100.0 * float(f1_score(y_tm, pr, average="macro", zero_division=0)))
                fair_micro.setdefault(rname, {}).setdefault(m, []).append(100.0 * float(np.mean(pr == y_tm)))
                if rname in pred_store and m in pred_store[rname]:
                    pred_store[rname][m].append(pr)

        # K=10 KB draws for drop_50, wrong_40, permuted_M (and eps30_wrong40 for bootstrap)
        kb_cfgs = [
            ("eps00_drop50", zm0, pm0, za0, pa0, "drop", 0.50, (sc_no_drp, clf_no_drp)),
            ("eps00_wrong40", zm0, pm0, za0, pa0, "wrong_rows", 0.40, (sc_no_wrg, clf_no_wrg)),
            ("eps00_perm", zm0, pm0, za0, pa0, "permute", 1.0, (sc_full, clf_full)),  # perm is never in val views!
            ("eps30_wrong40", zm30, pm30, za30, pa30, "wrong_rows", 0.40, (sc_no_wrg, clf_no_wrg)),
        ]
        for rname, zm_r, pm_r, za_r, pi_r, kmode, krate, lp_pair in kb_cfgs:
            k_f1, k_acc = {}, {}
            for draw in range(K_KB_DRAWS):
                Mk, Vk = corrupt_knowledge_matrix(M, kmode, krate, seed=seed + draw * 100, row_normalize=True)
                preds = eval_all_methods(zm_r, pm_r, za_r, pi_r, Mk, Vk, loso_pair=lp_pair)
                for m, pr in preds.items():
                    k_f1.setdefault(m, []).append(100.0 * float(f1_score(y_tm, pr, average="macro", zero_division=0)))
                    k_acc.setdefault(m, []).append(100.0 * float(np.mean(pr == y_tm)))
                    if draw == 0 and rname in pred_store and m in pred_store[rname]:
                        pred_store[rname][m].append(pr)
            for m in k_f1:
                fair_acc.setdefault(rname, {}).setdefault(m, []).append(float(np.mean(k_f1[m])))
                fair_micro.setdefault(rname, {}).setdefault(m, []).append(float(np.mean(k_acc[m])))

        # --- 3. Alternative Constraint Bases (R2-M3) ---
        # Base A: Smoothed LogBarrier (0.95*M + 0.05*U); Base B: Prior-Debiased LLR; Base C: ProbMix MoE
        p_prior = np.bincount(y_vm, minlength=n_classes).astype(np.float64)
        p_prior = (p_prior + 1.0) / (p_prior.sum() + n_classes)
        Md50, Vd50 = corrupt_knowledge_matrix(M, "drop", 0.50, seed=seed, row_normalize=True)
        Mw40, Vw40 = corrupt_knowledge_matrix(M, "wrong_rows", 0.40, seed=seed, row_normalize=True)
        Mp, Vp = corrupt_knowledge_matrix(M, "permute", 1.0, seed=seed, row_normalize=True)
        pi_e50 = inject_aux_errors_entropy_preserving(za0, y_ta, 0.50, seed=seed)

        for rname, pi_r, Mu, Vu in [
            ("clean_real", pa0, M, V),
            ("err50_ep", pi_e50, M, V),
            ("drop50", pa0, Md50, Vd50),
            ("wrong40", pa0, Mw40, Vw40),
            ("perm", pa0, Mp, Vp),
        ]:
            g_ent = (1.0 - entropy_norm(pi_r))[:, None]
            g_cmp = np.clip(np.sum(pm0 * (pi_r @ Vu), axis=1), 0.0, 1.0)[:, None]
            # Base A: Laplace-smoothed LogBarrier (lambda=0.05)
            Ms = 0.95 * Mu + 0.05 * (1.0 / n_classes)
            lps = np.log(np.clip(pi_r @ Ms, 1e-6, 1.0))
            for m, z_out in [("Fix", zm0 + lps), ("EntGate", zm0 + g_ent * lps), ("CHRG_Compat", zm0 + g_cmp * lps)]:
                alt_acc.setdefault("Smoothed_LogBarrier", {}).setdefault(rname, {}).setdefault(m, []).append(
                    100.0 * float(f1_score(y_tm, np.argmax(z_out, 1), average="macro", zero_division=0))
                )
            # Base B: Prior-Debiased LLR: log((pi @ M_smooth) / p_prior)
            llr = np.log(np.clip(pi_r @ Ms, 1e-6, 1.0)) - np.log(p_prior[None, :])
            for m, z_out in [("Fix", zm0 + llr), ("EntGate", zm0 + g_ent * llr), ("CHRG_Compat", zm0 + g_cmp * llr)]:
                alt_acc.setdefault("Debiased_LLR", {}).setdefault(rname, {}).setdefault(m, []).append(
                    100.0 * float(f1_score(y_tm, np.argmax(z_out, 1), average="macro", zero_division=0))
                )
            # Base C: Probability-space convex mixture (1 - 0.5*g)*p_main + (0.5*g)*(pi @ M)
            q_ind = np.clip(pi_r @ Mu, 1e-8, 1.0)
            q_ind = q_ind / q_ind.sum(axis=1, keepdims=True)
            for m, w_g in [("Fix", 0.5 * np.ones_like(g_ent)), ("EntGate", 0.5 * g_ent), ("CHRG_Compat", 0.5 * g_cmp)]:
                p_mix = (1.0 - w_g) * pm0 + w_g * q_ind
                alt_acc.setdefault("ProbMix_MoE", {}).setdefault(rname, {}).setdefault(m, []).append(
                    100.0 * float(f1_score(y_tm, np.argmax(p_mix, 1), average="macro", zero_division=0))
                )

    # Export 2D entropy-preserving grid & phase boundaries
    phase_boundaries = {}
    for eps_val in EPS_VALS:
        phase_boundaries[f"eps_{eps_val:02d}"] = {}
        for er in AUX_GRID_RATES:
            cell = aux_grid_acc[(eps_val, er)]
            base_m = float(np.mean(cell["NoConst"]))
            for m, vs in cell.items():
                ms = mean_sd(vs)
                aux_grid_rows.append({"dataset": ds_key, "eps_pct": eps_val, "aux_err_pct": int(round(er * 100)), "method": m, "mean": ms["mean"], "sd": ms["sd"], "delta_vs_noconst": round(ms["mean"] - base_m, 2)})
        for m in ["LogBarrier_Fix", "EntGate", "TempScaled_EntGate", "Matched_ConstGate", "CHRG_Compat", "CHRG_Hybrid", "CHRG_Calib"]:
            deltas = [float(np.mean(aux_grid_acc[(eps_val, er)][m])) - float(np.mean(aux_grid_acc[(eps_val, er)]["NoConst"])) for er in AUX_GRID_RATES]
            phase_boundaries[f"eps_{eps_val:02d}"][m] = find_zero_crossing(AUX_GRID_RATES, deltas)

    # Export Fair Baselines Table
    fair_summary = {}
    for rname, mdict in fair_acc.items():
        fair_summary[rname] = {}
        for m, vs in mdict.items():
            ms_f1 = mean_sd(vs)
            ms_ac = mean_sd(fair_micro[rname][m])
            fair_summary[rname][m] = {"macro_f1": ms_f1, "micro_acc": ms_ac}
            fair_rows.append({"dataset": ds_key, "regime": rname, "method": m, "macro_f1_mean": ms_f1["mean"], "macro_f1_sd": ms_f1["sd"], "micro_acc_mean": ms_ac["mean"], "micro_acc_sd": ms_ac["sd"]})

    # Export Alternative Bases
    alt_summary = {}
    for bname, rdict in alt_acc.items():
        alt_summary[bname] = {}
        for rname, mdict in rdict.items():
            alt_summary[bname][rname] = {m: mean_sd(vs) for m, vs in mdict.items()}
            for m, vs in mdict.items():
                ms = mean_sd(vs)
                alt_rows.append({"dataset": ds_key, "base": bname, "regime": rname, "method": m, "macro_f1_mean": ms["mean"], "macro_f1_sd": ms["sd"]})

    # Exact Macro-F1 & Micro-Acc Paired Bootstrap across ALL 6 pre-registered regimes (Holm m=6!)
    boot_out = {}
    for pair_lbl, m_a, m_b in [
        ("CHRG_Calib_vs_EntGate", "CHRG_Calib", "EntGate"),
        ("CHRG_Calib_vs_TempScaledEnt", "CHRG_Calib", "TempScaled_EntGate"),
        ("CHRG_Compat_vs_EntGate", "CHRG_Compat", "EntGate"),
    ]:
        res_f1, res_ac = {}, {}
        p_f1, p_ac = [], []
        for rname in pre6:
            bf1 = paired_bootstrap_macro_f1_multiseed(pred_store[rname][m_a], pred_store[rname][m_b], y_test_ref, n_classes)
            bac = paired_bootstrap_micro_acc_multiseed(pred_store[rname][m_a], pred_store[rname][m_b], y_test_ref)
            res_f1[rname], res_ac[rname] = bf1, bac
            p_f1.append(bf1["p_raw"])
            p_ac.append(bac["p_raw"])
        for rname, pf, pa in zip(pre6, holm_bonferroni(p_f1), holm_bonferroni(p_ac)):
            res_f1[rname]["p_holm"] = pf
            res_ac[rname]["p_holm"] = pa
            boot_rows.append({
                "dataset": ds_key, "comparison": pair_lbl, "regime": rname, "metric": "Macro-F1",
                **res_f1[rname], "micro_acc_diff": res_ac[rname]["diff"], "micro_acc_p_holm": pa,
            })
        boot_out[pair_lbl] = {"macro_f1": res_f1, "micro_acc": res_ac}

    print(f"  [{ds_key}] EntPres zero-crossings eps00: {phase_boundaries['eps_00']}", flush=True)
    return {
        "phase_boundaries_entpres": phase_boundaries,
        "stratified_real_check": {str(k): {m: mean_sd(v) for m, v in md.items()} for k, md in strat_check.items()},
        "fair_baselines": fair_summary,
        "alternative_bases": alt_summary,
        "exact_bootstrap_m6": boot_out,
    }


# ============================================================================
# Part 3: BIO Benchmarks (MASSIVE en-US & ru-RU)
# ============================================================================
def run_bio_hardening(ds_key: str, pat: str, p3_dir: Path, aux_grid_rows: list, fair_rows: list, boot_rows: list, w2_rows: list) -> dict:
    print(f"\n=== [Phase4 BIO Hardening] {ds_key} ===", flush=True)
    aux_grid_acc = {(ev, er): {} for ev in EPS_VALS for er in AUX_GRID_RATES}
    fair_acc = {}
    pre6 = ["eps00_err50_ep", "eps00_drop50", "eps00_wrong40", "eps00_perm", "eps30_real", "eps30_wrong40"]
    pred_store = {r: {m: [] for m in ["NoConst", "EntGate", "TempScaled_EntGate", "Calib_EntGate", "Matched_ConstGate", "CHRG_Compat", "CHRG_TokCompat", "CHRG_Calib"]} for r in pre6}
    y_bio_ref = lens_ref = bio_tags_ref = None
    unified_flip_auroc = []

    for seed in SEEDS:
        d = np.load(p3_dir / pat.format(seed=seed), allow_pickle=True)
        M = d["M_clean"].astype(np.float64)
        V = (M > 0.0).astype(np.float64)
        bio_tags = [str(x) for x in d["bio_tags"].tolist()]
        y_va, y_vb, v_lens = d["y_val_aux"], d["y_val_bio"], d["val_lens"]
        y_ta, y_tb, t_lens = d["y_test_aux"], d["y_test_bio"], d["test_lens"]
        y_bio_ref, lens_ref, bio_tags_ref = y_tb, t_lens, bio_tags

        T_aux = fit_temperature(d["val_za"], y_va)
        sc_full, clf_full = fit_bio_gate_custom(d["val_za"], d["val_zbio"], y_va, y_vb, v_lens, M, [0, 1, 2, 3, 4, 5], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)
        sc_ent, clf_ent = fit_bio_gate_custom(d["val_za"], d["val_zbio"], y_va, y_vb, v_lens, M, [3], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)
        sc_2f, clf_2f = fit_bio_gate_custom(d["val_za"], d["val_zbio"], y_va, y_vb, v_lens, M, [5, 0], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)
        sc_cln, clf_cln = fit_bio_gate_custom(d["val_za"], d["val_zbio"], y_va, y_vb, v_lens, M, [0, 1, 2, 3, 4, 5], ["clean"], seed=1000 + seed)
        sc_no_err, clf_no_err = fit_bio_gate_custom(d["val_za"], d["val_zbio"], y_va, y_vb, v_lens, M, [0, 1, 2, 3, 4, 5], ["clean", "drop40", "wrong40"], seed=1000 + seed)
        sc_no_drp, clf_no_drp = fit_bio_gate_custom(d["val_za"], d["val_zbio"], y_va, y_vb, v_lens, M, [0, 1, 2, 3, 4, 5], ["clean", "err30", "wrong40"], seed=1000 + seed)
        sc_no_wrg, clf_no_wrg = fit_bio_gate_custom(d["val_za"], d["val_zbio"], y_va, y_vb, v_lens, M, [0, 1, 2, 3, 4, 5], ["clean", "err30", "drop40"], seed=1000 + seed)

        w2_rows.append({
            "dataset": ds_key, "seed": seed,
            "w_main_neg_ent": round(float(clf_2f.coef_[0][0]), 4),  # tok_maxp
            "w_compat_V": round(float(clf_2f.coef_[0][1]), 4),      # tok_compat_V
            "bias": round(float(clf_2f.intercept_[0]), 4),
            "T_aux": round(T_aux, 3),
        })

        # Matched mean constant gate on valid entity tokens of clean validation
        p_va_c = softmax(d["val_za"].astype(np.float64), axis=1)
        qs_v, qe_v, val_v = compute_bio_token_slot_probs(d["val_zbio"].astype(np.float32), v_lens)
        fv_all = BioCHRGCalib._extract_features(p_va_c, qs_v, qe_v, M, V)
        c_matched = float(np.mean(clf_full.predict_proba(sc_full.transform(fv_all[val_v]))[:, 1] ** 2))

        def eval_bio_all(zb, qs, qe, pi, Mu, Vu, loso_pair=None) -> Dict[str, np.ndarray]:
            z0 = zb.astype(np.float32)
            rm = np.clip(Mu.max(axis=1, keepdims=True), 1e-6, None)
            M_rel = np.clip(Mu / rm, 0.0, 1.0)
            lp_bio = _slot_vec_to_bio_vec(np.log(np.clip(pi @ M_rel, 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]

            pi_t = softmax(np.log(np.clip(pi, 1e-12, 1.0)) / T_aux, axis=1)
            lp_bio_t = _slot_vec_to_bio_vec(np.log(np.clip(pi_t @ M_rel, 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
            g_tent = (1.0 - entropy_norm(pi_t)).astype(np.float32)[:, None, None]

            mv = Vu[np.argmax(pi, axis=1)]
            mask_bio = _slot_vec_to_bio_vec(mv.astype(np.float32), o_val=1.0)[:, None, :]
            z_hm = np.where(mask_bio > 0.0, z0, -1e4)

            sigs = compute_bio_chrg_signals(pi, qs, qe, Mu, Vu)
            feats = BioCHRGCalib._extract_features(pi, qs, qe, Mu, Vu)
            N, W, D = feats.shape
            g_cent = (clf_ent.predict_proba(sc_ent.transform(feats[..., [3]].reshape(-1, 1)))[:, 1] ** 2).reshape(N, W).astype(np.float32)
            g_cal = (clf_full.predict_proba(sc_full.transform(feats.reshape(-1, D)))[:, 1] ** 2).reshape(N, W).astype(np.float32)
            g_2f = (clf_2f.predict_proba(sc_2f.transform(feats[..., [5, 0]].reshape(-1, 2)))[:, 1] ** 2).reshape(N, W).astype(np.float32)
            g_cln = (clf_cln.predict_proba(sc_cln.transform(feats.reshape(-1, D)))[:, 1] ** 2).reshape(N, W).astype(np.float32)
            g_main = (1.0 - feats[..., 5]).astype(np.float32)  # 1 - tok_maxp

            preds = {
                "NoConst": np.argmax(z0, axis=-1),
                "HardMask": np.argmax(z_hm, axis=-1),
                "LogBarrier_Fix": np.argmax(z0 + lp_bio, axis=-1),
                "EntGate": np.argmax(z0 + sigs["g_ent"][:, :, None] * lp_bio, axis=-1),
                "TempScaled_EntGate": np.argmax(z0 + g_tent * lp_bio_t, axis=-1),
                "Calib_EntGate": np.argmax(z0 + g_cent[:, :, None] * lp_bio, axis=-1),
                "Matched_ConstGate": np.argmax(z0 + c_matched * lp_bio, axis=-1),
                "MainUncert_Analytic": np.argmax(z0 + g_main[:, :, None] * lp_bio, axis=-1),
                "CHRG_Compat": np.argmax(z0 + sigs["g_compat"][:, :, None] * lp_bio, axis=-1),
                "CHRG_TokCompat": np.argmax(z0 + sigs["g_tok_cmp"][:, :, None] * lp_bio, axis=-1),
                "CHRG_Hybrid": np.argmax(z0 + sigs["g_hybrid"][:, :, None] * lp_bio, axis=-1),
                "CHRG_Calib": np.argmax(z0 + g_cal[:, :, None] * lp_bio, axis=-1),
                "CHRG_Calib_2Feat": np.argmax(z0 + g_2f[:, :, None] * lp_bio, axis=-1),
                "CHRG_Calib_CleanVal": np.argmax(z0 + g_cln[:, :, None] * lp_bio, axis=-1),
            }
            if loso_pair is not None:
                sc_l, clf_l = loso_pair
                g_loso = (clf_l.predict_proba(sc_l.transform(feats.reshape(-1, D)))[:, 1] ** 2).reshape(N, W).astype(np.float32)
                preds["CHRG_Calib_LOSO"] = np.argmax(z0 + g_loso[:, :, None] * lp_bio, axis=-1)
            return preds

        # Unified BIO Flip-AUROC (AUD-04: entity-weighted mean of p^1!)
        za0 = d["te_eps_00_za"].astype(np.float64)
        zb0 = d["te_eps_00_zbio"].astype(np.float32)
        pa0 = softmax(za0, axis=1)
        qs0, qe0, _ = compute_bio_token_slot_probs(zb0, t_lens)
        rm0 = np.clip(M.max(axis=1, keepdims=True), 1e-6, None)
        lp0 = _slot_vec_to_bio_vec(np.log(np.clip(pa0 @ np.clip(M / rm0, 0.0, 1.0), 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
        _, b_sym = compute_span_f1(np.argmax(zb0, -1), y_tb, t_lens, bio_tags)
        _, f_sym = compute_span_f1(np.argmax(zb0 + lp0, -1), y_tb, t_lens, bio_tags)
        ch, hlp = (f_sym != b_sym), (f_sym < b_sym)
        f0 = BioCHRGCalib._extract_features(pa0, qs0, qe0, M, V)
        pr1 = clf_full.predict_proba(sc_full.transform(f0.reshape(-1, f0.shape[-1])))[:, 1].reshape(f0.shape[:2])
        s_p1 = np.where(qe0.sum(1) < 0.25, 1.0, (pr1 * qe0).sum(1) / np.clip(qe0.sum(1), 1e-6, None))
        unified_flip_auroc.append(float(roc_auc_score(hlp[ch].astype(int), s_p1[ch])))

        # 1. Full 2D Grid with ENTROPY-PRESERVING do(p_aux)
        for eps_val, etag in zip(EPS_VALS, EPS_TAGS):
            za = d[f"te_{etag}_za"].astype(np.float64)
            zb = d[f"te_{etag}_zbio"].astype(np.float32)
            qs, qe, _ = compute_bio_token_slot_probs(zb, t_lens)
            for er in AUX_GRID_RATES:
                pi_ep = inject_aux_errors_entropy_preserving(za, y_ta, er, seed=seed)
                lp_b = _slot_vec_to_bio_vec(np.log(np.clip(pi_ep @ np.clip(M / rm0, 0.0, 1.0), 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
                pi_t = softmax(np.log(np.clip(pi_ep, 1e-12, 1.0)) / T_aux, axis=1)
                lp_t = _slot_vec_to_bio_vec(np.log(np.clip(pi_t @ np.clip(M / rm0, 0.0, 1.0), 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
                sigs = compute_bio_chrg_signals(pi_ep, qs, qe, M, V)
                ft = BioCHRGCalib._extract_features(pi_ep, qs, qe, M, V)
                g_cal = (clf_full.predict_proba(sc_full.transform(ft.reshape(-1, ft.shape[-1])))[:, 1] ** 2).reshape(ft.shape[:2]).astype(np.float32)
                g_preds = {
                    "NoConst": np.argmax(zb, -1),
                    "LogBarrier_Fix": np.argmax(zb + lp_b, -1),
                    "EntGate": np.argmax(zb + sigs["g_ent"][:, :, None] * lp_b, -1),
                    "TempScaled_EntGate": np.argmax(zb + (1.0 - entropy_norm(pi_t)).astype(np.float32)[:, None, None] * lp_t, -1),
                    "Matched_ConstGate": np.argmax(zb + c_matched * lp_b, -1),
                    "CHRG_Compat": np.argmax(zb + sigs["g_compat"][:, :, None] * lp_b, -1),
                    "CHRG_TokCompat": np.argmax(zb + sigs["g_tok_cmp"][:, :, None] * lp_b, -1),
                    "CHRG_Calib": np.argmax(zb + g_cal[:, :, None] * lp_b, -1),
                }
                for m, pr in g_preds.items():
                    f1v, _ = compute_span_f1(pr, y_tb, t_lens, bio_tags)
                    aux_grid_acc[(eps_val, er)].setdefault(m, []).append(f1v)

        # 2. Fair Baseline Regimes + K=10 KB draws
        za30 = d["te_eps_30_za"].astype(np.float64)
        zb30 = d["te_eps_30_zbio"].astype(np.float32)
        pa30 = softmax(za30, axis=1)
        qs30, qe30, _ = compute_bio_token_slot_probs(zb30, t_lens)

        for rname, zb_r, qs_r, qe_r, pi_r, Mu, Vu, lp_pair in [
            ("eps00_real", zb0, qs0, qe0, pa0, M, V, (sc_cln, clf_cln)),
            ("eps30_real", zb30, qs30, qe30, pa30, M, V, (sc_cln, clf_cln)),
            ("eps00_ora0_ep", zb0, qs0, qe0, inject_aux_errors_entropy_preserving(za0, y_ta, 0.0, seed=seed), M, V, (sc_no_err, clf_no_err)),
            ("eps00_err50_ep", zb0, qs0, qe0, inject_aux_errors_entropy_preserving(za0, y_ta, 0.50, seed=seed), M, V, (sc_no_err, clf_no_err)),
        ]:
            preds = eval_bio_all(zb_r, qs_r, qe_r, pi_r, Mu, Vu, loso_pair=lp_pair)
            for m, pr in preds.items():
                f1v, _ = compute_span_f1(pr, y_tb, t_lens, bio_tags)
                fair_acc.setdefault(rname, {}).setdefault(m, []).append(f1v)
                if rname in pred_store and m in pred_store[rname]:
                    pred_store[rname][m].append(pr)

        for rname, zb_r, qs_r, qe_r, pi_r, kmode, krate, lp_pair in [
            ("eps00_drop50", zb0, qs0, qe0, pa0, "drop", 0.50, (sc_no_drp, clf_no_drp)),
            ("eps00_wrong40", zb0, qs0, qe0, pa0, "wrong_rows", 0.40, (sc_no_wrg, clf_no_wrg)),
            ("eps00_perm", zb0, qs0, qe0, pa0, "permute", 1.0, (sc_full, clf_full)),
            ("eps30_wrong40", zb30, qs30, qe30, pa30, "wrong_rows", 0.40, (sc_no_wrg, clf_no_wrg)),
        ]:
            k_f1 = {}
            for draw in range(K_KB_DRAWS):
                Mk, Vk = corrupt_knowledge_matrix(M, kmode, krate, seed=seed + draw * 100, row_normalize=False)
                preds = eval_bio_all(zb_r, qs_r, qe_r, pi_r, Mk, Vk, loso_pair=lp_pair)
                for m, pr in preds.items():
                    f1v, _ = compute_span_f1(pr, y_tb, t_lens, bio_tags)
                    k_f1.setdefault(m, []).append(f1v)
                    if draw == 0 and rname in pred_store and m in pred_store[rname]:
                        pred_store[rname][m].append(pr)
            for m in k_f1:
                fair_acc.setdefault(rname, {}).setdefault(m, []).append(float(np.mean(k_f1[m])))

    # Export 2D grid & phase boundaries
    phase_boundaries = {}
    for eps_val in EPS_VALS:
        phase_boundaries[f"eps_{eps_val:02d}"] = {}
        for er in AUX_GRID_RATES:
            cell = aux_grid_acc[(eps_val, er)]
            base_m = float(np.mean(cell["NoConst"]))
            for m, vs in cell.items():
                ms = mean_sd(vs)
                aux_grid_rows.append({"dataset": ds_key, "eps_pct": eps_val, "aux_err_pct": int(round(er * 100)), "method": m, "mean": ms["mean"], "sd": ms["sd"], "delta_vs_noconst": round(ms["mean"] - base_m, 2)})
        for m in ["LogBarrier_Fix", "EntGate", "TempScaled_EntGate", "Matched_ConstGate", "CHRG_Compat", "CHRG_TokCompat", "CHRG_Calib"]:
            deltas = [float(np.mean(aux_grid_acc[(eps_val, er)][m])) - float(np.mean(aux_grid_acc[(eps_val, er)]["NoConst"])) for er in AUX_GRID_RATES]
            phase_boundaries[f"eps_{eps_val:02d}"][m] = find_zero_crossing(AUX_GRID_RATES, deltas)

    fair_summary = {}
    for rname, mdict in fair_acc.items():
        fair_summary[rname] = {}
        for m, vs in mdict.items():
            ms = mean_sd(vs)
            fair_summary[rname][m] = {"entity_f1": ms}
            fair_rows.append({"dataset": ds_key, "regime": rname, "method": m, "macro_f1_mean": ms["mean"], "macro_f1_sd": ms["sd"], "micro_acc_mean": "", "micro_acc_sd": ""})

    # Exact CoNLL Entity-F1 Paired Bootstrap (m=6!)
    boot_out = {}
    for pair_lbl, m_a, m_b in [
        ("CHRG_Calib_vs_EntGate", "CHRG_Calib", "EntGate"),
        ("CHRG_Calib_vs_TempScaledEnt", "CHRG_Calib", "TempScaled_EntGate"),
        ("CHRG_TokCompat_vs_EntGate", "CHRG_TokCompat", "EntGate"),
    ]:
        res_f1 = {}
        p_raw = []
        for rname in pre6:
            bf1 = paired_bootstrap_bio_entity_f1_multiseed(pred_store[rname][m_a], pred_store[rname][m_b], y_bio_ref, lens_ref, bio_tags_ref)
            res_f1[rname] = bf1
            p_raw.append(bf1["p_raw"])
        for rname, ph in zip(pre6, holm_bonferroni(p_raw)):
            res_f1[rname]["p_holm"] = ph
            boot_rows.append({"dataset": ds_key, "comparison": pair_lbl, "regime": rname, "metric": "CoNLL_Entity_F1", **res_f1[rname], "micro_acc_diff": "", "micro_acc_p_holm": ""})
        boot_out[pair_lbl] = {"entity_f1": res_f1}

    print(f"  [{ds_key}] Unified Flip-AUROC (p^1)={np.mean(unified_flip_auroc):.4f} | EntPres zero-crossings eps30: {phase_boundaries['eps_30']}", flush=True)
    return {
        "unified_flip_auroc_p1": round(float(np.mean(unified_flip_auroc)), 4),
        "phase_boundaries_entpres": phase_boundaries,
        "fair_baselines": fair_summary,
        "exact_bootstrap_m6": boot_out,
    }


# ============================================================================
# Part 4: External Priors (DeBERTa-v3-large & Qwen2.5-3B) — Refit vs Zero-Shot Transfer + Exact Macro-F1 & Micro-Acc Bootstrap
# ============================================================================
def run_external_priors_hardening(p3_dir: Path, p35_dir: Path, ext_rows: list) -> dict:
    print("\n=== [Phase4 External Priors: Refit vs Transfer + Exact Macro-F1 & Micro-Acc] ===", flush=True)
    pairs = [
        ("goemotions_deberta", "goemotions", "DeBERTa-v3-large", p35_dir / "hetero_deberta_large_goemotions_aux.npz", "goemotions_noconst_s{seed}.npz"),
        ("goemotions_qwen", "goemotions", "Qwen2.5-3B-Instruct", p35_dir / "llm_qwen25_3b_goemotions_aux.npz", "goemotions_noconst_s{seed}.npz"),
        ("wos_deberta", "wos_46985", "DeBERTa-v3-large", p35_dir / "hetero_deberta_large_wos_aux.npz", "wos_roberta_s{seed}.npz"),
        ("wos_qwen", "wos_46985", "Qwen2.5-3B-Instruct", p35_dir / "llm_qwen25_3b_wos_aux.npz", "wos_roberta_s{seed}.npz"),
    ]
    out = {}
    regimes = ["eps00_real", "eps30_real", "eps00_drop50", "eps00_wrong40", "eps00_perm"]

    for key, ds, lbl, aux_p, pat in pairs:
        if not aux_p.exists():
            continue
        da = np.load(aux_p)
        T_ext = fit_temperature(da["val_za"], da["y_val_aux"])
        f1_store = {r: {} for r in regimes}
        acc_store = {r: {} for r in regimes}
        pred_store = {r: {} for r in regimes}
        y_tm_ref = n_cls = None

        for seed in SEEDS:
            dm = np.load(p3_dir / pat.format(seed=seed))
            M = dm["M_clean"].astype(np.float64)
            V = (M > 0.0).astype(np.float64)
            n_cls = M.shape[1]
            y_va, y_vm, y_ta, y_tm = dm["y_val_aux"], dm["y_val_main"], dm["y_test_aux"], dm["y_test_main"]
            y_tm_ref = y_tm
            assert np.array_equal(da["y_val_aux"], y_va) and np.array_equal(da["y_test_aux"], y_ta)

            # 1) Refit on external prior val logits; 2) ZERO-SHOT TRANSFER from RoBERTa-base val logits!
            sc_ref, clf_ref = fit_multiclass_gate_custom(da["val_za"], dm["val_zm"], y_va, y_vm, M, [0, 1, 2, 3, 4, 5, 6], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)
            sc_trn, clf_trn = fit_multiclass_gate_custom(dm["val_za"], dm["val_zm"], y_va, y_vm, M, [0, 1, 2, 3, 4, 5, 6], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)
            sc_ent, clf_ent = fit_multiclass_gate_custom(da["val_za"], dm["val_zm"], y_va, y_vm, M, [3], ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)

            za0, zm0 = da["te_eps_00_za"].astype(np.float64), dm["te_eps_00_zm"].astype(np.float64)
            za30, zm30 = da["te_eps_30_za"].astype(np.float64), dm["te_eps_30_zm"].astype(np.float64)
            pa0, pm0 = softmax(za0, axis=1), softmax(zm0, axis=1)
            pa30, pm30 = softmax(za30, axis=1), softmax(zm30, axis=1)
            pa0_t, pa30_t = softmax(za0 / T_ext, axis=1), softmax(za30 / T_ext, axis=1)

            Md50, Vd50 = corrupt_knowledge_matrix(M, "drop", 0.50, seed=seed, row_normalize=True)
            Mw40, Vw40 = corrupt_knowledge_matrix(M, "wrong_rows", 0.40, seed=seed, row_normalize=True)
            Mp, Vp = corrupt_knowledge_matrix(M, "permute", 1.0, seed=seed, row_normalize=True)

            cfgs = {
                "eps00_real": (zm0, pm0, pa0, pa0_t, M, V),
                "eps30_real": (zm30, pm30, pa30, pa30_t, M, V),
                "eps00_drop50": (zm0, pm0, pa0, pa0_t, Md50, Vd50),
                "eps00_wrong40": (zm0, pm0, pa0, pa0_t, Mw40, Vw40),
                "eps00_perm": (zm0, pm0, pa0, pa0_t, Mp, Vp),
            }
            for rname, (z0, pm, pi, pi_t, Mu, Vu) in cfgs.items():
                lp = np.log(np.clip(pi @ Mu, 1e-6, 1.0))
                lp_t = np.log(np.clip(pi_t @ Mu, 1e-6, 1.0))
                feats = extract_multiclass_chrg_features(pm, pi, Mu, Vu)
                preds = {
                    "NoConst": np.argmax(z0, 1),
                    "LogBarrier_Fix": np.argmax(z0 + lp, 1),
                    "EntGate": np.argmax(z0 + (1.0 - entropy_norm(pi))[:, None] * lp, 1),
                    "TempScaled_EntGate": np.argmax(z0 + (1.0 - entropy_norm(pi_t))[:, None] * lp_t, 1),
                    "Calib_EntGate": np.argmax(z0 + (clf_ent.predict_proba(sc_ent.transform(feats[:, [3]]))[:, 1] ** 2)[:, None] * lp, 1),
                    "CHRG_Compat": np.argmax(z0 + np.clip(np.sum(pm * (pi @ Vu), axis=1), 0.0, 1.0)[:, None] * lp, 1),
                    "CHRG_Calib_Refit": np.argmax(z0 + (clf_ref.predict_proba(sc_ref.transform(feats))[:, 1] ** 2)[:, None] * lp, 1),
                    "CHRG_Calib_Transfer": np.argmax(z0 + (clf_trn.predict_proba(sc_trn.transform(feats))[:, 1] ** 2)[:, None] * lp, 1),
                }
                for m, pr in preds.items():
                    f1_store[rname].setdefault(m, []).append(100.0 * float(f1_score(y_tm, pr, average="macro", zero_division=0)))
                    acc_store[rname].setdefault(m, []).append(100.0 * float(np.mean(pr == y_tm)))
                    pred_store[rname].setdefault(m, []).append(pr)

        # Exact Macro-F1 & Micro-Acc Bootstrap CIs for Refit vs EntGate, Transfer vs EntGate, Compat vs EntGate, and Refit vs NoConst
        boot_ext = {}
        for plbl, ma, mb in [
            ("Refit_vs_Ent", "CHRG_Calib_Refit", "EntGate"),
            ("Transfer_vs_Ent", "CHRG_Calib_Transfer", "EntGate"),
            ("Compat_vs_Ent", "CHRG_Compat", "EntGate"),
            ("Compat_vs_TempEnt", "CHRG_Compat", "TempScaled_EntGate"),
            ("Refit_vs_NoConst", "CHRG_Calib_Refit", "NoConst"),
        ]:
            rf, ra = {}, {}
            pf_l, pa_l = [], []
            for r in regimes:
                bf = paired_bootstrap_macro_f1_multiseed(pred_store[r][ma], pred_store[r][mb], y_tm_ref, n_cls)
                ba = paired_bootstrap_micro_acc_multiseed(pred_store[r][ma], pred_store[r][mb], y_tm_ref)
                rf[r], ra[r] = bf, ba
                pf_l.append(bf["p_raw"])
                pa_l.append(ba["p_raw"])
            for r, pf, pa in zip(regimes, holm_bonferroni(pf_l), holm_bonferroni(pa_l)):
                rf[r]["p_holm"] = pf
                ra[r]["p_holm"] = pa
            boot_ext[plbl] = {"macro_f1": rf, "micro_acc": ra}

        out[key] = {
            "T_ext": round(T_ext, 3),
            "regimes": {r: {m: {"macro_f1": mean_sd(f1_store[r][m]), "micro_acc": mean_sd(acc_store[r][m])} for m in f1_store[r]} for r in regimes},
            "bootstrap": boot_ext,
        }
        for r in regimes:
            for m in f1_store[r]:
                ms_f = mean_sd(f1_store[r][m])
                ms_a = mean_sd(acc_store[r][m])
                ext_rows.append({"key": key, "dataset": ds, "aux": lbl, "T_ext": round(T_ext, 3), "regime": r, "method": m, "macro_f1_mean": ms_f["mean"], "macro_f1_sd": ms_f["sd"], "micro_acc_mean": ms_a["mean"], "micro_acc_sd": ms_a["sd"]})
        r0 = out[key]["regimes"]["eps00_real"]
        print(
            f"  [{key}] T={T_ext:.2f} | eps00 MacroF1: NoC={r0['NoConst']['macro_f1']['mean']} Ent={r0['EntGate']['macro_f1']['mean']} "
            f"TempEnt={r0['TempScaled_EntGate']['macro_f1']['mean']} Cmp={r0['CHRG_Compat']['macro_f1']['mean']} "
            f"Refit={r0['CHRG_Calib_Refit']['macro_f1']['mean']} Transfer={r0['CHRG_Calib_Transfer']['macro_f1']['mean']}",
            flush=True,
        )
    return out


# ============================================================================
# Part 5: Complete Training-Time Table 3 (SDs + Exact Bootstrap + Entropy-Preserving Err50)
# ============================================================================
def run_traintime_hardening(p3_dir: Path, p35_dir: Path, p4_dir: Path, tt_rows: list) -> dict:
    print("\n=== [Phase4 Training-Time Full SD & Exact Bootstrap (GoEmotions + MASSIVE BIO)] ===", flush=True)
    out = {"goemotions": {}, "massive_en_bio": {}}

    # A. GoEmotions Training-Time (reads saved raw logits from p3_dir to compute entropy-preserving Err50 + exact bootstrap!)
    ge_modes = ["NoConst", "Train_SemanticLoss", "Train_ForbiddenMass", "Train_BoundedAdd", "Train_EntGate", "Train_CHRG"]
    ge_preds = {m: {"eps00": [], "eps30": []} for m in ge_modes}
    ge_y_tm = None
    for mode in ge_modes:
        tag = mode.lower()
        row = {"dataset": "goemotions", "mode": mode}
        c0, c30, ora_ep, err50_ep, d50, w40, perm = [], [], [], [], [], [], []
        for s in SEEDS:
            npz_p = p3_dir / f"goemotions_{tag}_s{s}.npz"
            aud_p = p3_dir / f"goemotions_{tag}_s{s}_audit.json"
            if not (npz_p.exists() and aud_p.exists()):
                continue
            d = np.load(npz_p)
            aud = json.loads(aud_p.read_text(encoding="utf-8"))
            ge_y_tm = d["y_test_main"]
            M = d["M_clean"].astype(np.float64)
            V = (M > 0.0).astype(np.float64)
            p0 = np.argmax(d["te_eps_00_zf"], axis=1)
            p30 = np.argmax(d["te_eps_30_zf"], axis=1)
            ge_preds[mode]["eps00"].append(p0)
            ge_preds[mode]["eps30"].append(p30)
            c0.append(100.0 * float(f1_score(ge_y_tm, p0, average="macro", zero_division=0)))
            c30.append(100.0 * float(f1_score(ge_y_tm, p30, average="macro", zero_division=0)))
            d50.append(aud["eps"]["eps_00"]["interventions"]["kb_sweep"]["drop_50"])
            w40.append(aud["eps"]["eps_00"]["interventions"]["kb_sweep"]["wrong_rows_40"])
            perm.append(aud["eps"]["eps_00"]["interventions"]["kb_sweep"]["permuted_M"])

            # Recompute entropy-preserving oracle_0 and err_50 directly on saved raw logits!
            za0, zm0 = d["te_eps_00_za"].astype(np.float64), d["te_eps_00_zm"].astype(np.float64)
            pm0 = softmax(zm0, axis=1)
            for acc_l, er in [(ora_ep, 0.0), (err50_ep, 0.50)]:
                if mode in ("NoConst", "Train_SemanticLoss", "Train_ForbiddenMass"):
                    zf = zm0
                else:
                    pi = inject_aux_errors_entropy_preserving(za0, d["y_test_aux"], er, seed=s)
                    prior = np.clip(pi @ M, 1e-6, 1.0)
                    lp = np.log(prior)
                    if mode == "Train_BoundedAdd":
                        zf = zm0 + 1.25 * (pi @ M)
                    elif mode == "Train_EntGate":
                        zf = zm0 + (1.0 - entropy_norm(pi))[:, None] * lp
                    elif mode == "Train_CHRG":
                        ind = prior / np.clip(prior.sum(1, keepdims=True), 1e-8, None)
                        g_cmp = np.clip(np.sum(pm0 * (pi @ V), axis=1), 0.0, 1.0)[:, None]
                        g_jsd = (1.0 - jsd_norm(pm0, ind))[:, None]
                        zf = zm0 + (g_cmp * (0.5 + 0.5 * g_jsd)) * lp
                acc_l.append(100.0 * float(f1_score(ge_y_tm, np.argmax(zf, 1), average="macro", zero_division=0)))
        for k, vals in [("eps00", c0), ("eps30", c30), ("ora0_ep", ora_ep), ("err50_ep", err50_ep), ("drop50", d50), ("wrong40", w40), ("perm", perm)]:
            ms = mean_sd(vals)
            row[f"{k}_mean"], row[f"{k}_sd"] = ms["mean"], ms["sd"]
        tt_rows.append(row)
        out["goemotions"][mode] = row

    # Exact Macro-F1 bootstrap for GoEmotions Train_CHRG vs NoConst / Train_BoundedAdd / Train_EntGate
    out["goemotions_bootstrap"] = {
        "Train_CHRG_vs_NoConst_eps00": paired_bootstrap_macro_f1_multiseed(ge_preds["Train_CHRG"]["eps00"], ge_preds["NoConst"]["eps00"], ge_y_tm, 28),
        "Train_CHRG_vs_BoundedAdd_eps00": paired_bootstrap_macro_f1_multiseed(ge_preds["Train_CHRG"]["eps00"], ge_preds["Train_BoundedAdd"]["eps00"], ge_y_tm, 28),
    }

    # B. MASSIVE en-US BIO Training-Time (NoConst from p3, BoundedAdd/EntGate/CHRG from p35, SemLoss/ForbMass/CHRG_TokOnly from p4)
    mas_specs = [
        ("NoConst", p3_dir, "massive_en_us_bio_xlmr_s{seed}.npz", None),
        ("Train_SemanticLoss", p4_dir, "massive_en_bio_train_semanticloss_s{seed}.npz", "massive_en_bio_train_semanticloss_s{seed}_audit.json"),
        ("Train_ForbiddenMass", p4_dir, "massive_en_bio_train_forbiddenmass_s{seed}.npz", "massive_en_bio_train_forbiddenmass_s{seed}_audit.json"),
        ("Train_BoundedAdd", p35_dir, "massive_en_bio_train_boundedadd_s{seed}.npz", "massive_en_bio_train_boundedadd_s{seed}_audit.json"),
        ("Train_EntGate", p35_dir, "massive_en_bio_train_entgate_s{seed}.npz", "massive_en_bio_train_entgate_s{seed}_audit.json"),
        ("Train_CHRG_TokOnly", p4_dir, "massive_en_bio_train_chrg_tokonly_s{seed}.npz", "massive_en_bio_train_chrg_tokonly_s{seed}_audit.json"),
        ("Train_CHRG", p35_dir, "massive_en_bio_train_chrg_s{seed}.npz", "massive_en_bio_train_chrg_s{seed}_audit.json"),
    ]
    mas_preds = {}
    y_bio_ref = lens_ref = bio_tags_ref = None
    for mode, base_d, npz_pat, aud_pat in mas_specs:
        c0, c30, ora_ep, err50_ep, d50, w40, perm = [], [], [], [], [], [], []
        p0_list, p30_list = [], []
        for s in SEEDS:
            np_p = base_d / npz_pat.format(seed=s)
            if not np_p.exists():
                continue
            d = np.load(np_p, allow_pickle=True)
            y_tb, lens, bio_tags = d["y_test_bio"], d["test_lens"], [str(x) for x in d["bio_tags"].tolist()]
            y_bio_ref, lens_ref, bio_tags_ref = y_tb, lens, bio_tags
            M = d["M_clean"].astype(np.float64)
            V = (M > 0.0).astype(np.float64)
            rm = np.clip(M.max(axis=1, keepdims=True), 1e-6, None)
            M_rel = np.clip(M / rm, 0.0, 1.0)

            zf0 = d["te_eps_00_zbio"].astype(np.float32) if mode == "NoConst" else d["te_eps_00_zbio_fus"].astype(np.float32)
            zf30 = d["te_eps_30_zbio"].astype(np.float32) if mode == "NoConst" else d["te_eps_30_zbio_fus"].astype(np.float32)
            zr0 = d["te_eps_00_zbio"].astype(np.float32) if mode == "NoConst" else d["te_eps_00_zbio_raw"].astype(np.float32)
            pr0, pr30 = np.argmax(zf0, -1), np.argmax(zf30, -1)
            p0_list.append(pr0)
            p30_list.append(pr30)
            c0.append(compute_span_f1(pr0, y_tb, lens, bio_tags)[0])
            c30.append(compute_span_f1(pr30, y_tb, lens, bio_tags)[0])

            if aud_pat and (base_d / aud_pat.format(seed=s)).exists():
                aud = json.loads((base_d / aud_pat.format(seed=s)).read_text(encoding="utf-8"))
                d50.append(aud["eps"]["eps_00"]["interventions"]["kb_sweep"]["drop_50"])
                w40.append(aud["eps"]["eps_00"]["interventions"]["kb_sweep"]["wrong_rows_40"])
                perm.append(aud["eps"]["eps_00"]["interventions"]["kb_sweep"]["permuted_M"])
            else:
                d50.append(c0[-1]); w40.append(c0[-1]); perm.append(c0[-1])

            # Entropy-preserving oracle_0 and err_50 on saved raw BIO logits
            za0 = d["te_eps_00_za"].astype(np.float64)
            qs0, qe0, _ = compute_bio_token_slot_probs(zr0, lens)
            tok_maxp = np.maximum(1.0 - qe0, qs0.max(axis=-1))
            for acc_l, er in [(ora_ep, 0.0), (err50_ep, 0.50)]:
                if mode in ("NoConst", "Train_SemanticLoss", "Train_ForbiddenMass"):
                    zf = zr0
                else:
                    pi = inject_aux_errors_entropy_preserving(za0, d["y_test_aux"], er, seed=s)
                    rel_sup = np.clip(pi @ M_rel, 1e-3, 1.0)
                    lp_b = _slot_vec_to_bio_vec(np.log(rel_sup).astype(np.float32), 0.0)[:, None, :]
                    if mode == "Train_BoundedAdd":
                        zf = zr0 + _slot_vec_to_bio_vec((1.5 * (rel_sup - 0.5)).astype(np.float32), 0.0)[:, None, :]
                    elif mode == "Train_EntGate":
                        zf = zr0 + (1.0 - entropy_norm(pi)).astype(np.float32)[:, None, None] * lp_b
                    elif mode == "Train_CHRG_TokOnly":
                        sigs = compute_bio_chrg_signals(pi, qs0, qe0, M, V)
                        zf = zr0 + sigs["g_tok_cmp"][:, :, None] * lp_b
                    elif mode == "Train_CHRG":
                        sigs = compute_bio_chrg_signals(pi, qs0, qe0, M, V)
                        g = np.clip(sigs["g_tok_cmp"] * (1.0 - 0.5 * tok_maxp), 0.0, 1.0).astype(np.float32)
                        zf = zr0 + g[:, :, None] * lp_b
                acc_l.append(compute_span_f1(np.argmax(zf, -1), y_tb, lens, bio_tags)[0])

        if not c0:
            continue
        mas_preds[mode] = {"eps00": p0_list, "eps30": p30_list}
        row = {"dataset": "massive_en_bio", "mode": mode}
        for k, vals in [("eps00", c0), ("eps30", c30), ("ora0_ep", ora_ep), ("err50_ep", err50_ep), ("drop50", d50), ("wrong40", w40), ("perm", perm)]:
            ms = mean_sd(vals)
            row[f"{k}_mean"], row[f"{k}_sd"] = ms["mean"], ms["sd"]
        tt_rows.append(row)
        out["massive_en_bio"][mode] = row
        print(f"  [MASSIVE TT {mode:20s}] clean={row['eps00_mean']}±{row['eps00_sd']} | err50_ep={row['err50_ep_mean']}±{row['err50_ep_sd']} | drop50={row['drop50_mean']} | perm={row['perm_mean']}", flush=True)

    if "Train_CHRG" in mas_preds and "NoConst" in mas_preds:
        out["massive_bootstrap"] = {
            "Train_CHRG_vs_NoConst_eps00": paired_bootstrap_bio_entity_f1_multiseed(mas_preds["Train_CHRG"]["eps00"], mas_preds["NoConst"]["eps00"], y_bio_ref, lens_ref, bio_tags_ref),
            "Train_CHRG_vs_BoundedAdd_eps00": paired_bootstrap_bio_entity_f1_multiseed(mas_preds["Train_CHRG"]["eps00"], mas_preds["Train_BoundedAdd"]["eps00"], y_bio_ref, lens_ref, bio_tags_ref),
            "Train_CHRG_vs_EntGate_eps00": paired_bootstrap_bio_entity_f1_multiseed(mas_preds["Train_CHRG"]["eps00"], mas_preds["Train_EntGate"]["eps00"], y_bio_ref, lens_ref, bio_tags_ref),
        }
        if "Train_CHRG_TokOnly" in mas_preds:
            out["massive_bootstrap"]["Train_CHRG_vs_TokOnly_eps00"] = paired_bootstrap_bio_entity_f1_multiseed(mas_preds["Train_CHRG"]["eps00"], mas_preds["Train_CHRG_TokOnly"]["eps00"], y_bio_ref, lens_ref, bio_tags_ref)
    return out


# ============================================================================
# Publication Figures: Fig 1 (Entropy-Preserving) & Fig 7 (Fair Baselines + LOSO)
# ============================================================================
def plot_fig1_entpres(aux_grid_rows: list, fig_dir: Path, grayscale: bool = False):
    import pandas as pd
    df = pd.DataFrame(aux_grid_rows)
    ds_meta = [
        ("wos_46985", "WOS-46985 (Tree, 7→134)"),
        ("goemotions", "GoEmotions (Noisy Tree, 7→28)"),
        ("massive_en_bio", "MASSIVE en-US (BIO, 60↔55)"),
        ("massive_ru_bio", "MASSIVE ru-RU (BIO, 60↔54)"),
    ]
    meths = [("LogBarrier_Fix", "LogBarrier (Fix)"), ("EntGate", "EntGate (Entropy-Preserving)"), ("CHRG_Compat", "CHRG-Compat (0-Param)"), ("CHRG_Calib", "CHRG-Calib (Ours)")]
    plt.rcParams.update({"font.size": 8.5})
    fig, axes = plt.subplots(4, 4, figsize=(13.5, 9.6), sharex=True, sharey=True)
    cmap = "Greys_r" if grayscale else "RdBu_r"
    xs = sorted(df["aux_err_pct"].unique())
    ys = sorted(df["eps_pct"].unique())

    for r, (dk, dtitle) in enumerate(ds_meta):
        sub_d = df[df["dataset"] == dk]
        vmax = max(12.0, float(np.percentile(np.abs(sub_d["delta_vs_noconst"]), 95)))
        for c, (mk, mtitle) in enumerate(meths):
            ax = axes[r, c]
            piv = sub_d[sub_d["method"] == mk].pivot(index="eps_pct", columns="aux_err_pct", values="delta_vs_noconst").reindex(index=ys, columns=xs)
            Z = piv.to_numpy(dtype=np.float64)
            im = ax.imshow(Z, origin="lower", aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax, extent=[xs[0], xs[-1], ys[0], ys[-1]])
            if Z.min() < 0 < Z.max():
                ax.contour(xs, ys, Z, levels=[0.0], colors=["black" if not grayscale else "yellow"], linestyles="--", linewidths=1.5)
            if r == 0:
                ax.set_title(mtitle, fontweight="bold", fontsize=9.2)
            if c == 0:
                ax.set_ylabel(f"{dtitle}\nNoise ε (%)", fontsize=8.0)
            if r == 3:
                ax.set_xlabel("Aux Error Rate (%) [Entropy-Preserving]", fontsize=8.0)
    fig.suptitle("Entropy-Preserving 2D Causal Phase Boundaries (ΔF1 vs. NoConst, 3-Seed Mean; Dashed = ΔF1=0)", fontweight="bold", fontsize=11)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.07, wspace=0.12, hspace=0.16)
    stem = "fig1_2d_phase_boundary_entpres_gray" if grayscale else "fig1_2d_phase_boundary_entpres"
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig7_fair_baselines(master: dict, fig_dir: Path, grayscale: bool = False):
    plt.rcParams.update({"font.size": 9.0, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # Panel A: Fair Baselines on GoEmotions & WOS under Wrong40 (K=10) & Err50_EP
    ax = axes[0]
    m_list = [("EntGate", "EntGate"), ("TempScaled_EntGate", "Temp-Ent"), ("Calib_EntGate", "Calib-Ent"), ("Matched_ConstGate", "ConstGate"), ("CHRG_Compat", "CHRG-Compat"), ("CHRG_Calib_LOSO", "CHRG-LOSO"), ("CHRG_Calib", "CHRG-Calib")]
    cols = ["#d62728", "#ff7f0e", "#bcbd22", "#8c564b", "#17becf", "#2ca02c", "#1f77b4"] if not grayscale else ["#cccccc", "#aaaaaa", "#888888", "#666666", "#444444", "#222222", "#000000"]
    groups = [("WOS\nErr50(EP)", "wos_46985", "eps00_err50_ep"), ("WOS\nWrong40", "wos_46985", "eps00_wrong40"), ("GoE\nErr50(EP)", "goemotions", "eps00_err50_ep"), ("GoE\nWrong40", "goemotions", "eps00_wrong40")]
    x = np.arange(len(groups))
    bw = 0.82 / len(m_list)
    for i, (mk, ml) in enumerate(m_list):
        vals = [master[dk]["fair_baselines"][rg][mk]["macro_f1"]["mean"] for _, dk, rg in groups]
        ax.bar(x - 0.41 + (i + 0.5) * bw, vals, bw, color=cols[i], edgecolor="black", linewidth=0.5, label=ml)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.3)
    ax.set_ylabel("Macro-F1 (%) [3-Seed Mean]")
    ax.set_title("A. Fair Calibrated & LOSO Baselines", fontweight="bold", fontsize=9.6)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Zero-Shot Qwen2.5-3B Transfer vs Refit vs TempScaled EntGate
    ax = axes[1]
    ext = master["external_priors"]
    q_meths = [("NoConst", "NoConst", "#bbbbbb"), ("EntGate", "EntGate", "#d62728"), ("TempScaled_EntGate", "Temp-Ent", "#ff7f0e"), ("CHRG_Compat", "CHRG-Compat", "#17becf"), ("CHRG_Calib_Transfer", "CHRG-Transfer", "#2ca02c"), ("CHRG_Calib_Refit", "CHRG-Refit", "#1f77b4")]
    if grayscale:
        q_meths = [(m, l, c) for (m, l, _), c in zip(q_meths, ["#eeeeee", "#aaaaaa", "#888888", "#555555", "#333333", "#000000"])]
    q_grps = [("GoE Qwen\nClean", "goemotions_qwen", "eps00_real"), ("GoE Qwen\nWrong40", "goemotions_qwen", "eps00_wrong40"), ("WOS Qwen\nClean", "wos_qwen", "eps00_real"), ("WOS Qwen\nWrong40", "wos_qwen", "eps00_wrong40")]
    x = np.arange(len(q_grps))
    bw = 0.80 / len(q_meths)
    for i, (mk, ml, col) in enumerate(q_meths):
        vals = [ext[gk]["regimes"][rg][mk]["macro_f1"]["mean"] if gk in ext else 0.0 for _, gk, rg in q_grps]
        ax.bar(x - 0.40 + (i + 0.5) * bw, vals, bw, color=col, edgecolor="black", linewidth=0.5, label=ml)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in q_grps], fontsize=8.3)
    ax.set_ylabel("Macro-F1 (%) [Zero-Shot LLM]")
    ax.set_title("B. Zero-Shot Qwen2.5-3B: Transfer vs. Refit", fontweight="bold", fontsize=9.6)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Alternative Bases on GoEmotions (Clean vs Drop50 vs Wrong40)
    ax = axes[2]
    alt = master["goemotions"]["alternative_bases"]
    b_grps = [("Smooth\nDrop50", "Smoothed_LogBarrier", "drop50"), ("Smooth\nWrong40", "Smoothed_LogBarrier", "wrong40"), ("DebiasLLR\nDrop50", "Debiased_LLR", "drop50"), ("ProbMix\nWrong40", "ProbMix_MoE", "wrong40")]
    x = np.arange(len(b_grps))
    a_meths = [("Fix", "Fix", "#d62728"), ("EntGate", "EntGate", "#ff7f0e"), ("CHRG_Compat", "CHRG-Compat", "#1f77b4")]
    if grayscale:
        a_meths = [("Fix", "Fix", "#bbbbbb"), ("EntGate", "EntGate", "#666666"), ("CHRG_Compat", "CHRG-Compat", "#111111")]
    bw = 0.25
    for i, (mk, ml, col) in enumerate(a_meths):
        vals = [alt[bk][rg][mk]["mean"] for _, bk, rg in b_grps]
        ax.bar(x + (i - 1) * bw, vals, bw, color=col, edgecolor="black", linewidth=0.5, label=ml)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in b_grps], fontsize=8.3)
    ax.set_ylabel("GoEmotions Macro-F1 (%)")
    ax.set_title("C. Alternative Constraint Bases", fontweight="bold", fontsize=9.6)
    ax.grid(axis="y", alpha=0.25)

    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=True, facecolor="white", fontsize=7.2)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=True, facecolor="white", fontsize=7.2)
    axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=True, facecolor="white", fontsize=7.5)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.91, bottom=0.28, wspace=0.23)
    stem = "fig7_rebuttal_fair_baselines_gray" if grayscale else "fig7_rebuttal_fair_baselines"
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--p3_dir", type=str, default=str(ROOT / "results" / "phase3"))
    parser.add_argument("--p35_dir", type=str, default=str(ROOT / "results" / "phase35"))
    parser.add_argument("--p4_dir", type=str, default=str(ROOT / "results" / "phase4"))
    args = parser.parse_args()

    p3_dir, p35_dir, p4_dir = Path(args.p3_dir), Path(args.p35_dir), Path(args.p4_dir)
    fig_dir = p4_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    aux_grid_rows, fair_rows, alt_rows, ext_rows, tt_rows, boot_rows, w2_rows = [], [], [], [], [], [], []
    master = {}

    master["wos_46985"] = run_multiclass_hardening("wos_46985", "wos_roberta_s{seed}.npz", p3_dir, aux_grid_rows, fair_rows, alt_rows, boot_rows, w2_rows)
    master["goemotions"] = run_multiclass_hardening("goemotions", "goemotions_noconst_s{seed}.npz", p3_dir, aux_grid_rows, fair_rows, alt_rows, boot_rows, w2_rows)
    master["massive_en_bio"] = run_bio_hardening("massive_en_bio", "massive_en_us_bio_xlmr_s{seed}.npz", p3_dir, aux_grid_rows, fair_rows, boot_rows, w2_rows)
    master["massive_ru_bio"] = run_bio_hardening("massive_ru_bio", "massive_ru_ru_bio_xlmr_s{seed}.npz", p3_dir, aux_grid_rows, fair_rows, boot_rows, w2_rows)
    master["external_priors"] = run_external_priors_hardening(p3_dir, p35_dir, ext_rows)
    master["training_time_full"] = run_traintime_hardening(p3_dir, p35_dir, p4_dir, tt_rows)

    (p4_dir / "phase4_master_rebuttal.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    write_csv(p4_dir / "phase4_2d_aux_grid_entpres.csv", aux_grid_rows)
    write_csv(p4_dir / "phase4_fair_baselines_table.csv", fair_rows)
    write_csv(p4_dir / "phase4_alternative_bases_table.csv", alt_rows)
    write_csv(p4_dir / "phase4_external_priors_full.csv", ext_rows)
    write_csv(p4_dir / "phase4_traintime_full_table.csv", tt_rows)
    write_csv(p4_dir / "phase4_exact_bootstrap_table.csv", boot_rows)
    write_csv(p4_dir / "phase4_2feat_weights.csv", w2_rows)

    for g in (False, True):
        plot_fig1_entpres(aux_grid_rows, fig_dir, grayscale=g)
        plot_fig7_fair_baselines(master, fig_dir, grayscale=g)

    print(f"\n=== Phase 4 Complete Rebuttal & Hardening Suite FINISHED in {time.perf_counter()-t0:.1f}s -> {p4_dir} ===", flush=True)


if __name__ == "__main__":
    main()
