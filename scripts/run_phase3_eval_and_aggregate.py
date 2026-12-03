"""
Phase 3 — Master Aggregation, Validation-Calibrated CHRG Fitting, 2D Phase-Boundary Grids,
Paired Bootstrap + Holm-Bonferroni Statistical Tests, and Tidy CSV/JSON Export.

Reads all saved Phase 3 `.npz` files from `results/phase3/`:
  - WOS-46985 (3 seeds: 42, 43, 44)
  - GoEmotions NoConst (3 seeds) + 5 Training-Time Baselines (3 seeds each)
  - MASSIVE en-US BIO (3 seeds)
  - MASSIVE ru-RU BIO (3 seeds)

Writes:
  - `results/phase3/phase3_master_summary.json`
  - `results/phase3/phase3_2d_aux_grid.csv`
  - `results/phase3/phase3_2d_kb_grid.csv`
  - `results/phase3/phase3_training_time_table.csv`
  - `results/phase3/phase3_reliability_paradox.csv`
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import env_paths  # noqa: E402, F401

import numpy as np
from scipy.special import expit, softmax
from sklearn.metrics import f1_score, roc_auc_score

from bio_causal_engine import (
    _slot_vec_to_bio_vec,
    compute_bio_chrg_signals,
    compute_bio_token_slot_probs,
    compute_span_f1,
)
from causal_engine import (
    entropy_norm,
    inject_aux_errors_multiclass,
    jsd_norm,
    top2_margin,
)
from chrg_calibrated import BioCHRGCalib, MulticlassCHRGCalib
from noise_and_graph import corrupt_knowledge_matrix

P3_DIR = ROOT / "results" / "phase3"
SEEDS = [42, 43, 44]
EPS_TAGS = ["eps_00", "eps_05", "eps_10", "eps_20", "eps_30"]
EPS_VALS = [0, 5, 10, 20, 30]
AUX_GRID_RATES = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.0]
KB_GRID_RATES = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60]


def mean_sd(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 2),
        "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 2),
        "seeds": [round(float(x), 2) for x in vals],
    }


def paired_bootstrap_ci_p(diff_per_sample: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> Dict[str, float]:
    """Paired bootstrap 95% CI and two-sided p-value on per-sample accuracy/error-reduction delta."""
    rng = np.random.default_rng(seed)
    N = len(diff_per_sample)
    obs = float(diff_per_sample.mean())
    idx = rng.integers(0, N, size=(n_boot, N))
    boots = diff_per_sample[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # Two-sided sign-flip / bootstrap p-value
    p_pos = float(np.mean(boots <= 0.0))
    p_neg = float(np.mean(boots >= 0.0))
    pval = min(1.0, 2.0 * min(p_pos, p_neg))
    return {"mean_diff": round(100.0 * obs, 3), "ci_lo": round(100.0 * float(lo), 3), "ci_hi": round(100.0 * float(hi), 3), "p_raw": round(pval, 5)}


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [round(float(x), 5) for x in adj]


def eval_multiclass_strategies(z_main, p_main, pi, M, V, y_main, calib: MulticlassCHRGCalib, gamma: float = 1.0, alpha_add: float = 1.25):
    z0 = z_main.astype(np.float64)
    prior = np.clip(pi @ M, 1e-6, 1.0)
    lp = np.log(prior)
    ind = prior / np.clip(prior.sum(axis=1, keepdims=True), 1e-8, None)

    z_log = z0 + gamma * lp
    z_add = z0 + alpha_add * (pi @ M)
    z_hm = z0.copy()
    mask_v = V[np.argmax(pi, axis=1)]
    row_ok = mask_v.sum(axis=1) > 0
    for i in range(len(z_hm)):
        if row_ok[i]:
            z_hm[i, mask_v[i] == 0.0] = -1e9

    g_ent = (1.0 - entropy_norm(pi))[:, None]
    g_jsd = (1.0 - jsd_norm(p_main, ind))[:, None]
    g_cmp = np.clip(np.sum(p_main * (pi @ V), axis=1), 0.0, 1.0)[:, None]
    g_hyb = g_cmp * (0.5 + 0.5 * g_jsd)
    g_cal = calib.predict_gate(p_main, pi, M, V)[:, None]

    b_ok = (np.argmax(z0, axis=1) == y_main)
    f_ok = (np.argmax(z_log, axis=1) == y_main)
    g_ora = np.where((~b_ok) & f_ok, 1.0, np.where(b_ok & (~f_ok), 0.0, 1.0))[:, None]

    preds = {
        "NoConst": np.argmax(z0, axis=1),
        "HardMask": np.argmax(z_hm, axis=1),
        "BoundedAdd": np.argmax(z_add, axis=1),
        "LogBarrier_Fix": np.argmax(z_log, axis=1),
        "EntGate": np.argmax(z0 + gamma * g_ent * lp, axis=1),
        "CHRG_JSD": np.argmax(z0 + gamma * g_jsd * lp, axis=1),
        "CHRG_Compat": np.argmax(z0 + gamma * g_cmp * lp, axis=1),
        "CHRG_Hybrid": np.argmax(z0 + gamma * g_hyb * lp, axis=1),
        "CHRG_Calib": np.argmax(z0 + gamma * g_cal * lp, axis=1),
        "Oracle_g*": np.argmax(z0 + gamma * g_ora * lp, axis=1),
    }
    scores = {k: 100.0 * float(f1_score(y_main, p, average="macro", zero_division=0)) for k, p in preds.items()}
    correct_vecs = {k: (p == y_main).astype(np.float64) for k, p in preds.items()}
    return scores, correct_vecs


def eval_bio_strategies(z_bio, q_slot, q_ent, pi, M, V, y_bio, lengths, bio_tags, calib: BioCHRGCalib, gamma: float = 1.0, alpha_add: float = 1.5):
    z0 = z_bio.astype(np.float32)
    row_max = np.clip(M.max(axis=1, keepdims=True), 1e-6, None)
    M_rel = np.clip(M / row_max, 0.0, 1.0)
    rel_sup = np.clip(pi @ M_rel, 1e-3, 1.0)
    lp_bio = _slot_vec_to_bio_vec(np.log(rel_sup).astype(np.float32), o_val=0.0)[:, None, :]
    add_bio = _slot_vec_to_bio_vec((alpha_add * (rel_sup - 0.5)).astype(np.float32), o_val=0.0)[:, None, :]

    mask_v = V[np.argmax(pi, axis=1)]
    mask_bio = _slot_vec_to_bio_vec(mask_v.astype(np.float32), o_val=1.0)[:, None, :]
    z_hm = np.where(mask_bio > 0.0, z0, -1e4)
    z_log = z0 + gamma * lp_bio
    z_add = z0 + add_bio

    sigs = compute_bio_chrg_signals(pi, q_slot, q_ent, M, V)
    g_cal = calib.predict_bio_gate(pi, q_slot, q_ent, M, V).astype(np.float32)

    base_f1, base_sym = compute_span_f1(np.argmax(z0, axis=-1), y_bio, lengths, bio_tags)
    log_f1, log_sym = compute_span_f1(np.argmax(z_log, axis=-1), y_bio, lengths, bio_tags)
    g_ora = np.where(log_sym < base_sym, 1.0, np.where(log_sym > base_sym, 0.0, 1.0)).astype(np.float32)[:, None, None]

    variants = {
        "NoConst": (base_f1, base_sym),
        "HardMask": compute_span_f1(np.argmax(z_hm, axis=-1), y_bio, lengths, bio_tags),
        "BoundedAdd": compute_span_f1(np.argmax(z_add, axis=-1), y_bio, lengths, bio_tags),
        "LogBarrier_Fix": (log_f1, log_sym),
        "EntGate": compute_span_f1(np.argmax(z0 + gamma * sigs["g_ent"][:, :, None] * lp_bio, axis=-1), y_bio, lengths, bio_tags),
        "CHRG_Cosine": compute_span_f1(np.argmax(z0 + gamma * sigs["g_cosine"][:, :, None] * lp_bio, axis=-1), y_bio, lengths, bio_tags),
        "CHRG_Compat": compute_span_f1(np.argmax(z0 + gamma * sigs["g_compat"][:, :, None] * lp_bio, axis=-1), y_bio, lengths, bio_tags),
        "CHRG_TokCompat": compute_span_f1(np.argmax(z0 + gamma * sigs["g_tok_cmp"][:, :, None] * lp_bio, axis=-1), y_bio, lengths, bio_tags),
        "CHRG_Hybrid": compute_span_f1(np.argmax(z0 + gamma * sigs["g_hybrid"][:, :, None] * lp_bio, axis=-1), y_bio, lengths, bio_tags),
        "CHRG_Calib": compute_span_f1(np.argmax(z0 + gamma * g_cal[:, :, None] * lp_bio, axis=-1), y_bio, lengths, bio_tags),
        "Oracle_g*": compute_span_f1(np.argmax(z0 + gamma * g_ora * lp_bio, axis=-1), y_bio, lengths, bio_tags),
    }
    scores = {k: v[0] for k, v in variants.items()}
    # Per-utterance negative error (higher = better) for paired bootstrap
    neg_err = {k: -v[1].astype(np.float64) for k, v in variants.items()}
    return scores, neg_err


def find_zero_crossing(rates: List[float], deltas: List[float]) -> float | None:
    """Linearly interpolates the first rate where delta crosses from >0 to <=0."""
    for i in range(len(rates) - 1):
        if deltas[i] > 0.0 and deltas[i + 1] <= 0.0:
            t = deltas[i] / (deltas[i] - deltas[i + 1])
            return round(100.0 * (rates[i] + t * (rates[i + 1] - rates[i])), 1)
    if all(d <= 0.0 for d in deltas):
        return 0.0
    if all(d > 0.0 for d in deltas):
        return 100.0
    return None


def process_multiclass_dataset(ds_key: str, file_pattern: str, aux_grid_rows: list, kb_grid_rows: list, rel_rows: list) -> dict:
    print(f"\n=== Aggregating Multiclass Benchmark: {ds_key} ===", flush=True)
    seed_files = [(s, P3_DIR / file_pattern.format(seed=s)) for s in SEEDS]
    avail = [(s, p) for s, p in seed_files if p.exists()]
    if not avail:
        print(f"  [WARN] No files found for {ds_key}", flush=True)
        return {}

    per_eps_rel = {t: [] for t in EPS_TAGS}
    aux_grid_acc = {(ev, er): {} for ev in EPS_VALS for er in AUX_GRID_RATES}
    kb_drop_acc = {(ev, kr): {} for ev in EPS_VALS for kr in KB_GRID_RATES}
    kb_noise_acc = {(ev, kr): {} for ev in EPS_VALS for kr in KB_GRID_RATES}
    key_regimes = {
        "eps00_real": {}, "eps00_err30": {}, "eps00_err50": {},
        "eps00_drop50": {}, "eps00_noise50": {}, "eps00_wrong40": {}, "eps00_perm": {},
        "eps30_real": {}, "eps30_err30": {}, "eps30_err50": {},
        "eps30_drop50": {}, "eps30_wrong40": {}, "eps30_perm": {},
    }
    boot_diffs = {k: [] for k in ["eps00_err50", "eps00_drop50", "eps00_wrong40", "eps00_perm", "eps30_real", "eps30_wrong40"]}
    calib_coefs = {}

    for seed, path in avail:
        d = np.load(path)
        M_clean = d["M_clean"].astype(np.float64)
        V_clean = (M_clean > 0.0).astype(np.float64)
        calib = MulticlassCHRGCalib(gamma=1.0, C=0.25, power=2.0).fit(
            d["val_za"], d["val_zm"], d["y_val_aux"], d["y_val_main"], M_clean, seed=1000 + seed
        )
        calib_coefs[f"s{seed}"] = calib.coef_dict()
        y_aux, y_main = d["y_test_aux"], d["y_test_main"]

        for eps_val, tag in zip(EPS_VALS, EPS_TAGS):
            za = d[f"te_{tag}_za"]
            zm = d[f"te_{tag}_zm"]
            p_aux = softmax(za.astype(np.float64), axis=1)
            p_main = softmax(zm.astype(np.float64), axis=1)

            # Reliability diagnostics
            a_ok = (np.argmax(p_aux, axis=1) == y_aux)
            m_ok = (np.argmax(p_main, axis=1) == y_main)
            maxp = np.max(p_aux, axis=1)
            hc80 = 100.0 * float(np.mean(maxp[~a_ok] >= 0.80)) if (~a_ok).sum() > 0 else 0.0
            hc90 = 100.0 * float(np.mean(maxp[~a_ok] >= 0.90)) if (~a_ok).sum() > 0 else 0.0

            prior_c = np.clip(p_aux @ M_clean, 1e-6, 1.0)
            ind_c = prior_c / np.clip(prior_c.sum(axis=1, keepdims=True), 1e-8, None)
            f_ok = (np.argmax(zm.astype(np.float64) + np.log(prior_c), axis=1) == y_main)
            flips = (m_ok != f_ok)
            s_ent = 1.0 - entropy_norm(p_aux)
            s_cmp = np.clip(np.sum(p_main * (p_aux @ V_clean), axis=1), 0.0, 1.0)
            s_jsd = 1.0 - jsd_norm(p_main, ind_c)
            s_cal = calib.predict_gate(p_main, p_aux, M_clean, V_clean)
            rel_entry = {
                "aux_acc": 100.0 * float(a_ok.mean()),
                "main_f1": 100.0 * float(f1_score(y_main, np.argmax(zm, axis=1), average="macro", zero_division=0)),
                "shared_err_pct": 100.0 * float(((~a_ok) & (~m_ok)).sum() / max(1, (~m_ok).sum())),
                "hc80": hc80, "hc90": hc90,
                "auroc_aux_ent": float(roc_auc_score(a_ok.astype(int), s_ent)),
                "auroc_aux_cmp": float(roc_auc_score(a_ok.astype(int), s_cmp)),
                "auroc_flip_ent": float(roc_auc_score(f_ok[flips].astype(int), s_ent[flips])) if flips.sum() >= 6 and len(np.unique(f_ok[flips])) == 2 else np.nan,
                "auroc_flip_cmp": float(roc_auc_score(f_ok[flips].astype(int), s_cmp[flips])) if flips.sum() >= 6 and len(np.unique(f_ok[flips])) == 2 else np.nan,
                "auroc_flip_jsd": float(roc_auc_score(f_ok[flips].astype(int), s_jsd[flips])) if flips.sum() >= 6 and len(np.unique(f_ok[flips])) == 2 else np.nan,
                "auroc_flip_cal": float(roc_auc_score(f_ok[flips].astype(int), s_cal[flips])) if flips.sum() >= 6 and len(np.unique(f_ok[flips])) == 2 else np.nan,
            }
            per_eps_rel[tag].append(rel_entry)

            # 2D Grid A: Aux error sweep
            for er in AUX_GRID_RATES:
                pi_u = inject_aux_errors_multiclass(p_aux, y_aux, er, seed=seed)
                sc, _ = eval_multiclass_strategies(zm, p_main, pi_u, M_clean, V_clean, y_main, calib)
                for m, v in sc.items():
                    aux_grid_acc[(eps_val, er)].setdefault(m, []).append(v)

            # 2D Grid B: KB drop & noise sweeps
            for kr in KB_GRID_RATES:
                Md, Vd = corrupt_knowledge_matrix(M_clean, "drop", kr, seed=seed, row_normalize=True)
                scd, _ = eval_multiclass_strategies(zm, p_main, p_aux, Md, Vd, y_main, calib)
                for m, v in scd.items():
                    kb_drop_acc[(eps_val, kr)].setdefault(m, []).append(v)

                Mn, Vn = corrupt_knowledge_matrix(M_clean, "noise", kr, seed=seed, row_normalize=True)
                scn, _ = eval_multiclass_strategies(zm, p_main, p_aux, Mn, Vn, y_main, calib)
                for m, v in scn.items():
                    kb_noise_acc[(eps_val, kr)].setdefault(m, []).append(v)

            # Key summary regimes + paired bootstrap diffs (CHRG_Calib vs EntGate)
            if tag in ("eps_00", "eps_30"):
                pref = "eps00" if tag == "eps_00" else "eps30"
                # Real aux clean M
                sc_r, cv_r = eval_multiclass_strategies(zm, p_main, p_aux, M_clean, V_clean, y_main, calib)
                for m, v in sc_r.items():
                    key_regimes[f"{pref}_real"].setdefault(m, []).append(v)
                if f"{pref}_real" in boot_diffs:
                    boot_diffs[f"{pref}_real"].append(cv_r["CHRG_Calib"] - cv_r["EntGate"])
                # Err 30 / 50
                for er_lbl, er_v in [("err30", 0.30), ("err50", 0.50)]:
                    sc_e, cv_e = eval_multiclass_strategies(zm, p_main, inject_aux_errors_multiclass(p_aux, y_aux, er_v, seed=seed), M_clean, V_clean, y_main, calib)
                    for m, v in sc_e.items():
                        key_regimes[f"{pref}_{er_lbl}"].setdefault(m, []).append(v)
                    if f"{pref}_{er_lbl}" in boot_diffs:
                        boot_diffs[f"{pref}_{er_lbl}"].append(cv_e["CHRG_Calib"] - cv_e["EntGate"])
                # KB corruptions
                for k_lbl, k_mode, k_r in [("drop50", "drop", 0.50), ("noise50", "noise", 0.50), ("wrong40", "wrong_rows", 0.40), ("perm", "permute", 1.0)]:
                    reg_key = f"{pref}_{k_lbl}"
                    if reg_key not in key_regimes:
                        continue
                    Mk, Vk = corrupt_knowledge_matrix(M_clean, k_mode, k_r, seed=seed, row_normalize=True)
                    sc_k, cv_k = eval_multiclass_strategies(zm, p_main, p_aux, Mk, Vk, y_main, calib)
                    for m, v in sc_k.items():
                        key_regimes[reg_key].setdefault(m, []).append(v)
                    if reg_key in boot_diffs:
                        boot_diffs[reg_key].append(cv_k["CHRG_Calib"] - cv_k["EntGate"])

    # Export tidy rows
    for eps_val in EPS_VALS:
        for er in AUX_GRID_RATES:
            cell = aux_grid_acc[(eps_val, er)]
            base_m = float(np.mean(cell["NoConst"]))
            for m, vals in cell.items():
                ms = mean_sd(vals)
                aux_grid_rows.append({
                    "dataset": ds_key, "eps_pct": eps_val, "aux_err_pct": int(round(er * 100)),
                    "method": m, "mean": ms["mean"], "sd": ms["sd"], "delta_vs_noconst": round(ms["mean"] - base_m, 2),
                })
        for kr in KB_GRID_RATES:
            for c_type, store in [("drop", kb_drop_acc), ("noise", kb_noise_acc)]:
                cell = store[(eps_val, kr)]
                base_m = float(np.mean(cell["NoConst"]))
                for m, vals in cell.items():
                    ms = mean_sd(vals)
                    kb_grid_rows.append({
                        "dataset": ds_key, "eps_pct": eps_val, "kb_mode": c_type, "kb_rate_pct": int(round(kr * 100)),
                        "method": m, "mean": ms["mean"], "sd": ms["sd"], "delta_vs_noconst": round(ms["mean"] - base_m, 2),
                    })

    # Zero-crossing phase boundaries per eps & method
    phase_boundaries = {}
    for eps_val in EPS_VALS:
        phase_boundaries[f"eps_{eps_val:02d}"] = {}
        for m in ["HardMask", "LogBarrier_Fix", "BoundedAdd", "EntGate", "CHRG_Compat", "CHRG_Hybrid", "CHRG_Calib"]:
            deltas = [float(np.mean(aux_grid_acc[(eps_val, er)][m])) - float(np.mean(aux_grid_acc[(eps_val, er)]["NoConst"])) for er in AUX_GRID_RATES]
            phase_boundaries[f"eps_{eps_val:02d}"][m] = find_zero_crossing(AUX_GRID_RATES, deltas)

    # Reliability summary rows
    rel_summary = {}
    for eps_val, tag in zip(EPS_VALS, EPS_TAGS):
        entries = per_eps_rel[tag]
        agg = {}
        for k in entries[0].keys():
            vals = [e[k] for e in entries if not np.isnan(e[k])]
            agg[k] = round(float(np.mean(vals)), 4 if "auroc" in k else 2) if vals else None
            agg[f"{k}_sd"] = round(float(np.std(vals, ddof=1)), 4 if "auroc" in k else 2) if len(vals) > 1 else 0.0
        rel_summary[tag] = agg
        rel_rows.append({"dataset": ds_key, "eps_pct": eps_val, **agg})

    # Bootstrap tests (pooled across seeds via average per-sample correctness delta to keep N = test set size, NOT inflating N by 3x!)
    stats_out = {}
    raw_pvals, p_keys = [], []
    for k, vec_list in boot_diffs.items():
        if vec_list:
            avg_per_sample_diff = np.mean(np.stack(vec_list, axis=0), axis=0)
            res = paired_bootstrap_ci_p(avg_per_sample_diff, n_boot=2000, seed=2026)
            stats_out[k] = res
            raw_pvals.append(res["p_raw"])
            p_keys.append(k)
    if raw_pvals:
        adj = holm_bonferroni(raw_pvals)
        for k, p_adj in zip(p_keys, adj):
            stats_out[k]["p_holm"] = p_adj

    return {
        "n_seeds": len(avail),
        "calib_coefs": calib_coefs,
        "reliability": rel_summary,
        "phase_boundary_zero_crossing_aux_err_pct": phase_boundaries,
        "key_regimes": {rk: {m: mean_sd(vs) for m, vs in mv.items()} for rk, mv in key_regimes.items()},
        "paired_bootstrap_calib_vs_ent": stats_out,
    }


def process_bio_dataset(ds_key: str, file_pattern: str, aux_grid_rows: list, kb_grid_rows: list, rel_rows: list) -> dict:
    print(f"\n=== Aggregating BIO Benchmark: {ds_key} ===", flush=True)
    seed_files = [(s, P3_DIR / file_pattern.format(seed=s)) for s in SEEDS]
    avail = [(s, p) for s, p in seed_files if p.exists()]
    if not avail:
        print(f"  [WARN] No files found for {ds_key}", flush=True)
        return {}

    per_eps_rel = {t: [] for t in EPS_TAGS}
    aux_grid_acc = {(ev, er): {} for ev in EPS_VALS for er in AUX_GRID_RATES}
    kb_drop_acc = {(ev, kr): {} for ev in EPS_VALS for kr in KB_GRID_RATES}
    kb_noise_acc = {(ev, kr): {} for ev in EPS_VALS for kr in KB_GRID_RATES}
    key_regimes = {
        "eps00_real": {}, "eps00_err30": {}, "eps00_err50": {},
        "eps00_drop50": {}, "eps00_noise50": {}, "eps00_wrong40": {}, "eps00_perm": {},
        "eps30_real": {}, "eps30_err30": {}, "eps30_err50": {},
        "eps30_drop50": {}, "eps30_wrong40": {}, "eps30_perm": {},
    }
    boot_diffs = {k: [] for k in ["eps00_err50", "eps00_drop50", "eps00_wrong40", "eps00_perm", "eps30_real", "eps30_wrong40"]}
    calib_coefs = {}

    for seed, path in avail:
        d = np.load(path, allow_pickle=True)
        M_clean = d["M_clean"].astype(np.float64)
        V_clean = (M_clean > 0.0).astype(np.float64)
        bio_tags = [str(x) for x in d["bio_tags"].tolist()]
        calib = BioCHRGCalib(gamma=1.0, C=0.25, power=2.0).fit(
            d["val_za"], d["val_zbio"].astype(np.float32), d["y_val_aux"], d["y_val_bio"], d["val_lens"], M_clean, seed=1000 + seed
        )
        calib_coefs[f"s{seed}"] = calib.coef_dict()
        y_aux, y_bio, lengths = d["y_test_aux"], d["y_test_bio"], d["test_lens"]

        for eps_val, tag in zip(EPS_VALS, EPS_TAGS):
            za = d[f"te_{tag}_za"]
            zb = d[f"te_{tag}_zbio"].astype(np.float32)
            p_aux = softmax(za.astype(np.float64), axis=1)
            q_slot, q_ent, _ = compute_bio_token_slot_probs(zb, lengths)

            # Reliability diagnostics
            a_ok = (np.argmax(p_aux, axis=1) == y_aux)
            maxp = np.max(p_aux, axis=1)
            hc80 = 100.0 * float(np.mean(maxp[~a_ok] >= 0.80)) if (~a_ok).sum() > 0 else 0.0
            hc90 = 100.0 * float(np.mean(maxp[~a_ok] >= 0.90)) if (~a_ok).sum() > 0 else 0.0

            base_f1, base_sym = compute_span_f1(np.argmax(zb, axis=-1), y_bio, lengths, bio_tags)
            row_max = np.clip(M_clean.max(axis=1, keepdims=True), 1e-6, None)
            lp_bio_c = _slot_vec_to_bio_vec(np.log(np.clip(p_aux @ np.clip(M_clean / row_max, 0.0, 1.0), 1e-3, 1.0)).astype(np.float32), o_val=0.0)[:, None, :]
            _, sym_log_c = compute_span_f1(np.argmax(zb + lp_bio_c, axis=-1), y_bio, lengths, bio_tags)
            changed = (sym_log_c != base_sym)
            helped = (sym_log_c < base_sym)
            sigs_c = compute_bio_chrg_signals(p_aux, q_slot, q_ent, M_clean, V_clean)
            g_cal_utt = calib.predict_bio_gate(p_aux, q_slot, q_ent, M_clean, V_clean)
            # Utterance-weighted mean of calibrated gate over entity tokens
            w_ent = np.clip(q_ent.sum(axis=1), 1e-6, None)
            s_cal = np.where(q_ent.sum(axis=1) < 0.25, 1.0, (g_cal_utt * q_ent).sum(axis=1) / w_ent)

            rel_entry = {
                "aux_acc": 100.0 * float(a_ok.mean()),
                "main_f1": base_f1,
                "hc80": hc80, "hc90": hc90,
                "auroc_aux_ent": float(roc_auc_score(a_ok.astype(int), sigs_c["g_ent"][:, 0])),
                "auroc_aux_cmp": float(roc_auc_score(a_ok.astype(int), sigs_c["g_compat"][:, 0])),
                "auroc_flip_ent": float(roc_auc_score(helped[changed].astype(int), sigs_c["g_ent"][changed, 0])) if changed.sum() >= 6 and len(np.unique(helped[changed])) == 2 else np.nan,
                "auroc_flip_cmp": float(roc_auc_score(helped[changed].astype(int), sigs_c["g_compat"][changed, 0])) if changed.sum() >= 6 and len(np.unique(helped[changed])) == 2 else np.nan,
                "auroc_flip_cos": float(roc_auc_score(helped[changed].astype(int), sigs_c["g_cosine"][changed, 0])) if changed.sum() >= 6 and len(np.unique(helped[changed])) == 2 else np.nan,
                "auroc_flip_cal": float(roc_auc_score(helped[changed].astype(int), s_cal[changed])) if changed.sum() >= 6 and len(np.unique(helped[changed])) == 2 else np.nan,
            }
            per_eps_rel[tag].append(rel_entry)

            # 2D Grid A
            for er in AUX_GRID_RATES:
                pi_u = inject_aux_errors_multiclass(p_aux, y_aux, er, seed=seed)
                sc, _ = eval_bio_strategies(zb, q_slot, q_ent, pi_u, M_clean, V_clean, y_bio, lengths, bio_tags, calib)
                for m, v in sc.items():
                    aux_grid_acc[(eps_val, er)].setdefault(m, []).append(v)

            # 2D Grid B
            for kr in KB_GRID_RATES:
                Md, Vd = corrupt_knowledge_matrix(M_clean, "drop", kr, seed=seed, row_normalize=False)
                scd, _ = eval_bio_strategies(zb, q_slot, q_ent, p_aux, Md, Vd, y_bio, lengths, bio_tags, calib)
                for m, v in scd.items():
                    kb_drop_acc[(eps_val, kr)].setdefault(m, []).append(v)

                Mn, Vn = corrupt_knowledge_matrix(M_clean, "noise", kr, seed=seed, row_normalize=False)
                scn, _ = eval_bio_strategies(zb, q_slot, q_ent, p_aux, Mn, Vn, y_bio, lengths, bio_tags, calib)
                for m, v in scn.items():
                    kb_noise_acc[(eps_val, kr)].setdefault(m, []).append(v)

            if tag in ("eps_00", "eps_30"):
                pref = "eps00" if tag == "eps_00" else "eps30"
                sc_r, ne_r = eval_bio_strategies(zb, q_slot, q_ent, p_aux, M_clean, V_clean, y_bio, lengths, bio_tags, calib)
                for m, v in sc_r.items():
                    key_regimes[f"{pref}_real"].setdefault(m, []).append(v)
                if f"{pref}_real" in boot_diffs:
                    boot_diffs[f"{pref}_real"].append(ne_r["CHRG_Calib"] - ne_r["EntGate"])
                for er_lbl, er_v in [("err30", 0.30), ("err50", 0.50)]:
                    sc_e, ne_e = eval_bio_strategies(zb, q_slot, q_ent, inject_aux_errors_multiclass(p_aux, y_aux, er_v, seed=seed), M_clean, V_clean, y_bio, lengths, bio_tags, calib)
                    for m, v in sc_e.items():
                        key_regimes[f"{pref}_{er_lbl}"].setdefault(m, []).append(v)
                    if f"{pref}_{er_lbl}" in boot_diffs:
                        boot_diffs[f"{pref}_{er_lbl}"].append(ne_e["CHRG_Calib"] - ne_e["EntGate"])
                for k_lbl, k_mode, k_r in [("drop50", "drop", 0.50), ("noise50", "noise", 0.50), ("wrong40", "wrong_rows", 0.40), ("perm", "permute", 1.0)]:
                    reg_key = f"{pref}_{k_lbl}"
                    if reg_key not in key_regimes:
                        continue
                    Mk, Vk = corrupt_knowledge_matrix(M_clean, k_mode, k_r, seed=seed, row_normalize=False)
                    sc_k, ne_k = eval_bio_strategies(zb, q_slot, q_ent, p_aux, Mk, Vk, y_bio, lengths, bio_tags, calib)
                    for m, v in sc_k.items():
                        key_regimes[reg_key].setdefault(m, []).append(v)
                    if reg_key in boot_diffs:
                        boot_diffs[reg_key].append(ne_k["CHRG_Calib"] - ne_k["EntGate"])

    for eps_val in EPS_VALS:
        for er in AUX_GRID_RATES:
            cell = aux_grid_acc[(eps_val, er)]
            base_m = float(np.mean(cell["NoConst"]))
            for m, vals in cell.items():
                ms = mean_sd(vals)
                aux_grid_rows.append({
                    "dataset": ds_key, "eps_pct": eps_val, "aux_err_pct": int(round(er * 100)),
                    "method": m, "mean": ms["mean"], "sd": ms["sd"], "delta_vs_noconst": round(ms["mean"] - base_m, 2),
                })
        for kr in KB_GRID_RATES:
            for c_type, store in [("drop", kb_drop_acc), ("noise", kb_noise_acc)]:
                cell = store[(eps_val, kr)]
                base_m = float(np.mean(cell["NoConst"]))
                for m, vals in cell.items():
                    ms = mean_sd(vals)
                    kb_grid_rows.append({
                        "dataset": ds_key, "eps_pct": eps_val, "kb_mode": c_type, "kb_rate_pct": int(round(kr * 100)),
                        "method": m, "mean": ms["mean"], "sd": ms["sd"], "delta_vs_noconst": round(ms["mean"] - base_m, 2),
                    })

    phase_boundaries = {}
    for eps_val in EPS_VALS:
        phase_boundaries[f"eps_{eps_val:02d}"] = {}
        for m in ["HardMask", "LogBarrier_Fix", "BoundedAdd", "EntGate", "CHRG_Compat", "CHRG_TokCompat", "CHRG_Hybrid", "CHRG_Calib"]:
            deltas = [float(np.mean(aux_grid_acc[(eps_val, er)][m])) - float(np.mean(aux_grid_acc[(eps_val, er)]["NoConst"])) for er in AUX_GRID_RATES]
            phase_boundaries[f"eps_{eps_val:02d}"][m] = find_zero_crossing(AUX_GRID_RATES, deltas)

    rel_summary = {}
    for eps_val, tag in zip(EPS_VALS, EPS_TAGS):
        entries = per_eps_rel[tag]
        agg = {}
        for k in entries[0].keys():
            vals = [e[k] for e in entries if not np.isnan(e[k])]
            agg[k] = round(float(np.mean(vals)), 4 if "auroc" in k else 2) if vals else None
            agg[f"{k}_sd"] = round(float(np.std(vals, ddof=1)), 4 if "auroc" in k else 2) if len(vals) > 1 else 0.0
        rel_summary[tag] = agg
        rel_rows.append({"dataset": ds_key, "eps_pct": eps_val, **agg})

    stats_out = {}
    raw_pvals, p_keys = [], []
    for k, vec_list in boot_diffs.items():
        if vec_list:
            avg_diff = np.mean(np.stack(vec_list, axis=0), axis=0)
            res = paired_bootstrap_ci_p(avg_diff, n_boot=2000, seed=2026)
            stats_out[k] = res
            raw_pvals.append(res["p_raw"])
            p_keys.append(k)
    if raw_pvals:
        adj = holm_bonferroni(raw_pvals)
        for k, p_adj in zip(p_keys, adj):
            stats_out[k]["p_holm"] = p_adj

    return {
        "n_seeds": len(avail),
        "calib_coefs": calib_coefs,
        "reliability": rel_summary,
        "phase_boundary_zero_crossing_aux_err_pct": phase_boundaries,
        "key_regimes": {rk: {m: mean_sd(vs) for m, vs in mv.items()} for rk, mv in key_regimes.items()},
        "paired_bootstrap_calib_vs_ent": stats_out,
    }


def aggregate_goemotions_training_time() -> list:
    modes = ["NoConst", "Train_SemanticLoss", "Train_ForbiddenMass", "Train_BoundedAdd", "Train_EntGate", "Train_CHRG"]
    rows = []
    for mode in modes:
        tag = mode.lower()
        audits = []
        for s in SEEDS:
            p = P3_DIR / f"goemotions_{tag}_s{s}_audit.json"
            if p.exists():
                audits.append(json.loads(p.read_text(encoding="utf-8")))
        if not audits:
            continue
        row = {"mode": mode, "n_seeds": len(audits)}
        for eps_tag in ["eps_00", "eps_10", "eps_20", "eps_30"]:
            vals = [a["eps"][eps_tag]["fused_macro_f1"] for a in audits]
            ms = mean_sd(vals)
            row[f"{eps_tag}_mean"] = ms["mean"]
            row[f"{eps_tag}_sd"] = ms["sd"]
        # Internal interventions at eps_00
        for sub, keys in [("aux_sweep", ["oracle_0", "err_30", "err_50", "err_100"]), ("kb_sweep", ["drop_50", "noise_50", "wrong_rows_40", "permuted_M"])]:
            for k in keys:
                vals = [a["eps"]["eps_00"]["interventions"][sub][k] for a in audits]
                ms = mean_sd(vals)
                row[f"eps00_{k}_mean"] = ms["mean"]
                row[f"eps00_{k}_sd"] = ms["sd"]
        rows.append(row)
    return rows


def write_csv(path: Path, rows: List[dict]):
    if not rows:
        return
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main():
    import argparse
    global P3_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--p3_dir", type=str, default=str(P3_DIR))
    args = parser.parse_args()
    P3_DIR = Path(args.p3_dir)
    P3_DIR.mkdir(parents=True, exist_ok=True)

    aux_grid_rows, kb_grid_rows, rel_rows = [], [], []
    master = {}

    master["wos_46985"] = process_multiclass_dataset("wos_46985", "wos_roberta_s{seed}.npz", aux_grid_rows, kb_grid_rows, rel_rows)
    master["goemotions"] = process_multiclass_dataset("goemotions", "goemotions_noconst_s{seed}.npz", aux_grid_rows, kb_grid_rows, rel_rows)
    master["massive_en_bio"] = process_bio_dataset("massive_en_bio", "massive_en_us_bio_xlmr_s{seed}.npz", aux_grid_rows, kb_grid_rows, rel_rows)
    master["massive_ru_bio"] = process_bio_dataset("massive_ru_bio", "massive_ru_ru_bio_xlmr_s{seed}.npz", aux_grid_rows, kb_grid_rows, rel_rows)

    train_time_rows = aggregate_goemotions_training_time()
    master["goemotions_training_time_comparison"] = train_time_rows

    (P3_DIR / "phase3_master_summary.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    write_csv(P3_DIR / "phase3_2d_aux_grid.csv", aux_grid_rows)
    write_csv(P3_DIR / "phase3_2d_kb_grid.csv", kb_grid_rows)
    write_csv(P3_DIR / "phase3_reliability_paradox.csv", rel_rows)
    write_csv(P3_DIR / "phase3_training_time_table.csv", train_time_rows)
    print(f"\n=== Phase 3 Master Aggregation Complete -> {P3_DIR} ===", flush=True)


if __name__ == "__main__":
    main()
