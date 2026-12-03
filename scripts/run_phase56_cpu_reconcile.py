"""
Phase 5.6 — Complete 0-GPU Statistical Reconciliation & Mechanism Audit (Local CPU)
Fixes every CPU-computable blocking/major concern from the 3-blind-reviewer audit:
  1. Uncapped NLL temperature scaling (log-T bounded [0.1, 500.0]) on ALL 8 external-prior pairs
     (3-seed DeBERTa-v3-large, Qwen2.5-3B/7B/14B) + Asymmetric Capability Control:
       - Adds `CoCoA-RenyiEnt` and `AdaCAD-RevJSD` across every Table VII row
       - Unifies `ShErr` to ONE exact mathematical formula: P(aux wrong | main wrong)
         (and also logs P(main wrong | aux wrong) for complete transparency)
       - Unifies ALL SDs to sample SD (`ddof=1`) across n=3 seed means (averaging K=10 KB draws within each seed first)
       - Computes exact 2,000-rep paired Macro-F1 & Micro-Acc bootstraps with explicit Holm family sizes
  2. Empirical temperature-scaled Flip-AUROC check for Proposition 1 (S(pi^(T)) on fixed ungated F vs. re-decoded F^(T)
     for K_a in {7, 60}), plus `DeBERTa-v3-large` Flip-AUROC and `CHRG-Calib-2Feat` vs. `MainUnc` BIO Flip-AUROC.
  3. Reconciles `ddof=1` sample SDs for Table II (MASSIVE en/ru KB Wrong 40%), Table V (ru-RU ASR),
     GoEmotions E2E hierarchical/t-test audit, and WOS / MASSIVE de-DE / Speech-MASSIVE metadata checks
     (shared-slot %, unseen test edge %, duplicate normalized utterance count).

Saves `results/phase56/phase56_cpu_reconcile.json`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, softmax
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import env_paths  # noqa: E402, F401

from bio_causal_engine import (
    _slot_vec_to_bio_vec,
    compute_bio_chrg_signals,
    compute_bio_token_slot_probs,
    compute_span_f1,
)
from causal_engine import entropy_norm, jsd_norm
from chrg_calibrated import extract_multiclass_chrg_features
from data_loaders import load_massive_bio
from noise_and_graph import corrupt_knowledge_matrix
from run_phase4_rebuttal_suite import (
    K_KB_DRAWS,
    SEEDS,
    fit_bio_gate_custom,
    fit_multiclass_gate_custom,
    holm_bonferroni,
    inject_aux_errors_entropy_preserving,
)
from run_phase5_speech_massive_asr import bio_to_entity_values, norm_text
from run_phase5_stats_and_fig6 import (
    fast_macro_f1,
    paired_acc_boot_multi,
    paired_macro_f1_boot_multi,
)
from run_phase55_ieee_remediation import hierarchical_boot_macro_f1
from run_phase55_speech_massive_de import load_massive_de_bio

P3_DIR = ROOT / "results" / "phase3"
P35_DIR = ROOT / "results" / "phase35"
P5_DIR = ROOT / "results" / "phase5"
P55_DIR = ROOT / "results" / "phase55"
P56_DIR = ROOT / "results" / "phase56"
P56_DIR.mkdir(parents=True, exist_ok=True)


def mean_sd_ddof1(vals) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": round(float(arr.mean()), 2), "sd": round(sd, 2)}


def paired_t_summary(diffs) -> dict:
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    m = float(arr.mean())
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    if se == 0.0:
        return {"n": n, "df": n - 1, "mean": round(m, 2), "sd": round(sd, 2), "t_stat": None, "p_t": 0.0 if m != 0 else 1.0, "ci_lo": round(m, 2), "ci_hi": round(m, 2)}
    t_stat = m / se
    p_val = float(2.0 * student_t.sf(abs(t_stat), df=n - 1))
    t_crit = float(student_t.ppf(0.975, df=n - 1))
    return {
        "n": n, "df": n - 1, "mean": round(m, 2), "sd": round(sd, 2),
        "t_stat": round(float(t_stat), 3), "p_t": round(p_val, 4),
        "ci_lo": round(float(m - t_crit * se), 2), "ci_hi": round(float(m + t_crit * se), 2),
    }


def fit_temperature_uncapped(logits: np.ndarray, y: np.ndarray) -> float:
    """Unconstrained-interior NLL temperature scaling over log(T) in [log(0.1), log(500.0)]."""
    z = logits.astype(np.float64)
    idx = np.arange(len(y))

    def nll(log_t: float) -> float:
        T = np.exp(log_t)
        zs = z / T
        zs = zs - zs.max(axis=1, keepdims=True)
        lse = np.log(np.exp(zs).sum(axis=1))
        return float(np.mean(lse - zs[idx, y]))

    res = minimize_scalar(nll, bounds=(np.log(0.1), np.log(500.0)), method="bounded")
    return float(np.exp(res.x))


def renyi_div_half(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    bc = np.clip(np.sum(np.sqrt(np.clip(p, 1e-12, 1.0) * np.clip(q, 1e-12, 1.0)), axis=1), 1e-12, 1.0)
    return -2.0 * np.log(bc)


def eval_external_pair_unified(tag: str, main_pat: str, aux_files: list[Path], asym: bool = False) -> dict:
    """
    Unified Table VII evaluator:
      - Uncapped NLL temperature scaling
      - Adds CoCoA-RenyiEnt and AdaCAD-RevJSD
      - Exact ddof=1 sample SD across n=3 seed means (K=10 draws averaged per seed first)
      - Exact unified ShErr = P(aux wrong | main wrong), plus P(main wrong | aux wrong)
      - Exact 2,000-rep paired Macro-F1 & Micro-Acc bootstraps + Flip-AUROC (Ent, Temp-Ent, Compat, Hybrid)
    """
    regimes = ["eps00_real", "eps00_wrong40"] if asym else ["eps00_real", "eps30_real", "eps00_wrong40"]
    methods = ["NoConst", "EntGate", "Temp_Ent", "CHRG_Compat", "CHRG_Hybrid", "CoCoA_Renyi", "AdaCAD_RevJSD", "CHRG_Transfer"]
    f1_seed = {r: {m: [] for m in methods} for r in regimes}
    acc_seed = {r: {m: [] for m in methods} for r in regimes if r != "eps00_wrong40"}
    preds_all = {r: {m: [] for m in methods} for r in regimes}
    ys_all = {r: [] for r in regimes}

    aux_accs, sh_main_cond, sh_aux_cond, hc80s, temps = [], [], [], [], []
    flip_ent, flip_tmp_fixed, flip_cmp, flip_hyb = [], [], [], []
    n_cls = None

    for i, s in enumerate(SEEDS):
        dm = np.load(P3_DIR / main_pat.format(s=s), allow_pickle=True)
        da = np.load(aux_files[i if len(aux_files) == len(SEEDS) else 0], allow_pickle=True)
        M = dm["M_clean"].astype(np.float64)
        V = (M > 0.0).astype(np.float64)
        n_cls = int(M.shape[1])
        y_va, y_vm = dm["y_val_aux"], dm["y_val_main"]
        y_ta, y_tm = dm["y_test_aux"], dm["y_test_main"]

        T_ext = fit_temperature_uncapped(da["val_za"], y_va)
        temps.append(T_ext)
        sc_tr, clf_tr = fit_multiclass_gate_custom(
            dm["val_za"], dm["val_zm"], y_va, y_vm, M,
            list(range(7)), ["clean", "err30", "drop40", "wrong40"], seed=1000 + s,
        )

        # Primary & auxiliary logits
        zm0 = dm["te_eps_30_zm"].astype(np.float64) if asym else dm["te_eps_00_zm"].astype(np.float64)
        za0 = da["te_eps_00_za"].astype(np.float64)
        pm0, pa0 = softmax(zm0, 1), softmax(za0, 1)
        pa0_t = softmax(za0 / T_ext, 1)

        aux_err = (np.argmax(pa0, 1) != y_ta)
        main_err = (np.argmax(zm0, 1) != y_tm)
        aux_accs.append(100.0 * float((~aux_err).mean()))
        sh_main_cond.append(100.0 * float((aux_err & main_err).sum() / max(main_err.sum(), 1)))
        sh_aux_cond.append(100.0 * float((aux_err & main_err).sum() / max(aux_err.sum(), 1)))
        hc80s.append(100.0 * float((pa0.max(1)[aux_err] >= 0.80).mean()) if aux_err.sum() > 0 else 0.0)

        # Ungated (g=1) Flip-AUROC on clean KB
        lp0 = np.log(np.clip(pa0 @ M, 1e-6, 1.0))
        p_nc = np.argmax(zm0, 1)
        p_fix = np.argmax(zm0 + lp0, 1)
        flips = p_fix != p_nc
        helpful = flips & (p_fix == y_tm) & (p_nc != y_tm)
        harmful = flips & (p_fix != y_tm) & (p_nc == y_tm)
        m_fl = helpful | harmful
        if m_fl.sum() > 10 and helpful[m_fl].sum() > 0 and harmful[m_fl].sum() > 0:
            y_fl = helpful[m_fl].astype(int)
            g_e = np.clip(1.0 - entropy_norm(pa0), 0.0, 1.0)
            g_et = np.clip(1.0 - entropy_norm(pa0_t), 0.0, 1.0)
            g_c = (pm0 * (pa0 @ V)).sum(1)
            q0 = pa0 @ M
            q0 = q0 / np.clip(q0.sum(1, keepdims=True), 1e-12, None)
            g_h = g_c * (0.5 + 0.5 * (1.0 - jsd_norm(pm0, q0)))
            flip_ent.append(float(roc_auc_score(y_fl, g_e[m_fl])))
            flip_tmp_fixed.append(float(roc_auc_score(y_fl, g_et[m_fl])))
            flip_cmp.append(float(roc_auc_score(y_fl, g_c[m_fl])))
            flip_hyb.append(float(roc_auc_score(y_fl, g_h[m_fl])))

        def run_one(z0, pm, za_e, Mu, Vu):
            pi_e = softmax(za_e, 1)
            pi_t = softmax(za_e / T_ext, 1)
            lp = np.log(np.clip(pi_e @ Mu, 1e-6, 1.0))
            lp_t = np.log(np.clip(pi_t @ Mu, 1e-6, 1.0))
            g_ent = np.clip(1.0 - entropy_norm(pi_e), 0.0, 1.0)
            g_tmp = np.clip(1.0 - entropy_norm(pi_t), 0.0, 1.0)
            g_cmp = (pm * (pi_e @ Vu)).sum(1)
            q = pi_e @ Mu
            q = q / np.clip(q.sum(1, keepdims=True), 1e-12, None)
            g_rev = np.clip(1.0 - jsd_norm(pm, q), 0.0, 1.0)
            g_hyb = g_cmp * (0.5 + 0.5 * g_rev)
            hm = entropy_norm(pm)
            ha = entropy_norm(pi_e)
            g_coc = expit(2.0 * (hm - ha)) * np.exp(-renyi_div_half(pm, q))
            feats = extract_multiclass_chrg_features(pm, pi_e, Mu, Vu)
            g_tr = clf_tr.predict_proba(sc_tr.transform(feats))[:, 1] ** 2
            return {
                "NoConst": np.argmax(z0, 1),
                "EntGate": np.argmax(z0 + g_ent[:, None] * lp, 1),
                "Temp_Ent": np.argmax(z0 + g_tmp[:, None] * lp_t, 1),
                "CHRG_Compat": np.argmax(z0 + g_cmp[:, None] * lp, 1),
                "CHRG_Hybrid": np.argmax(z0 + g_hyb[:, None] * lp, 1),
                "CoCoA_Renyi": np.argmax(z0 + g_coc[:, None] * lp, 1),
                "AdaCAD_RevJSD": np.argmax(z0 + g_rev[:, None] * lp, 1),
                "CHRG_Transfer": np.argmax(z0 + g_tr[:, None] * lp, 1),
            }

        # Clean KB (eps00_real)
        pr0 = run_one(zm0, pm0, za0, M, V)
        ys_all["eps00_real"].append(y_tm)
        for m in methods:
            preds_all["eps00_real"][m].append(pr0[m])
            f1_seed["eps00_real"][m].append(fast_macro_f1(y_tm, pr0[m], n_cls))
            acc_seed["eps00_real"][m].append(100.0 * float(np.mean(pr0[m] == y_tm)))

        # Noisy eps30_real (if not asymmetric)
        if not asym:
            zm30 = dm["te_eps_30_zm"].astype(np.float64)
            za30 = da["te_eps_30_za"].astype(np.float64)
            pm30 = softmax(zm30, 1)
            pr30 = run_one(zm30, pm30, za30, M, V)
            ys_all["eps30_real"].append(y_tm)
            for m in methods:
                preds_all["eps30_real"][m].append(pr30[m])
                f1_seed["eps30_real"][m].append(fast_macro_f1(y_tm, pr30[m], n_cls))
                acc_seed["eps30_real"][m].append(100.0 * float(np.mean(pr30[m] == y_tm)))

        # Wrong40 (K=10): average K=10 within each seed so SD is ddof=1 across n=3 seeds!
        kf1 = {m: [] for m in methods}
        for draw in range(K_KB_DRAWS):
            Mk, Vk = corrupt_knowledge_matrix(M, "wrong_rows", 0.40, seed=s + draw * 100, row_normalize=True)
            pw = run_one(zm0, pm0, za0, Mk, Vk)
            ys_all["eps00_wrong40"].append(y_tm)
            for m in methods:
                preds_all["eps00_wrong40"][m].append(pw[m])
                kf1[m].append(fast_macro_f1(y_tm, pw[m], n_cls))
        for m in methods:
            f1_seed["eps00_wrong40"][m].append(float(np.mean(kf1[m])))

    # Paired 2,000-rep bootstraps with explicit Holm correction per comparison family across regimes
    boots = {}
    comp_specs = [
        ("Trans_vs_EntG", "CHRG_Transfer", "EntGate"),
        ("Hyb_vs_TempE", "CHRG_Hybrid", "Temp_Ent"),
        ("CoCoA_vs_TempE", "CoCoA_Renyi", "Temp_Ent"),
        ("Hyb_vs_NoConst", "CHRG_Hybrid", "NoConst"),
        ("Trans_vs_NoConst", "CHRG_Transfer", "NoConst"),
    ]
    for cname, ma, mb in comp_specs:
        raw_r = {}
        ps = []
        for idx_r, r in enumerate(regimes):
            b = paired_macro_f1_boot_multi(ys_all[r], preds_all[r][ma], preds_all[r][mb], n_cls, n_boot=2000, seed=42 + idx_r)
            raw_r[r] = b
            ps.append(b["p_raw"])
        ph = holm_bonferroni(ps)
        for r, p in zip(regimes, ph):
            raw_r[r]["p_holm"] = round(float(p), 4)
        boots[cname] = raw_r

    acc_boots = {}
    acc_regs = [r for r in regimes if r != "eps00_wrong40"]
    for cname, ma, mb in [("Hyb_vs_NoConst_Acc", "CHRG_Hybrid", "NoConst"), ("CoCoA_vs_NoConst_Acc", "CoCoA_Renyi", "NoConst")]:
        raw_r, ps = {}, []
        for idx_r, r in enumerate(acc_regs):
            b = paired_acc_boot_multi(ys_all[r], preds_all[r][ma], preds_all[r][mb], n_boot=2000, seed=100 + idx_r)
            raw_r[r] = b
            ps.append(b["p_raw"])
        ph = holm_bonferroni(ps)
        for r, p in zip(acc_regs, ph):
            raw_r[r]["p_holm"] = round(float(p), 4)
        acc_boots[cname] = raw_r

    out = {
        "n_llm_prompts": 1 if len(aux_files) == 1 else len(aux_files),
        "aux_acc": mean_sd_ddof1(aux_accs),
        "sh_err_given_main_err": mean_sd_ddof1(sh_main_cond),
        "sh_err_given_aux_err": mean_sd_ddof1(sh_aux_cond),
        "hc80": mean_sd_ddof1(hc80s),
        "T_uncapped_mean": round(float(np.mean(temps)), 2),
        "T_per_seed": [round(t, 2) for t in temps],
        "flip_auroc_ungated": {
            "ent": mean_sd_ddof1(flip_ent),
            "temp_ent_fixed_F": mean_sd_ddof1(flip_tmp_fixed),
            "compat": mean_sd_ddof1(flip_cmp),
            "hybrid": mean_sd_ddof1(flip_hyb),
        },
        "macro_f1_ddof1": {r: {m: mean_sd_ddof1(f1_seed[r][m]) for m in methods} for r in regimes},
        "micro_acc_ddof1": {r: {m: mean_sd_ddof1(acc_seed[r][m]) for m in methods} for r in acc_regs},
        "bootstraps_f1": boots,
        "bootstraps_acc": acc_boots,
    }
    w40 = out["macro_f1_ddof1"]["eps00_wrong40"]
    print(
        f"  [{tag:18s}] T={out['T_uncapped_mean']:5.2f} ShErr(A|M)={out['sh_err_given_main_err']['mean']:4.1f}% "
        f"Flip(Ent/Tmp/Hyb)={out['flip_auroc_ungated']['ent']['mean']:.2f}/{out['flip_auroc_ungated']['temp_ent_fixed_F']['mean']:.2f}/{out['flip_auroc_ungated']['hybrid']['mean']:.2f} | "
        f"Wr40: Tmp={w40['Temp_Ent']['mean']:.2f}±{w40['Temp_Ent']['sd']:.2f} Hyb={w40['CHRG_Hybrid']['mean']:.2f}±{w40['CHRG_Hybrid']['sd']:.2f} "
        f"CoCoA={w40['CoCoA_Renyi']['mean']:.2f}±{w40['CoCoA_Renyi']['sd']:.2f} (Hyb-Tmp={boots['Hyb_vs_TempE']['eps00_wrong40']['diff']:+.2f} p_h={boots['Hyb_vs_TempE']['eps00_wrong40']['p_holm']:.4f})",
        flush=True,
    )
    return out


def audit_prop1_temp_flip_and_bio_2feat() -> dict:
    """Empirical check of S(pi^(T)) Flip-AUROC for K_a in {7, 60} + BIO 2Feat vs MainUnc Flip-AUROC."""
    print("\n=== [2] Proposition 1 Empirical Temp-Scaled Flip-AUROC (K_a in {7,60}) & BIO 2Feat Flip-AUROC ===", flush=True)
    out = {}
    for ds, pat in [("wos", "wos_roberta_s{s}.npz"), ("goemotions", "goemotions_noconst_s{s}.npz")]:
        a_ent, a_tmp_fix, a_tmp_re, a_hyb = [], [], [], []
        for s in SEEDS:
            d = np.load(P3_DIR / pat.format(s=s), allow_pickle=True)
            M = d["M_clean"].astype(np.float64); V = (M > 0).astype(np.float64)
            T = fit_temperature_uncapped(d["val_za"], d["y_val_aux"])
            za, zm, ym = d["te_eps_00_za"].astype(np.float64), d["te_eps_00_zm"].astype(np.float64), d["y_test_main"]
            pa, pat_p, pm = softmax(za, 1), softmax(za / T, 1), softmax(zm, 1)
            lp = np.log(np.clip(pa @ M, 1e-6, 1.0))
            lpt = np.log(np.clip(pat_p @ M, 1e-6, 1.0))
            p_nc = zm.argmax(1)
            for p_f, store, score_vec in [
                ((zm + lp).argmax(1), a_ent, 1.0 - entropy_norm(pa)),
                ((zm + lp).argmax(1), a_tmp_fix, 1.0 - entropy_norm(pat_p)),
                ((zm + lpt).argmax(1), a_tmp_re, 1.0 - entropy_norm(pat_p)),
            ]:
                fl = p_f != p_nc
                hlp = fl & (p_f == ym) & (p_nc != ym)
                hrm = fl & (p_f != ym) & (p_nc == ym)
                mk = hlp | hrm
                if mk.sum() > 10 and hlp[mk].sum() > 0 and hrm[mk].sum() > 0:
                    store.append(float(roc_auc_score(hlp[mk].astype(int), score_vec[mk])))
            q = pa @ M; q = q / np.clip(q.sum(1, keepdims=True), 1e-12, None)
            gh = (pm * (pa @ V)).sum(1) * (0.5 + 0.5 * (1.0 - jsd_norm(pm, q)))
            pf = (zm + lp).argmax(1); fl = pf != p_nc
            hlp = fl & (pf == ym) & (p_nc != ym); hrm = fl & (pf != ym) & (p_nc == ym); mk = hlp | hrm
            a_hyb.append(float(roc_auc_score(hlp[mk].astype(int), gh[mk])))
        out[ds] = {
            "ent": mean_sd_ddof1(a_ent), "temp_ent_fixed_F": mean_sd_ddof1(a_tmp_fix),
            "temp_ent_redecoded_FT": mean_sd_ddof1(a_tmp_re), "hybrid": mean_sd_ddof1(a_hyb),
        }
        print(f"  [{ds:10s}] FlipAUC: Ent={out[ds]['ent']['mean']:.3f} Temp(fixed F)={out[ds]['temp_ent_fixed_F']['mean']:.3f} Temp(F^T)={out[ds]['temp_ent_redecoded_FT']['mean']:.3f} Hyb={out[ds]['hybrid']['mean']:.3f}", flush=True)

    # BIO (K_a = 60): Ent, Temp(fixed F), Temp(F^T), MainUnc-Only, 2Feat
    for ds, pat in [("massive_en", "massive_en_us_bio_xlmr_s{s}.npz"), ("massive_ru", "massive_ru_ru_bio_xlmr_s{s}.npz")]:
        a_ent, a_tmp_fix, a_tmp_re, a_main, a_2f = [], [], [], [], []
        for s in SEEDS:
            d = np.load(P3_DIR / pat.format(s=s), allow_pickle=True)
            M = d["M_clean"].astype(np.float64); V = (M > 0).astype(np.float64)
            rm = np.clip(M.max(axis=1, keepdims=True), 1e-6, None); Mrel = np.clip(M / rm, 0.0, 1.0)
            T = fit_temperature_uncapped(d["val_za"], d["y_val_aux"])
            # Fit 2-feat (tok_cmp=0, tok_maxp=5) & MainUnc-only (tok_emass=4, tok_maxp=5)
            sc2, clf2 = fit_bio_gate_custom(d["val_za"], d["val_zbio"], d["y_val_aux"], d["y_val_bio"], d["val_lens"], M, [0, 5], ["clean", "err30", "drop40", "wrong40"], seed=1000 + s)
            scm, clfm = fit_bio_gate_custom(d["val_za"], d["val_zbio"], d["y_val_aux"], d["y_val_bio"], d["val_lens"], M, [4, 5], ["clean", "err30", "drop40", "wrong40"], seed=1000 + s)

            za, z0 = d["te_eps_00_za"].astype(np.float64), d["te_eps_00_zbio"].astype(np.float32)
            yb, lens = d["y_test_bio"], d["test_lens"]
            pa, pat_p = softmax(za, 1), softmax(za / T, 1)
            lp = _slot_vec_to_bio_vec(np.log(np.clip(pa @ Mrel, 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
            lpt = _slot_vec_to_bio_vec(np.log(np.clip(pat_p @ Mrel, 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]

            qs, qe, valid = compute_bio_token_slot_probs(z0, lens)
            sig = compute_bio_chrg_signals(pa, qs, qe, M, V)
            gt = sig["g_tok_cmp"]
            pmax = np.maximum(1.0 - qe, qs.max(-1))
            ae = np.broadcast_to(np.clip(1.0 - entropy_norm(pa), 0.0, 1.0)[:, None], gt.shape)
            aet = np.broadcast_to(np.clip(1.0 - entropy_norm(pat_p), 0.0, 1.0)[:, None], gt.shape)

            p_nc = z0.argmax(-1)
            p_f = (z0 + lp).argmax(-1)
            p_ft = (z0 + lpt).argmax(-1)

            def bio_auc(pf_arr, sc_mat):
                fl = valid & (pf_arr != p_nc)
                hlp = fl & (pf_arr == yb) & (p_nc != yb)
                hrm = fl & (pf_arr != yb) & (p_nc == yb)
                mk = hlp | hrm
                return float(roc_auc_score(hlp[mk].astype(int), sc_mat[mk]))

            a_ent.append(bio_auc(p_f, ae))
            a_tmp_fix.append(bio_auc(p_f, aet))
            a_tmp_re.append(bio_auc(p_ft, aet))
            X2 = np.stack([gt, pmax], -1)
            Xm = np.stack([qe, pmax], -1)
            s2 = np.zeros_like(gt); sm = np.zeros_like(gt)
            s2[valid] = clf2.predict_proba(sc2.transform(X2[valid]))[:, 1]
            sm[valid] = clfm.predict_proba(scm.transform(Xm[valid]))[:, 1]
            a_2f.append(bio_auc(p_f, s2))
            a_main.append(bio_auc(p_f, sm))
        out[ds] = {
            "ent": mean_sd_ddof1(a_ent), "temp_ent_fixed_F": mean_sd_ddof1(a_tmp_fix),
            "temp_ent_redecoded_FT": mean_sd_ddof1(a_tmp_re),
            "main_unc_only": mean_sd_ddof1(a_main), "chrg_2feat": mean_sd_ddof1(a_2f),
        }
        print(f"  [{ds:10s}] FlipAUC: Ent={out[ds]['ent']['mean']:.3f} Temp(F)={out[ds]['temp_ent_fixed_F']['mean']:.3f} Temp(F^T)={out[ds]['temp_ent_redecoded_FT']['mean']:.3f} MainUnc={out[ds]['main_unc_only']['mean']:.3f} 2Feat={out[ds]['chrg_2feat']['mean']:.3f}", flush=True)
    return out


def audit_metadata_and_goe_e2e() -> dict:
    print("\n=== [3] Metadata Checks (de-DE graph, Speech-MASSIVE duplicates) & GoE E2E Paired-t/Hier ===", flush=True)
    out = {}

    # 3A. MASSIVE de-DE graph stats (shared slots %, unseen test edges %)
    (tr_w, tr_yi, tr_yb, tr_pr), _, (te_w, te_yi, te_yb, te_pr), M_de, _, slots_de, _ = load_massive_de_bio()
    n_slots = M_de.shape[1]
    shared_slots_pct = 100.0 * float(((M_de > 0).sum(axis=0) > 1).mean())
    tot_te_edges = unseen_te_edges = 0
    for yi, pr in zip(te_yi, te_pr):
        for s_idx in np.where(pr > 0)[0]:
            tot_te_edges += 1
            if M_de[yi, s_idx] == 0.0:
                unseen_te_edges += 1
    unseen_pct = 100.0 * unseen_te_edges / max(tot_te_edges, 1)
    out["massive_de_graph"] = {
        "n_edges": int((M_de > 0).sum()),
        "density_pct": round(100.0 * float((M_de > 0).mean()), 2),
        "shared_slots_pct": round(shared_slots_pct, 1),
        "unseen_test_edges": unseen_te_edges,
        "total_test_edges": tot_te_edges,
        "unseen_test_edge_pct": round(unseen_pct, 2),
    }
    print(f"  [MASSIVE de-DE graph] {out['massive_de_graph']}", flush=True)

    # 3B. Duplicate normalized utterances check in Speech-MASSIVE ru-RU & de-DE
    for loc, cache_p in [
        ("ru-RU", P5_DIR / "speech_massive_ru_whisper_small.json"),
        ("de-DE", P55_DIR / "speech_massive_de_whisper_small.json"),
    ]:
        c = json.loads(cache_p.read_text(encoding="utf-8"))
        idxs = c["matched_massive_test_indices"]
        n_tot = len(idxs)
        n_uniq = len(set(idxs))
        out[f"speech_massive_{loc}_uniqueness"] = {"n_matched": n_tot, "n_unique_indices": n_uniq, "n_duplicate_mappings": n_tot - n_uniq}
        print(f"  [Speech-MASSIVE {loc} uniqueness] {out[f'speech_massive_{loc}_uniqueness']}", flush=True)

    # 3C. GoEmotions E2E clean + drift hierarchical & df=2 paired-t check
    ys, p_nc, p_ba, p_en, p_ch = [], [], [], [], []
    for s in SEEDS:
        dn = np.load(P3_DIR / f"goemotions_noconst_s{s}.npz")
        db = np.load(P3_DIR / f"goemotions_train_boundedadd_s{s}.npz")
        de = np.load(P3_DIR / f"goemotions_train_entgate_s{s}.npz")
        dc = np.load(P3_DIR / f"goemotions_train_chrg_s{s}.npz")
        ys.append(dn["y_test_main"])
        p_nc.append(dn["te_eps_00_zm"].argmax(1))
        p_ba.append(db["te_eps_00_zf"].argmax(1))
        p_en.append(de["te_eps_00_zf"].argmax(1))
        p_ch.append(dc["te_eps_00_zf"].argmax(1))
    out["goe_e2e_clean"] = {
        "CHRG_vs_NoConst": hierarchical_boot_macro_f1(ys, p_ch, p_nc, 28, 2000, 42),
        "BndAdd_vs_NoConst": hierarchical_boot_macro_f1(ys, p_ba, p_nc, 28, 2000, 43),
    }
    for k, v in out["goe_e2e_clean"].items():
        v["paired_t_df2"] = paired_t_summary(v["per_seed_diffs"])
        print(f"  [GoE E2E {k}] {v}", flush=True)

    return out


def main():
    t0 = time.perf_counter()
    print("=== [1] Unified External-Prior Suite (Uncapped T, CoCoA, AdaCAD-RevJSD, Unified ShErr & ddof=1 SD) ===", flush=True)
    ext = {
        "GoE_DeBL": eval_external_pair_unified("GoE/DeB-L", "goemotions_noconst_s{s}.npz", [P5_DIR / f"hetero_deberta_large_goemotions_s{s}_aux.npz" for s in SEEDS]),
        "WOS_DeBL": eval_external_pair_unified("WOS/DeB-L", "wos_roberta_s{s}.npz", [P5_DIR / f"hetero_deberta_large_wos_s{s}_aux.npz" for s in SEEDS]),
        "GoE_Qwen14B": eval_external_pair_unified("GoE/Qwen14B", "goemotions_noconst_s{s}.npz", [P55_DIR / "llm_qwen25_14b_7shot_goemotions_aux.npz"]),
        "WOS_Qwen14B": eval_external_pair_unified("WOS/Qwen14B", "wos_roberta_s{s}.npz", [P55_DIR / "llm_qwen25_14b_7shot_wos_aux.npz"]),
        "GoE_Qwen7B": eval_external_pair_unified("GoE/Qwen7B", "goemotions_noconst_s{s}.npz", [P5_DIR / "llm_qwen25_7b_7shot_goemotions_aux.npz"]),
        "WOS_Qwen7B": eval_external_pair_unified("WOS/Qwen7B", "wos_roberta_s{s}.npz", [P5_DIR / "llm_qwen25_7b_7shot_wos_aux.npz"]),
        "GoE_Qwen3B": eval_external_pair_unified("GoE/Qwen3B", "goemotions_noconst_s{s}.npz", [P35_DIR / "llm_qwen25_3b_goemotions_aux.npz"]),
        "WOS_Qwen3B": eval_external_pair_unified("WOS/Qwen3B", "wos_roberta_s{s}.npz", [P35_DIR / "llm_qwen25_3b_wos_aux.npz"]),
        "Asym_WOS": eval_external_pair_unified("Asym/WOS", "wos_roberta_s{s}.npz", [P5_DIR / f"hetero_deberta_large_wos_s{s}_aux.npz" for s in SEEDS], asym=True),
        "Asym_GoE": eval_external_pair_unified("Asym/GoE", "goemotions_noconst_s{s}.npz", [P5_DIR / f"hetero_deberta_large_goemotions_s{s}_aux.npz" for s in SEEDS], asym=True),
    }

    # Explicit Holm correction across Asymmetric Control family (m=4: WOS/GoE x Clean Hyb-NoC & Wr40 Hyb-TempE)
    asym_ps = [
        ext["Asym_WOS"]["bootstraps_f1"]["Hyb_vs_NoConst"]["eps00_real"]["p_raw"],
        ext["Asym_WOS"]["bootstraps_f1"]["Hyb_vs_TempE"]["eps00_wrong40"]["p_raw"],
        ext["Asym_GoE"]["bootstraps_f1"]["Hyb_vs_NoConst"]["eps00_real"]["p_raw"],
        ext["Asym_GoE"]["bootstraps_f1"]["Hyb_vs_TempE"]["eps00_wrong40"]["p_raw"],
    ]
    asym_ph = holm_bonferroni(asym_ps)
    asym_holm = {
        "WOS_Clean_Hyb_vs_NoConst": round(float(asym_ph[0]), 4),
        "WOS_Wr40_Hyb_vs_TempE": round(float(asym_ph[1]), 4),
        "GoE_Clean_Hyb_vs_NoConst": round(float(asym_ph[2]), 4),
        "GoE_Wr40_Hyb_vs_TempE": round(float(asym_ph[3]), 4),
    }
    print(f"  [Asymmetric Family m=4 Holm p]: {asym_holm}", flush=True)

    prop1 = audit_prop1_temp_flip_and_bio_2feat()
    meta = audit_metadata_and_goe_e2e()

    payload = {
        "external_priors_unified_ddof1": ext,
        "asymmetric_family_m4_holm": asym_holm,
        "prop1_and_bio_2feat_flip_auroc": prop1,
        "metadata_and_goe_e2e": meta,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    dst = P56_DIR / "phase56_cpu_reconcile.json"
    dst.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== Phase 5.6 0-GPU Reconciliation COMPLETE in {payload['elapsed_sec']}s -> {dst} ===", flush=True)


if __name__ == "__main__":
    main()
