"""
Phase 5.5 Local CPU Micro-Refinements (Zero GPU needed, ~30-60s):
  1. Upgrade Appendix Table 9 (Alternative Constraint Bases) from K=1 to exact K=10 KB draws
     and fix Prior-Debiased LLR to use exact training-set class prior P_train(y_main)
     (instead of validation labels y_vm).
  2. Recompute Figure 3 Panel C (fig7_rebuttal_fair_baselines.pdf) with K=10 SD error bars
     and exact P_train Debiased LLR so Figure 3C <-> Table 9 match 100.00%.
  3. Upgrade Table 13A (WOS-46985 E2E) paired bootstraps from 500/1000 to uniform 2,000
     replicates across ALL 6 comparisons (matching the rest of the paper identically).
  4. Recompute Table 14 (Qualitative Test Examples) gate values under the exact unified
     Phase-4 EP CHRG-Calib fit (eliminating Phase-3 one-hot provenance caveat).

Saves `results/phase5/phase55_cpu_refinements.json` and updates Figure 3 PDF/PNG.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import env_paths  # noqa: E402, F401

from bio_causal_engine import compute_bio_chrg_signals, compute_bio_token_slot_probs, extract_bio_spans
from causal_engine import entropy_norm, jsd_norm
from chrg_calibrated import BioCHRGCalib, extract_multiclass_chrg_features
from data_loaders import load_goemotions, load_massive_bio, load_wos46985
from noise_and_graph import corrupt_knowledge_matrix
from run_phase4_rebuttal_suite import (
    K_KB_DRAWS,
    SEEDS,
    fit_bio_gate_custom,
    fit_multiclass_gate_custom,
    holm_bonferroni,
    inject_aux_errors_entropy_preserving,
    mean_sd,
)
from run_phase5_stats_and_fig6 import fast_macro_f1, paired_macro_f1_boot_multi

P3_DIR = ROOT / "results" / "phase3"
P4_DIR = ROOT / "results" / "phase4"
P5_DIR = ROOT / "results" / "phase5"
MS_FIG_DIR = ROOT / "manuscript" / "figures"


def recompute_table9_k10_ptrain() -> dict:
    """Recompute all 30 cells of Appendix Table 9 with exact K=10 KB draws and true P_train(y_main)."""
    print("\n=== [1] Recomputing Appendix Table 9 (K=10 KB draws + exact P_train Debiased LLR) ===", flush=True)
    (_, _, tr_ym_wos), *_ = load_wos46985()
    (_, _, tr_ym_goe), *_ = load_goemotions()
    train_priors = {
        "wos_46985": (np.bincount(tr_ym_wos, minlength=134) + 1.0),
        "goemotions": (np.bincount(tr_ym_goe, minlength=28) + 1.0),
    }
    for k in train_priors:
        train_priors[k] = train_priors[k] / train_priors[k].sum()

    out = {}
    csv_rows = []
    for ds_key, pat in [("wos_46985", "wos_roberta_s{seed}.npz"), ("goemotions", "goemotions_noconst_s{seed}.npz")]:
        p_prior = train_priors[ds_key]
        out[ds_key] = {}
        bases = ["Smoothed_LogBarrier", "Debiased_LLR", "ProbMix_MoE"]
        regs = ["clean", "err50", "drop50", "wrong40", "perm"]
        gates = ["Fix", "EntGate", "CHRG_Compat"]
        acc = {b: {r: {g: [] for g in gates} for r in regs} for b in bases}

        for s in SEEDS:
            d = np.load(P3_DIR / pat.format(seed=s), allow_pickle=True)
            M = d["M_clean"].astype(np.float64)
            V = (M > 0.0).astype(np.float64)
            za = d["te_eps_00_za"].astype(np.float64)
            zm = d["te_eps_00_zm"].astype(np.float64)
            ya = d["y_test_aux"]
            ym = d["y_test_main"]
            n_cls = int(M.shape[1])
            pm = softmax(zm, 1)
            pa_clean = softmax(za, 1)
            pa_e50 = inject_aux_errors_entropy_preserving(za, ya, 0.50, seed=s)

            def eval_bases(pi_u, Mu, Vu):
                U = np.full_like(Mu, 1.0 / Mu.shape[1])
                Ms = 0.95 * Mu + 0.05 * U
                lp_s = np.log(np.clip(pi_u @ Ms, 1e-6, 1.0))
                llr = lp_s - np.log(np.clip(p_prior[None, :], 1e-6, 1.0))
                q_tilde = pi_u @ Mu
                q_tilde = q_tilde / np.clip(q_tilde.sum(1, keepdims=True), 1e-12, None)

                g_map = {
                    "Fix": np.ones(len(zm), dtype=np.float64),
                    "EntGate": np.clip(1.0 - entropy_norm(pi_u), 0.0, 1.0),
                    "CHRG_Compat": (pm * (pi_u @ Vu)).sum(1),
                }
                res = {}
                for gn, g in g_map.items():
                    p1 = np.argmax(zm + g[:, None] * lp_s, 1)
                    p2 = np.argmax(zm + g[:, None] * llr, 1)
                    p3 = np.argmax((1.0 - 0.5 * g[:, None]) * pm + 0.5 * g[:, None] * q_tilde, 1)
                    res[("Smoothed_LogBarrier", gn)] = fast_macro_f1(ym, p1, n_cls)
                    res[("Debiased_LLR", gn)] = fast_macro_f1(ym, p2, n_cls)
                    res[("ProbMix_MoE", gn)] = fast_macro_f1(ym, p3, n_cls)
                return res

            # Clean & Err50(EP)
            for rname, pi_u in [("clean", pa_clean), ("err50", pa_e50)]:
                rdict = eval_bases(pi_u, M, V)
                for (b, gn), val in rdict.items():
                    acc[b][rname][gn].append(val)

            # Exact K=10 KB draws
            for rname, kmode, rate in [("drop50", "drop", 0.50), ("wrong40", "wrong_rows", 0.40), ("perm", "permute", 1.0)]:
                draw_acc = {(b, gn): [] for b in bases for gn in gates}
                for draw in range(K_KB_DRAWS):
                    Mk, Vk = corrupt_knowledge_matrix(M, kmode, rate, seed=s + draw * 100, row_normalize=True)
                    rdict = eval_bases(pa_clean, Mk, Vk)
                    for k2, val in rdict.items():
                        draw_acc[k2].append(val)
                for (b, gn), vals in draw_acc.items():
                    acc[b][rname][gn].append(float(np.mean(vals)))

        for b in bases:
            out[ds_key][b] = {}
            for r in regs:
                out[ds_key][b][r] = {}
                for gn in gates:
                    ms = mean_sd(acc[b][r][gn])
                    out[ds_key][b][r][gn] = ms
                    csv_rows.append({"dataset": ds_key, "base": b, "regime": r, "method": gn, "macro_f1_mean": ms["mean"], "macro_f1_sd": ms["sd"]})
            print(f"  [{ds_key:10s} | {b:19s}]", flush=True)
            for gn in gates:
                row_s = "  ".join(f"{r}={out[ds_key][b][r][gn]['mean']:.2f}±{out[ds_key][b][r][gn]['sd']:.2f}" for r in regs)
                print(f"    {gn:12s}: {row_s}", flush=True)

    pd.DataFrame(csv_rows).to_csv(P5_DIR / "phase55_alternative_bases_k10.csv", index=False)
    return out


def recompute_wos_e2e_boot_2000() -> dict:
    """Recompute Table 13A (WOS-46985 E2E) with uniform 2,000 paired bootstrap replicates across all 6 tests."""
    print("\n=== [2] Upgrading Table 13A (WOS E2E) to uniform 2,000 bootstrap replicates ===", flush=True)
    n_cls = 134
    ys_clean, p_nc, p_ch, p_ba = [], [], [], []
    ys_e50, ch_e50, en_e50 = [], [], []
    ys_d50, ch_d50, en_d50 = [], [], []
    ys_w40, ch_w40, en_w40 = [], [], []
    ys_pm, ch_pm, en_pm = [], [], []

    def fuse_eval(mode, zm, pa, Mk, Vk):
        lp = np.log(np.clip(pa @ Mk, 1e-6, 1.0))
        if mode == "Train_EntGate":
            g = np.clip(1.0 - entropy_norm(pa), 0.0, 1.0)
            return np.argmax(zm + g[:, None] * lp, 1)
        pm = softmax(zm, 1)
        gc = (pm * (pa @ Vk)).sum(1)
        q = pa @ Mk
        q = q / np.clip(q.sum(1, keepdims=True), 1e-12, None)
        g = gc * (0.5 + 0.5 * (1.0 - jsd_norm(pm, q)))
        return np.argmax(zm + g[:, None] * lp, 1)

    for s in SEEDS:
        d_nc = np.load(P3_DIR / f"wos_roberta_s{s}.npz")
        d_ch = np.load(P5_DIR / f"wos_train_chrg_s{s}.npz")
        d_en = np.load(P5_DIR / f"wos_train_entgate_s{s}.npz")
        d_ba = np.load(P5_DIR / f"wos_train_boundedadd_s{s}.npz")
        yt = d_nc["y_test_main"]
        ya = d_nc["y_test_aux"]
        M = d_nc["M_clean"].astype(np.float64)
        V = (M > 0.0).astype(np.float64)

        ys_clean.append(yt)
        p_nc.append(d_nc["te_eps_00_zm"].argmax(1))
        p_ch.append(d_ch["te_eps_00_zf"].argmax(1))
        p_ba.append(d_ba["te_eps_00_zf"].argmax(1))

        pa_ch_e50 = inject_aux_errors_entropy_preserving(d_ch["te_eps_00_za"].astype(np.float64), ya, 0.50, seed=s)
        pa_en_e50 = inject_aux_errors_entropy_preserving(d_en["te_eps_00_za"].astype(np.float64), ya, 0.50, seed=s)
        ys_e50.append(yt)
        ch_e50.append(fuse_eval("Train_CHRG", d_ch["te_eps_00_zm"].astype(np.float64), pa_ch_e50, M, V))
        en_e50.append(fuse_eval("Train_EntGate", d_en["te_eps_00_zm"].astype(np.float64), pa_en_e50, M, V))

        pa_ch = softmax(d_ch["te_eps_00_za"].astype(np.float64), 1)
        pa_en = softmax(d_en["te_eps_00_za"].astype(np.float64), 1)
        zm_ch = d_ch["te_eps_00_zm"].astype(np.float64)
        zm_en = d_en["te_eps_00_zm"].astype(np.float64)
        for draw in range(K_KB_DRAWS):
            for kmode, rate, yl, chl, enl in [
                ("drop", 0.50, ys_d50, ch_d50, en_d50),
                ("wrong_rows", 0.40, ys_w40, ch_w40, en_w40),
                ("permute", 1.0, ys_pm, ch_pm, en_pm),
            ]:
                Mk, Vk = corrupt_knowledge_matrix(M, kmode, rate, seed=s + draw * 100, row_normalize=True)
                yl.append(yt)
                chl.append(fuse_eval("Train_CHRG", zm_ch, pa_ch, Mk, Vk))
                enl.append(fuse_eval("Train_EntGate", zm_en, pa_en, Mk, Vk))

    tests = {
        "clean_CHRG_vs_NoConst": paired_macro_f1_boot_multi(ys_clean, p_ch, p_nc, n_cls, n_boot=2000, seed=42),
        "clean_BndAdd_vs_NoConst": paired_macro_f1_boot_multi(ys_clean, p_ba, p_nc, n_cls, n_boot=2000, seed=43),
        "err50_CHRG_vs_EntGate": paired_macro_f1_boot_multi(ys_e50, ch_e50, en_e50, n_cls, n_boot=2000, seed=44),
        "drop50_CHRG_vs_EntGate": paired_macro_f1_boot_multi(ys_d50, ch_d50, en_d50, n_cls, n_boot=2000, seed=45),
        "wrong40_CHRG_vs_EntGate": paired_macro_f1_boot_multi(ys_w40, ch_w40, en_w40, n_cls, n_boot=2000, seed=46),
        "perm_CHRG_vs_EntGate": paired_macro_f1_boot_multi(ys_pm, ch_pm, en_pm, n_cls, n_boot=2000, seed=47),
    }
    keys = list(tests.keys())
    ph = holm_bonferroni([tests[k]["p_raw"] for k in keys])
    for k, p in zip(keys, ph):
        tests[k]["p_holm"] = round(float(p), 4)
        print(f"  [WOS 2000-boot {k:26s}] {tests[k]}", flush=True)
    return tests


def recompute_table14_ep_cases() -> dict:
    """Recompute exact Phase-4 EP CHRG-Calib gate values for the 4 qualitative test examples in Table 14."""
    print("\n=== [3] Recomputing Table 14 Qualitative Cases under unified Phase-4 EP CHRG-Calib ===", flush=True)
    out = {}

    # GoEmotions seed 42
    _, _, (te_x_goe, _, _), *_ = load_goemotions()
    dg = np.load(P3_DIR / "goemotions_noconst_s42.npz", allow_pickle=True)
    Mg = dg["M_clean"].astype(np.float64)
    Vg = (Mg > 0.0).astype(np.float64)
    scg, clfg = fit_multiclass_gate_custom(
        dg["val_za"], dg["val_zm"], dg["y_val_aux"], dg["y_val_main"], Mg,
        list(range(7)), ["clean", "err30", "drop40", "wrong40"], seed=1042,
    )
    pa_g = softmax(dg["te_eps_00_za"].astype(np.float64), 1)
    pm_g = softmax(dg["te_eps_00_zm"].astype(np.float64), 1)
    fg = extract_multiclass_chrg_features(pm_g, pa_g, Mg, Vg)
    gcal_g = clfg.predict_proba(scg.transform(fg))[:, 1] ** 2
    gent_g = 1.0 - entropy_norm(pa_g)
    lp_g = np.log(np.clip(pa_g @ Mg, 1e-6, 1.0))
    pred_nc_g = dg["te_eps_00_zm"].argmax(1)
    pred_ent_g = (dg["te_eps_00_zm"] + gent_g[:, None] * lp_g).argmax(1)
    pred_cal_g = (dg["te_eps_00_zm"] + gcal_g[:, None] * lp_g).argmax(1)
    for idx, txt in enumerate(te_x_goe):
        if "forhonor" in txt.lower():
            out["goemotions_forhonor"] = {
                "idx": idx, "text": txt, "y_main": int(dg["y_test_main"][idx]),
                "pred_nc": int(pred_nc_g[idx]), "pred_ent": int(pred_ent_g[idx]), "pred_cal_ep": int(pred_cal_g[idx]),
                "g_ent": round(float(gent_g[idx]), 3), "g_cal_ep": round(float(gcal_g[idx]), 3),
                "preserved_gold": bool(pred_cal_g[idx] == dg["y_test_main"][idx]),
            }
            print("  GoE case:", out["goemotions_forhonor"], flush=True)
            break

    # MASSIVE en-US seed 42
    (_, _, _, _), (_, _, _, _), (te_w_en, _, _, _), _, _, _, bio_tags = load_massive_bio("en-US")
    dm = np.load(P3_DIR / "massive_en_us_bio_xlmr_s42.npz", allow_pickle=True)
    Mm = dm["M_clean"].astype(np.float64)
    Vm = (Mm > 0.0).astype(np.float64)
    rm = np.clip(Mm.max(axis=1, keepdims=True), 1e-6, None)
    Mrel = np.clip(Mm / rm, 0.0, 1.0)
    scm, clfm = fit_bio_gate_custom(
        dm["val_za"], dm["val_zbio"], dm["y_val_aux"], dm["y_val_bio"], dm["val_lens"], Mm,
        list(range(6)), ["clean", "err30", "drop40", "wrong40"], seed=1042,
    )
    from bio_causal_engine import _slot_vec_to_bio_vec
    for tag, eps_k, substr in [
        ("massive_will_ferrell", "te_eps_00", "will ferrell"),
        ("massive_christmas", "te_eps_00", "christmas fall on this year"),
        ("massive_thirteen_eps30", "te_eps_30", "play thirteen"),
    ]:
        pa_m = softmax(dm[f"{eps_k}_za"].astype(np.float64), 1)
        zb = dm[f"{eps_k}_zbio"].astype(np.float32)
        lens = dm["test_lens"]
        qs, qe, _ = compute_bio_token_slot_probs(zb, lens)
        feats = BioCHRGCalib._extract_features(pa_m, qs, qe, Mm, Vm)
        B, L, F = feats.shape
        gcal_m = (clfm.predict_proba(scm.transform(feats.reshape(-1, F)))[:, 1] ** 2).reshape(B, L)
        gent_m = 1.0 - entropy_norm(pa_m)
        lp_m = _slot_vec_to_bio_vec(np.log(np.clip(pa_m @ Mrel, 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
        pred_nc_m = zb.argmax(-1)
        pred_ent_m = (zb + gent_m[:, None, None] * lp_m).argmax(-1)
        pred_cal_m = (zb + gcal_m[:, :, None] * lp_m).argmax(-1)

        for idx, ws in enumerate(te_w_en):
            if substr in " ".join(ws).lower():
                L_i = int(lens[idx])
                sp_gold = sorted(extract_bio_spans(dm["y_test_bio"][idx], L_i, bio_tags))
                sp_nc = sorted(extract_bio_spans(pred_nc_m[idx], L_i, bio_tags))
                sp_ent = sorted(extract_bio_spans(pred_ent_m[idx], L_i, bio_tags))
                sp_cal = sorted(extract_bio_spans(pred_cal_m[idx], L_i, bio_tags))
                # Report g_cal on the key entity token(s)
                tok_gs = {ws[t]: round(float(gcal_m[idx, t]), 3) for t in range(L_i)}
                out[tag] = {
                    "idx": idx, "utt": " ".join(ws),
                    "g_ent": round(float(gent_m[idx]), 3),
                    "tok_g_cal_ep": tok_gs,
                    "gold_spans": sp_gold, "nc_spans": sp_nc, "ent_spans": sp_ent, "cal_ep_spans": sp_cal,
                    "exact_gold_match": bool(sp_cal == sp_gold),
                }
                print(f"  {tag}: g_ent={out[tag]['g_ent']} exact_gold={out[tag]['exact_gold_match']} tok_g={tok_gs}", flush=True)
                break
    return out


def regenerate_fig3_k10():
    """Regenerate Figure 3 (fig7_rebuttal_fair_baselines.pdf) with K=10 + P_train Panel C."""
    print("\n=== [4] Regenerating Figure 3 with K=10 + P_train Panel C ===", flush=True)
    d45 = json.loads((P4_DIR / "phase45_final_sync.json").read_text(encoding="utf-8"))
    fb = pd.read_csv(P4_DIR / "phase4_fair_baselines_table.csv")
    ab = pd.read_csv(P5_DIR / "phase55_alternative_bases_k10.csv")

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.0, "axes.titlesize": 9.8,
        "axes.labelsize": 9.0, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "legend.fontsize": 7.4,
    })
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.8), dpi=300)

    # Panel A
    ax = axes[0]
    groups = [
        ("WOS\nErr50(EP)", "wos_46985", "eps00_err50_ep"),
        ("WOS\nWrong40", "wos_46985", "eps00_wrong40"),
        ("GoE\nErr50(EP)", "goemotions", "eps00_err50_ep"),
        ("GoE\nWrong40", "goemotions", "eps00_wrong40"),
    ]
    methods = [
        ("EntGate", "EntGate", "#dc2626"), ("TempScaled_EntGate", "Temp-Ent", "#f97316"),
        ("Calib_EntGate", "Calib-Ent", "#eab308"), ("Matched_ConstGate", "ConstGate", "#94a3b8"),
        ("CHRG_Compat", "CHRG-Compat", "#0ea5e9"), ("CHRG_Calib_LOSO", "CHRG-LOSO", "#2563eb"),
        ("CHRG_Calib", "CHRG-Calib", "#1e3a8a"),
    ]
    x = np.arange(len(groups)); w = 0.115
    for i, (mkey, mlbl, col) in enumerate(methods):
        means, sds = [], []
        for _, ds, reg in groups:
            sub = fb[(fb["dataset"] == ds) & (fb["regime"] == reg) & (fb["method"] == mkey)].iloc[0]
            means.append(float(sub["macro_f1_mean"])); sds.append(float(sub["macro_f1_sd"]))
        ax.bar(x + (i - 3.0) * w, means, w, yerr=sds, capsize=1.5, error_kw={"lw": 0.7},
               label=mlbl, color=col, edgecolor="#111111", linewidth=0.45)
    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel("Macro-F1 (%) [3-Seed Mean ± SD]"); ax.set_ylim(0, 86)
    ax.set_title("A. Fair Calibrated & LOSO Baselines", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)

    # Panel B
    ax = axes[1]
    ext = d45["external_table11_k10"]
    q_groups = [
        ("GoE Qwen\nClean", "goemotions_qwen", "eps00_real"),
        ("GoE Qwen\nWrong40", "goemotions_qwen", "eps00_wrong40"),
        ("WOS Qwen\nClean", "wos_qwen", "eps00_real"),
        ("WOS Qwen\nWrong40", "wos_qwen", "eps00_wrong40"),
    ]
    q_methods = [
        ("NoConst", "NoConst", "#cbd5e1"), ("EntGate", "EntGate", "#dc2626"),
        ("TempScaled_EntGate", "Temp-Ent", "#f97316"), ("CHRG_Compat", "CHRG-Compat", "#0ea5e9"),
        ("CHRG_Calib_Transfer", "CHRG-Transfer", "#2563eb"), ("CHRG_Calib_Refit", "CHRG-Refit", "#1e3a8a"),
    ]
    x = np.arange(len(q_groups)); w = 0.13
    for i, (mkey, mlbl, col) in enumerate(q_methods):
        means = [ext[gk]["macro_f1"][reg][mkey]["mean"] for _, gk, reg in q_groups]
        sds = [ext[gk]["macro_f1"][reg][mkey]["sd"] for _, gk, reg in q_groups]
        ax.bar(x + (i - 2.5) * w, means, w, yerr=sds, capsize=1.5, error_kw={"lw": 0.7},
               label=mlbl, color=col, edgecolor="#111111", linewidth=0.45)
    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in q_groups])
    ax.set_ylabel("Macro-F1 (%) [Zero-Shot LLM]"); ax.set_ylim(0, 86)
    ax.set_title("B. Zero-Shot Qwen2.5-3B: Transfer vs. Refit", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)

    # Panel C (NEW: K=10 + exact P_train!)
    ax = axes[2]
    c_groups = [
        ("Smooth\nDrop50", "Smoothed_LogBarrier", "drop50"),
        ("Smooth\nWrong40", "Smoothed_LogBarrier", "wrong40"),
        ("DebiasLLR\nDrop50", "Debiased_LLR", "drop50"),
        ("ProbMix\nWrong40", "ProbMix_MoE", "wrong40"),
    ]
    c_methods = [("Fix", "Fix", "#dc2626"), ("EntGate", "EntGate", "#f97316"), ("CHRG_Compat", "CHRG-Compat", "#2563eb")]
    x = np.arange(len(c_groups)); w = 0.24
    for i, (mkey, mlbl, col) in enumerate(c_methods):
        means, sds = [], []
        for _, base, reg in c_groups:
            sub = ab[(ab["dataset"] == "goemotions") & (ab["base"] == base) & (ab["regime"] == reg) & (ab["method"] == mkey)].iloc[0]
            means.append(float(sub["macro_f1_mean"])); sds.append(float(sub["macro_f1_sd"]))
        ax.bar(x + (i - 1) * w, means, w, yerr=sds, capsize=2.0, error_kw={"lw": 0.8},
               label=mlbl, color=col, edgecolor="#111111", linewidth=0.45)
    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in c_groups])
    ax.set_ylabel("GoEmotions Macro-F1 (%) [K=10]"); ax.set_ylim(0, 60)
    ax.set_title("C. Alternative Constraint Bases (K=10)", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)

    fig.tight_layout()
    fig_dir = P5_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    png_p = fig_dir / "fig7_rebuttal_fair_baselines_k10.png"
    pdf_p = fig_dir / "fig7_rebuttal_fair_baselines_k10.pdf"
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_p, bbox_inches="tight")
    plt.close(fig)
    Image.open(png_p).convert("L").save(fig_dir / "fig7_rebuttal_fair_baselines_k10_grayscale.png")
    shutil.copy2(pdf_p, MS_FIG_DIR / "fig7_rebuttal_fair_baselines.pdf")
    print(f"  Synced Figure 3 -> {MS_FIG_DIR / 'fig7_rebuttal_fair_baselines.pdf'}", flush=True)


def main():
    res = {
        "table9_alt_bases_k10_ptrain": recompute_table9_k10_ptrain(),
        "wos_e2e_boot_2000": recompute_wos_e2e_boot_2000(),
        "table14_ep_cases": recompute_table14_ep_cases(),
    }
    regenerate_fig3_k10()
    dst = P5_DIR / "phase55_cpu_refinements.json"
    dst.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== PHASE 5.5 CPU REFINEMENTS COMPLETE -> {dst} ===", flush=True)


if __name__ == "__main__":
    main()
