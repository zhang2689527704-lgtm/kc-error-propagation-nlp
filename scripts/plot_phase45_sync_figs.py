"""
Phase 4.5 — Regenerate & Synchronize Figures 3, 4, 5, and 6 (Color + Grayscale)
with 100% alignment to unified K=10 / Err50(EP) / Train-CHRG-TokOnly tables.
"""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"E:\Desktop\kc_error_propagation_nlp")
P3_DIR = ROOT / "results" / "phase3"
P4_DIR = ROOT / "results" / "phase4"
OUT_DIR = P4_DIR / "figures"
MS_DIR = ROOT / "manuscript" / "figures"
IEEE_DIR = ROOT / "manuscript_ieee" / "figures"

d45 = json.loads((P4_DIR / "phase45_final_sync.json").read_text(encoding="utf-8"))
fb = pd.read_csv(P4_DIR / "phase4_fair_baselines_table.csv")
ab = pd.read_csv(P4_DIR / "phase4_alternative_bases_table.csv")
tt = pd.read_csv(P4_DIR / "phase4_traintime_full_table.csv")
rp = pd.read_csv(P3_DIR / "phase3_reliability_paradox.csv")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.2,
})


def save_both(fig, stem: str, ms_name: str | None = None, ieee_name: str | None = None):
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    if ms_name is not None and MS_DIR.exists():
        shutil.copy2(OUT_DIR / f"{stem}.pdf", MS_DIR / ms_name)
    if ieee_name is not None and IEEE_DIR.exists():
        shutil.copy2(OUT_DIR / f"{stem}.pdf", IEEE_DIR / ieee_name)
    plt.close(fig)


# ============================================================================
# Figure 3 (manuscript): Fair Baselines, Qwen Transfer vs Refit, Alt Bases (+ SD error bars!)
# ============================================================================
def plot_fig3_fair_baselines():
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.95), dpi=300)

    # Panel A: Fair Calibrated & LOSO Baselines with 3-seed SD error bars
    ax = axes[0]
    groups = [
        ("WOS\nErr50", "wos_46985", "eps00_err50_ep"),
        ("WOS\nWr40", "wos_46985", "eps00_wrong40"),
        ("GoE\nErr50", "goemotions", "eps00_err50_ep"),
        ("GoE\nWr40", "goemotions", "eps00_wrong40"),
    ]
    methods = [
        ("EntGate", "EntGate", "#dc2626"),
        ("TempScaled_EntGate", "Temp-Ent", "#f97316"),
        ("Calib_EntGate", "CalEnt", "#eab308"),
        ("Matched_ConstGate", "ConstGate", "#94a3b8"),
        ("CHRG_Compat", "CHRG-Compat", "#0ea5e9"),
        ("CHRG_Calib_LOSO", "CHRG-LOSO", "#2563eb"),
        ("CHRG_Calib", "CHRG-Calib", "#1e3a8a"),
    ]
    x = np.arange(len(groups))
    w = 0.115
    for i, (mkey, mlbl, col) in enumerate(methods):
        means, sds = [], []
        for _, ds, reg in groups:
            sub = fb[(fb["dataset"] == ds) & (fb["regime"] == reg) & (fb["method"] == mkey)]
            means.append(float(sub.iloc[0]["macro_f1_mean"]))
            sds.append(float(sub.iloc[0]["macro_f1_sd"]))
        off = (i - (len(methods) - 1) / 2.0) * w
        ax.bar(x + off, means, w, yerr=sds, capsize=1.5, error_kw={"lw": 0.7},
               label=mlbl, color=col, edgecolor="#111111", linewidth=0.45)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel("Macro-F1 (%) [Mean ± SD]")
    ax.set_ylim(0, 86)
    ax.set_title("A. Calibrated & LOSO Baselines", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.48, -0.22), frameon=False, fontsize=6.8, columnspacing=0.6)

    # Panel B: Zero-Shot Qwen2.5-3B Transfer vs Refit (exact K=10 Wrong40 + SD!)
    ax = axes[1]
    ext = d45["external_table11_k10"]
    q_groups = [
        ("GoE\nClean", "goemotions_qwen", "eps00_real"),
        ("GoE\nWr40", "goemotions_qwen", "eps00_wrong40"),
        ("WOS\nClean", "wos_qwen", "eps00_real"),
        ("WOS\nWr40", "wos_qwen", "eps00_wrong40"),
    ]
    q_methods = [
        ("NoConst", "NoConst", "#cbd5e1"),
        ("EntGate", "EntGate", "#dc2626"),
        ("TempScaled_EntGate", "Temp-Ent", "#f97316"),
        ("CHRG_Compat", "CHRG-Compat", "#0ea5e9"),
        ("CHRG_Calib_Transfer", "CHRG-Transfer", "#2563eb"),
        ("CHRG_Calib_Refit", "CHRG-Calib (Refit)", "#1e3a8a"),
    ]
    x = np.arange(len(q_groups))
    w = 0.13
    for i, (mkey, mlbl, col) in enumerate(q_methods):
        means = [ext[gk]["macro_f1"][reg][mkey]["mean"] for _, gk, reg in q_groups]
        sds = [ext[gk]["macro_f1"][reg][mkey]["sd"] for _, gk, reg in q_groups]
        off = (i - (len(q_methods) - 1) / 2.0) * w
        ax.bar(x + off, means, w, yerr=sds, capsize=1.5, error_kw={"lw": 0.7},
               label=mlbl, color=col, edgecolor="#111111", linewidth=0.45)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in q_groups])
    ax.set_ylabel("Macro-F1 (%) [0-Shot LLM]")
    ax.set_ylim(0, 86)
    ax.set_title("B. Zero-Shot Qwen2.5-3B: Transfer vs. Refit", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, fontsize=6.8, columnspacing=0.6)

    # Panel C: Alternative Constraint Bases on GoEmotions (+ SD error bars!)
    ax = axes[2]
    c_groups = [
        ("Smooth\nDrop50", "Smoothed_LogBarrier", "drop50"),
        ("Smooth\nWrong40", "Smoothed_LogBarrier", "wrong40"),
        ("DebiasLLR\nDrop50", "Debiased_LLR", "drop50"),
        ("ProbMix\nWrong40", "ProbMix_MoE", "wrong40"),
    ]
    c_methods = [
        ("Fix", "Fix", "#dc2626"),
        ("EntGate", "EntGate", "#f97316"),
        ("CHRG_Compat", "CHRG-Compat", "#2563eb"),
    ]
    x = np.arange(len(c_groups))
    w = 0.24
    for i, (mkey, mlbl, col) in enumerate(c_methods):
        means, sds = [], []
        for _, base, reg in c_groups:
            sub = ab[(ab["dataset"] == "goemotions") & (ab["base"] == base) & (ab["regime"] == reg) & (ab["method"] == mkey)]
            means.append(float(sub.iloc[0]["macro_f1_mean"]))
            sds.append(float(sub.iloc[0]["macro_f1_sd"]))
        off = (i - 1) * w
        ax.bar(x + off, means, w, yerr=sds, capsize=2.0, error_kw={"lw": 0.8},
               label=mlbl, color=col, edgecolor="#111111", linewidth=0.45)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in c_groups])
    ax.set_ylabel("GoEmotions Macro-F1 (%)")
    ax.set_ylim(0, 60)
    ax.set_title("C. Alternative Constraint Bases", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, fontsize=7.0, columnspacing=0.6)

    fig.tight_layout(w_pad=1.6)
    save_both(fig, "fig4_fair_baselines", "fig7_rebuttal_fair_baselines.pdf", "fig4_fair_baselines.pdf")


# ============================================================================
# Figure 4 (manuscript): High-Confidence Flip-AUROC Paradox (unified 0.65, Near-Strict Tree)
# ============================================================================
def plot_fig4_paradox():
    sub = rp[rp["eps_pct"] == 0].set_index("dataset")
    ds_order = [
        ("wos_46985", "WOS-46985\n(Near-Strict Tree)"),
        ("goemotions", "GoEmotions\n(Noisy Hier.)"),
        ("massive_en_bio", "MASSIVE en-US\n(BIO Bipartite)"),
        ("massive_ru_bio", "MASSIVE ru-RU\n(BIO Bipartite)"),
    ]
    aux_acc_auc = [float(sub.loc[k, "auroc_aux_ent"]) for k, _ in ds_order]
    ent_flip = [float(sub.loc[k, "auroc_flip_ent"]) for k, _ in ds_order]
    cmp_flip = [float(sub.loc[k, "auroc_flip_cmp"]) for k, _ in ds_order]
    # Exact unified EP Flip-AUROC matching Table 8 (Full CHRG-Calib) identically!
    cal_flip = [
        float(d45[k]["table8_ablation_unified"]["Full CHRG-Calib"]["FlipAUC"])
        for k, _ in ds_order
    ]
    hc80 = [float(sub.loc[k, "hc80"]) for k, _ in ds_order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 2.95), gridspec_kw={"width_ratios": [1.80, 1.0]}, dpi=300)

    x = np.arange(len(ds_order))
    w = 0.19
    bars_spec = [
        (aux_acc_auc, "EntGate → Aux Accuracy", "#93c5fd"),
        (ent_flip, "EntGate → Override Flip", "#dc2626"),
        (cmp_flip, "CHRG-Compat/TokCompat → Flip", "#16a34a"),
        (cal_flip, "CHRG-Calib → Override Flip", "#1d4ed8"),
    ]
    for i, (vals, lbl, col) in enumerate(bars_spec):
        off = (i - 1.5) * w
        bars = ax1.bar(x + off, vals, w, label=lbl, color=col, edgecolor="#111111", linewidth=0.55)
        for b, v in zip(bars, vals):
            cx = b.get_x() + b.get_width() / 2.0
            if i in (1, 2) or (i == 3 and v < 0.50):
                # Place cleanly inside top of dark bar in crisp white — zero dashed-line strike and zero collision!
                ax1.text(cx, v - 0.025, f"{v:.2f}",
                         ha="center", va="top", fontsize=6.4, fontweight="bold", color="#ffffff", zorder=5)
            else:
                ax1.text(cx, v + 0.018, f"{v:.2f}",
                         ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#111111", zorder=5)

    ax1.axhline(0.50, color="#334155", ls="--", lw=1.1, zorder=2)
    ax1.text(3.48, 1.05, "Dashed: Chance (0.50)", ha="right", va="top", fontsize=7.0, style="italic", color="#334155")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in ds_order])
    ax1.set_ylabel("AUROC")
    ax1.set_ylim(0.0, 1.09)
    ax1.set_title("A. High-Confidence Flip-AUROC Paradox", fontweight="bold")
    ax1.grid(axis="y", ls=":", alpha=0.4)
    ax1.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, fontsize=7.0)

    # Panel B
    x2 = np.arange(len(ds_order))
    short_lbls = ["WOS-\n46985", "GoE", "MAS.\nen-US", "MAS.\nru-RU"]
    bars2 = ax2.bar(x2, hc80, width=0.52, color="#f97316", edgecolor="#111111", linewidth=0.6)
    for b, v in zip(bars2, hc80):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(short_lbls)
    ax2.set_ylabel(r"Aux Errors $\max\,p_{\mathrm{aux}} \geq 0.80$ (%)")
    ax2.set_ylim(0, 56)
    ax2.set_title("B. Confident Aux Errors (ε = 0%)", fontweight="bold")
    ax2.grid(axis="y", ls=":", alpha=0.4)

    fig.tight_layout(w_pad=1.6)
    save_both(fig, "fig3_flip_auroc_paradox", "fig3_flip_auroc_paradox.pdf", "fig3_flip_auroc_paradox.pdf")


# ============================================================================
# Figure 5 (manuscript Appendix B): K=10 KB Degradation Asymmetry Curves
# ============================================================================
def plot_fig5_kb_asymmetry():
    fig, axes = plt.subplots(1, 4, figsize=(8.8, 2.55), dpi=300)
    ds_list = [
        ("wos_46985", "WOS-46985\n(Near-Strict, 7→134)"),
        ("goemotions", "GoEmotions\n(Noisy Tree, 7→28)"),
        ("massive_en_bio", "MASSIVE en-US\n(BIO, 60↔55)"),
        ("massive_ru_bio", "MASSIVE ru-RU\n(BIO, 60↔54)"),
    ]
    rates = [0, 10, 20, 30, 40, 50, 60]
    curves_spec = [
        ("drop", "LogBarrier_Fix", "LogBarrier (Missing)", "#dc2626", "-", "o"),
        ("drop", "EntGate", "EntGate (Missing)", "#f97316", "--", "s"),
        ("drop", "CHRG_Calib", "CHRG-Calib (Missing)", "#1d4ed8", "-", "^"),
        ("noise", "LogBarrier_Fix", "LogBarrier (Spurious)", "#16a34a", ":", "x"),
        ("noise", "CHRG_Calib", "CHRG-Calib (Spurious)", "#0ea5e9", "-.", "d"),
    ]
    for idx, (ax, (ds, title)) in enumerate(zip(axes, ds_list)):
        kc = d45[ds]["fig5_kb_curves_k10"]
        for mode, mkey, lbl, col, ls, mk in curves_spec:
            ys = [kc[mode][str(r)][mkey]["mean"] for r in rates]
            ax.plot(rates, ys, color=col, linestyle=ls, marker=mk, markersize=3.8, lw=1.5, label=lbl)
        ax.axhline(0.0, color="#334155", ls=":", lw=0.8)
        ax.set_title(title, fontweight="bold", fontsize=8.0, pad=5)
        ax.set_xlabel("KB Degradation (%)")
        ax.set_xticks([0, 20, 40, 60])
        ax.grid(ls=":", alpha=0.4)
        if idx == 0:
            ax.set_ylabel("ΔF1 vs. NoConst (pp)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=5, frameon=False, fontsize=7.3, columnspacing=0.8)
    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=0.8)
    save_both(fig, "fig2_kb_asymmetry_curves", "fig2_kb_asymmetry_curves.pdf", "fig2_kb_asymmetry_curves.pdf")


# ============================================================================
# Figure 6 (manuscript Appendix E): Synchronized External Priors & BIO E2E (incl. TokOnly!)
# ============================================================================
def plot_fig6_external_and_bio():
    ext = d45["external_table11_k10"]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 3.85), dpi=300)

    ext_methods = [
        ("NoConst", "NoConst", "#cbd5e1"),
        ("EntGate", "EntGate", "#dc2626"),
        ("TempScaled_EntGate", "Temp-Ent", "#f97316"),
        ("CHRG_Compat", "CHRG-Compat", "#0ea5e9"),
        ("CHRG_Calib_Transfer", "CHRG-Transfer", "#1d4ed8"),
    ]

    for ax, ds_lbl, p_deb, p_qwen, ymax in [
        (axes[0], "A. GoEmotions: DeBERTa-L & Qwen2.5-3B", "goemotions_deberta", "goemotions_qwen", 60),
        (axes[1], "B. WOS-46985: DeBERTa-L & Qwen2.5-3B", "wos_deberta", "wos_qwen", 86),
    ]:
        grps = [
            ("DeB-L\nClean", p_deb, "eps00_real"),
            ("DeB-L\nWr40(K10)", p_deb, "eps00_wrong40"),
            ("Qwen3B\nClean", p_qwen, "eps00_real"),
            ("Qwen3B\nWr40(K10)", p_qwen, "eps00_wrong40"),
        ]
        x = np.arange(len(grps))
        w = 0.15
        for i, (mkey, mlbl, col) in enumerate(ext_methods):
            means = [ext[pk]["macro_f1"][reg][mkey]["mean"] for _, pk, reg in grps]
            sds = [ext[pk]["macro_f1"][reg][mkey]["sd"] for _, pk, reg in grps]
            off = (i - 2.0) * w
            ax.bar(x + off, means, w, yerr=sds, capsize=1.5, error_kw={"lw": 0.7},
                   label=mlbl, color=col, edgecolor="#111111", linewidth=0.45)
        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in grps])
        ax.set_ylabel("Macro-F1 (%) [Mean ± SD]")
        ax.set_ylim(0, ymax)
        ax.set_title(ds_lbl, fontweight="bold")
        ax.grid(axis="y", ls=":", alpha=0.45)

    # Panel C: Complete MASSIVE en-US BIO End-to-End (incl. Train-CHRG-TokOnly & Err50(EP)!)
    ax = axes[2]
    bio_tt = tt[tt["dataset"] == "massive_en_bio"].set_index("mode")
    regs = [
        ("Clean", "eps00"),
        ("ε=30%", "eps30"),
        ("Err50\n(EP)", "err50_ep"),
        ("Drop50", "drop50"),
        ("Perm", "perm"),
    ]
    bio_models = [
        ("NoConst", "NoConst", "#cbd5e1"),
        ("Train_SemanticLoss", "SemLoss", "#94a3b8"),
        ("Train_BoundedAdd", "BoundedAdd", "#f59e0b"),
        ("Train_EntGate", "EntGate", "#dc2626"),
        ("Train_CHRG_TokOnly", "CHRG-TokOnly", "#16a34a"),
        ("Train_CHRG", "Train-CHRG", "#1d4ed8"),
    ]
    x = np.arange(len(regs))
    w = 0.135
    for i, (mkey, mlbl, col) in enumerate(bio_models):
        means = [float(bio_tt.loc[mkey, f"{rc}_mean"]) for _, rc in regs]
        sds = [float(bio_tt.loc[mkey, f"{rc}_sd"]) for _, rc in regs]
        off = (i - (len(bio_models) - 1) / 2.0) * w
        ax.bar(x + off, means, w, yerr=sds, capsize=1.4, error_kw={"lw": 0.7},
               label=mlbl, color=col, edgecolor="#111111", linewidth=0.45)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in regs])
    ax.set_ylabel("MASSIVE en-US Entity-F1 (%)")
    ax.set_ylim(30, 81)
    ax.set_title("C. MASSIVE BIO End-to-End (Incl. TokOnly)", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)

    h_ab, l_ab = axes[0].get_legend_handles_labels()
    h_c, l_c = axes[2].get_legend_handles_labels()
    fig.subplots_adjust(left=0.045, right=0.99, top=0.90, bottom=0.24, wspace=0.23)
    fig.legend(h_ab, l_ab, loc="lower center", bbox_to_anchor=(0.35, 0.01), ncol=5, frameon=False, fontsize=7.6)
    fig.legend(h_c, l_c, loc="lower center", bbox_to_anchor=(0.84, 0.00), ncol=3, frameon=False, fontsize=7.4)
    save_both(fig, "fig6_hetero_llm_and_massive_traintime", "fig6_hetero_llm_and_massive_traintime.pdf")


def main():
    plot_fig3_fair_baselines()
    plot_fig4_paradox()
    plot_fig5_kb_asymmetry()
    plot_fig6_external_and_bio()
    print("Regenerated & synced Figures 3, 4, 5, 6 cleanly!")


if __name__ == "__main__":
    main()
