"""
Phase 3 — Publication-Grade Figures (300 DPI Color + Print-Safe Grayscale Counterparts)
Reads tidy CSV/JSON source data from `results/phase3/` and outputs to `results/phase3/figures/`:
  1. fig1_2d_phase_boundary_contours.png / .pdf / _gray.png
     2D Contour/Heatmap (Input Noise eps x Aux Error Rate) across WOS-46985, GoEmotions,
     MASSIVE EN BIO, MASSIVE RU BIO comparing LogBarrier_Fix vs EntGate vs CHRG_Calib
     with explicit Delta-F1 = 0 Help->Hurt zero-contour boundary!
  2. fig2_kb_asymmetry_curves.png / .pdf / _gray.png
     Missing-Edge (drop) vs Spurious-Noise (noise) KB Degradation across all 4 benchmarks.
  3. fig3_flip_auroc_paradox.png / .pdf / _gray.png
     AUROC(Aux Correctness) vs AUROC(Helpful vs Harmful Flip) + High-Confidence Error Rates.
  4. fig4_train_vs_inference_chrg.png / .pdf / _gray.png
     GoEmotions 3-Seed Training-Time Constrained Baselines vs Inference-Time CHRG_Calib.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P3_DIR = ROOT / "results" / "phase3"
FIG_DIR = P3_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

DS_LABELS = {
    "wos_46985": "WOS-46985 (Strict Tree, 7→134)",
    "goemotions": "GoEmotions (Organic Noisy, 7→28)",
    "massive_en_bio": "MASSIVE en-US (BIO Bipartite, 60↔55)",
    "massive_ru_bio": "MASSIVE ru-RU (BIO Bipartite, 60↔54)",
}


def save_both(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig1_2d_phase_boundaries(df_aux: pd.DataFrame, grayscale: bool = False):
    datasets = [d for d in ["wos_46985", "goemotions", "massive_en_bio", "massive_ru_bio"] if d in df_aux["dataset"].unique()]
    methods = [("LogBarrier_Fix", "Log-Barrier (Fixed)"), ("EntGate", "Entropy Gate"), ("CHRG_Calib", "CHRG-Calib (Ours)")]
    fig, axes = plt.subplots(len(datasets), 3, figsize=(13.5, 3.2 * len(datasets)), sharex=True, sharey=True)
    if len(datasets) == 1:
        axes = axes[None, :]

    cmap = "Greys_r" if grayscale else "RdBu"
    eps_vals = sorted(df_aux["eps_pct"].unique())
    err_vals = sorted(df_aux["aux_err_pct"].unique())
    X, Y = np.meshgrid(err_vals, eps_vals)

    # Symmetric colorbar range per row for fair visual comparison across methods
    for r, ds in enumerate(datasets):
        sub_ds = df_aux[(df_aux["dataset"] == ds) & (df_aux["method"].isin([m[0] for m in methods]))]
        vmax = max(5.0, float(np.percentile(np.abs(sub_ds["delta_vs_noconst"].values), 98)))
        vmax = min(vmax, 35.0)
        for c, (m_key, m_title) in enumerate(methods):
            ax = axes[r, c]
            piv = df_aux[(df_aux["dataset"] == ds) & (df_aux["method"] == m_key)].pivot(
                index="eps_pct", columns="aux_err_pct", values="delta_vs_noconst"
            ).reindex(index=eps_vals, columns=err_vals)
            Z = piv.values.astype(np.float64)

            im = ax.contourf(X, Y, Z, levels=np.linspace(-vmax, vmax, 21), cmap=cmap, extend="both")
            # Explicit Help -> Hurt zero-contour line!
            if np.nanmin(Z) < 0.0 < np.nanmax(Z):
                cs0 = ax.contour(X, Y, Z, levels=[0.0], colors=["black"], linewidths=2.2, linestyles=["--"])
                ax.clabel(cs0, fmt="Δ=0", inline=True, fontsize=8.5, colors=["black"])
            # Annotate interior corner values cleanly away from axis borders
            for ei, y_pos in [(0, 2.8), (len(eps_vals) - 1, 27.2)]:
                for ri, x_pos in [(0, 6.5), (4, 22.0), (8, 50.0), (len(err_vals) - 1, 91.5)]:
                    val = Z[ei, ri]
                    txt_col = "white" if abs(val) > 0.55 * vmax and not grayscale else "black"
                    ax.text(x_pos, y_pos, f"{val:+.1f}", ha="center", va="center", fontsize=7.5,
                            color=txt_col, fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", alpha=0.72, edgecolor="none") if grayscale else None)
            if r == 0:
                ax.set_title(m_title, fontweight="bold", pad=8)
            if c == 0:
                ax.set_ylabel(f"{DS_LABELS[ds]}\nInput Noise ε (%)", fontsize=8.8)
            if r == len(datasets) - 1:
                ax.set_xlabel("Controlled Auxiliary Error Rate (%)")
            ax.set_yticks(eps_vals)
            ax.set_xticks([0, 10, 20, 30, 50, 75, 100])
        cbar = fig.colorbar(im, ax=axes[r, :], fraction=0.018, pad=0.02)
        cbar.set_label("ΔF1 vs NoConst (pp)", fontsize=8.5)

    fig.suptitle("2D Causal Phase Boundaries (Input Noise ε × Auxiliary Error Rate): ΔF1 = 0 Marks the Help→Hurt Boundary",
                 fontsize=12, fontweight="bold", y=1.01)
    save_both(fig, "fig1_2d_phase_boundary_contours_gray" if grayscale else "fig1_2d_phase_boundary_contours")


def plot_fig2_kb_asymmetry(df_kb: pd.DataFrame, grayscale: bool = False):
    datasets = [d for d in ["wos_46985", "goemotions", "massive_en_bio", "massive_ru_bio"] if d in df_kb["dataset"].unique()]
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 3.8), sharey=False)
    if len(datasets) == 1:
        axes = [axes]

    styles_color = {
        ("drop", "LogBarrier_Fix"): ("#d62728", "-", "o", "LogBarrier (Missing Edges)"),
        ("drop", "EntGate"): ("#ff7f0e", "--", "s", "EntGate (Missing Edges)"),
        ("drop", "CHRG_Calib"): ("#1f77b4", "-", "^", "CHRG-Calib (Missing Edges)"),
        ("noise", "LogBarrier_Fix"): ("#2ca02c", ":", "D", "LogBarrier (Spurious Noise)"),
        ("noise", "CHRG_Calib"): ("#17becf", "-.", "v", "CHRG-Calib (Spurious Noise)"),
    }
    styles_gray = {
        ("drop", "LogBarrier_Fix"): ("#111111", "-", "o", "LogBarrier (Missing Edges)"),
        ("drop", "EntGate"): ("#555555", "--", "s", "EntGate (Missing Edges)"),
        ("drop", "CHRG_Calib"): ("#000000", "-", "^", "CHRG-Calib (Missing Edges)"),
        ("noise", "LogBarrier_Fix"): ("#777777", ":", "D", "LogBarrier (Spurious Noise)"),
        ("noise", "CHRG_Calib"): ("#999999", "-.", "v", "CHRG-Calib (Spurious Noise)"),
    }
    styles = styles_gray if grayscale else styles_color

    sub0 = df_kb[df_kb["eps_pct"] == 0]
    for ax, ds in zip(axes, datasets):
        sdf = sub0[sub0["dataset"] == ds]
        ax.axhline(0.0, color="gray", lw=1.0, ls=":")
        for (mode, meth), (col, ls, mk, lbl) in styles.items():
            part = sdf[(sdf["kb_mode"] == mode) & (sdf["method"] == meth)].sort_values("kb_rate_pct")
            if len(part) == 0:
                continue
            mfc = "white" if (grayscale and meth == "CHRG_Calib") else col
            ax.plot(part["kb_rate_pct"], part["delta_vs_noconst"], color=col, ls=ls, marker=mk,
                    markersize=5.5, markerfacecolor=mfc, lw=1.8, label=lbl)
        ax.set_title(DS_LABELS[ds], fontsize=9.8, fontweight="bold")
        ax.set_xlabel("KB Degradation Rate (%)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("ΔF1 vs. Unconstrained NoConst (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, frameon=False)
    fig.tight_layout()
    save_both(fig, "fig2_kb_asymmetry_curves_gray" if grayscale else "fig2_kb_asymmetry_curves")


def plot_fig3_flip_auroc_paradox(df_rel: pd.DataFrame, grayscale: bool = False):
    sub = df_rel[df_rel["eps_pct"] == 0].copy()
    datasets = [d for d in ["wos_46985", "goemotions", "massive_en_bio", "massive_ru_bio"] if d in sub["dataset"].values]
    x = np.arange(len(datasets))
    w = 0.25

    aux_ent = [float(sub[sub["dataset"] == d]["auroc_aux_ent"].values[0]) for d in datasets]
    flip_ent = [float(sub[sub["dataset"] == d]["auroc_flip_ent"].values[0]) for d in datasets]
    flip_cmp = [float(sub[sub["dataset"] == d]["auroc_flip_cmp"].values[0]) for d in datasets]
    flip_cal = [float(sub[sub["dataset"] == d]["auroc_flip_cal"].values[0]) for d in datasets]
    hc80 = [float(sub[sub["dataset"] == d]["hc80"].values[0]) for d in datasets]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.2), gridspec_kw={"width_ratios": [1.7, 1.0]})

    if grayscale:
        c1, c2, c3, c4 = "#d9d9d9", "#ffffff", "#777777", "#111111"
        h1, h2, h3, h4 = "", "///", "...", ""
    else:
        c1, c2, c3, c4 = "#aec7e8", "#d62728", "#2ca02c", "#1f77b4"
        h1 = h2 = h3 = h4 = ""

    w4 = 0.19
    b1 = ax1.bar(x - 1.5 * w4, aux_ent, w4, color=c1, edgecolor="black", hatch=h1, label="EntGate → Aux Accuracy")
    b2 = ax1.bar(x - 0.5 * w4, flip_ent, w4, color=c2, edgecolor="black", hatch=h2, label="EntGate → Helpful vs. Harmful Flip")
    b3 = ax1.bar(x + 0.5 * w4, flip_cmp, w4, color=c3, edgecolor="black", hatch=h3, label="CHRG-Compat → Helpful vs. Harmful Flip")
    b4 = ax1.bar(x + 1.5 * w4, flip_cal, w4, color=c4, edgecolor="black", hatch=h4, label="CHRG-Calib → Helpful vs. Harmful Flip")
    ax1.axhline(0.50, color="black", ls="--", lw=1.0, alpha=0.7)
    ax1.text(0.50, 0.512, "Random (0.50)", fontsize=8.0, ha="center",
             bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.85, edgecolor="none"))
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            v = bar.get_height()
            if not np.isnan(v):
                ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["WOS-46985\n(Strict Tree)", "GoEmotions\n(Noisy Hier.)", "MASSIVE en-US\n(BIO Bipartite)", "MASSIVE ru-RU\n(BIO Bipartite)"], fontsize=8.8)
    ax1.set_ylim(0.28, 1.05)
    ax1.set_ylabel("AUROC")
    ax1.set_title("A. High-Confidence Flip-AUROC Paradox", fontweight="bold", pad=34)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False, fontsize=8.3)
    ax1.grid(axis="y", alpha=0.25)

    col_hc = "#444444" if grayscale else "#ff7f0e"
    bh = ax2.bar(x, hc80, 0.52, color=col_hc, edgecolor="black")
    for bar in bh:
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["WOS\n46985", "GoEmo-\ntions", "MASSIVE\nen-US", "MASSIVE\nru-RU"], fontsize=8.8)
    ax2.set_ylim(0, max(hc80) + 15)
    ax2.set_ylabel("Aux Errors with max p_aux ≥ 0.80 (%)")
    ax2.set_title("B. Confident Aux Errors (ε = 0%)", fontweight="bold", pad=34)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    save_both(fig, "fig3_flip_auroc_paradox_gray" if grayscale else "fig3_flip_auroc_paradox")


def plot_fig4_train_vs_inference(master: dict, grayscale: bool = False):
    tt = master.get("goemotions_training_time_comparison", [])
    ge_kr = master.get("goemotions", {}).get("key_regimes", {})
    if not tt or not ge_kr:
        return

    # Add Post-Hoc CHRG_Calib row from goemotions key_regimes
    regimes = [
        ("Clean (ε=0%)", "eps_00", "eps00_real"),
        ("Noisy (ε=30%)", "eps_30", "eps30_real"),
        ("Aux Err 50%", "eps00_err_50", "eps00_err50"),
        ("KB Drop 50%", "eps00_drop_50", "eps00_drop50"),
        ("KB Wrong 40%", "eps00_wrong_rows_40", "eps00_wrong40"),
        ("KB Permuted", "eps00_permuted_M", "eps00_perm"),
    ]
    model_rows = []
    for r in tt:
        means = [r[f"{k_tt}_mean"] for _, k_tt, _ in regimes]
        sds = [r[f"{k_tt}_sd"] for _, k_tt, _ in regimes]
        model_rows.append((r["mode"], means, sds))
    # Append inference-time CHRG_Calib on NoConst
    cal_means = [ge_kr[k_kr]["CHRG_Calib"]["mean"] for _, _, k_kr in regimes]
    cal_sds = [ge_kr[k_kr]["CHRG_Calib"]["sd"] for _, _, k_kr in regimes]
    model_rows.append(("PostHoc_CHRG_Calib", cal_means, cal_sds))

    fig, ax = plt.subplots(figsize=(11.5, 4.5))
    x = np.arange(len(regimes))
    n_m = len(model_rows)
    bw = 0.80 / n_m

    colors = (
        ["#eeeeee", "#cccccc", "#aaaaaa", "#888888", "#555555", "#222222", "#000000"]
        if grayscale else
        ["#7f7f7f", "#9467bd", "#8c564b", "#ff7f0e", "#d62728", "#2ca02c", "#1f77b4"]
    )
    hatches = ["", "//", "\\\\", "xx", "..", "--", ""] if grayscale else [""] * n_m

    for i, (name, ms, sds) in enumerate(model_rows):
        offs = x - 0.40 + (i + 0.5) * bw
        ax.bar(offs, ms, bw, yerr=sds, capsize=2.2, color=colors[i], edgecolor="black", hatch=hatches[i], label=name, alpha=0.92)

    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in regimes], fontweight="bold")
    ax.set_ylabel("GoEmotions Fine-28 Macro-F1 (%) [3-Seed Mean ± SD]")
    ax.set_title("Training-Time Knowledge Constraints vs. Inference-Time CHRG-Calib (GoEmotions, 3 Seeds)", fontweight="bold", pad=32)
    ax.set_ylim(0, 62)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=4, frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_both(fig, "fig4_train_vs_inference_chrg_gray" if grayscale else "fig4_train_vs_inference_chrg")


def main():
    import argparse
    global P3_DIR, FIG_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--p3_dir", type=str, default=str(P3_DIR))
    args = parser.parse_args()
    P3_DIR = Path(args.p3_dir)
    FIG_DIR = P3_DIR / "figures"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df_aux = pd.read_csv(P3_DIR / "phase3_2d_aux_grid.csv")
    df_kb = pd.read_csv(P3_DIR / "phase3_2d_kb_grid.csv")
    df_rel = pd.read_csv(P3_DIR / "phase3_reliability_paradox.csv")
    master = json.loads((P3_DIR / "phase3_master_summary.json").read_text(encoding="utf-8"))

    for gray in (False, True):
        plot_fig1_2d_phase_boundaries(df_aux, grayscale=gray)
        plot_fig2_kb_asymmetry(df_kb, grayscale=gray)
        plot_fig3_flip_auroc_paradox(df_rel, grayscale=gray)
        plot_fig4_train_vs_inference(master, grayscale=gray)

    print(f"=== All Phase 3 Color & Grayscale Figures Saved -> {FIG_DIR} ===", flush=True)


if __name__ == "__main__":
    main()
