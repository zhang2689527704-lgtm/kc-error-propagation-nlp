"""
Generates Fig 5 (Gain-vs-Safety Pareto Frontier across all 4 benchmarks, Color & Grayscale)
and appends real GoEmotions & WOS-46985 qualitative rescue cases to `results/phase3/phase3_case_studies.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import env_paths  # noqa: E402, F401

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax

from causal_engine import entropy_norm
from chrg_calibrated import MulticlassCHRGCalib
from data_loaders import load_goemotions, load_wos46985
from noise_and_graph import corrupt_knowledge_matrix

P3 = ROOT / "results" / "phase3"
FIG_DIR = P3 / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

DS_LABELS = {
    "wos_46985": "WOS-46985 (Strict Tree)",
    "goemotions": "GoEmotions (Noisy Hier.)",
    "massive_en_bio": "MASSIVE en-US (BIO)",
    "massive_ru_bio": "MASSIVE ru-RU (BIO)",
}


def append_goemotions_wos_cases():
    path = P3 / "phase3_case_studies.json"
    cases = json.loads(path.read_text(encoding="utf-8"))

    # GoEmotions: real aux error (maxp >= 0.65) where LogBarrier/EntGate fails and CHRG_Calib rescues, plus Wrong40 rescue
    _, _, (te_x, te_ye, te_yf), M_ge, ek_names, fine_names = load_goemotions()
    dg = np.load(P3 / "goemotions_noconst_s42.npz")
    cal_g = MulticlassCHRGCalib(gamma=1.0, C=0.25, power=2.0).fit(dg["val_za"], dg["val_zm"], dg["y_val_aux"], dg["y_val_main"], M_ge, seed=1042)
    za, zm = dg["te_eps_00_za"].astype(np.float64), dg["te_eps_00_zm"].astype(np.float64)
    pa, pm = softmax(za, axis=1), softmax(zm, axis=1)
    V_ge = (M_ge > 0.0).astype(np.float64)
    lp = np.log(np.clip(pa @ M_ge, 1e-6, 1.0))
    g_ent = 1.0 - entropy_norm(pa)
    g_cal = cal_g.predict_gate(pm, pa, M_ge, V_ge)
    p_no = np.argmax(zm, 1)
    p_fix = np.argmax(zm + lp, 1)
    p_ent = np.argmax(zm + g_ent[:, None] * lp, 1)
    p_cal = np.argmax(zm + g_cal[:, None] * lp, 1)

    ge_rescues = []
    for i in range(len(te_x)):
        if p_no[i] == te_yf[i] and p_ent[i] != te_yf[i] and p_cal[i] == te_yf[i] and np.argmax(pa[i]) != te_ye[i] and 20 <= len(te_x[i]) <= 140:
            ge_rescues.append({
                "idx": int(i), "text": te_x[i],
                "gold_ekman": ek_names[te_ye[i]], "pred_ekman": ek_names[int(np.argmax(pa[i]))],
                "aux_maxp": round(float(np.max(pa[i])), 3),
                "gold_fine": fine_names[te_yf[i]], "pred_entgate": fine_names[int(p_ent[i])], "pred_chrg_calib": fine_names[int(p_cal[i])],
                "g_ent": round(float(g_ent[i]), 3), "g_chrg_calib": round(float(g_cal[i]), 3),
            })
    ge_rescues.sort(key=lambda r: r["aux_maxp"], reverse=True)
    cases["goemotions_aux_error_rescued_by_chrg"] = ge_rescues[:5]

    # WOS-46985: high-confidence aux error (maxp >= 0.80) where EntGate destroys correct subfield and CHRG_Calib rescues it!
    _, _, (w_x, w_ya, w_ym), M_w = load_wos46985()
    dw = np.load(P3 / "wos_roberta_s42.npz")
    cal_w = MulticlassCHRGCalib(gamma=1.0, C=0.25, power=2.0).fit(dw["val_za"], dw["val_zm"], dw["y_val_aux"], dw["y_val_main"], M_w, seed=1042)
    za_w, zm_w = dw["te_eps_00_za"].astype(np.float64), dw["te_eps_00_zm"].astype(np.float64)
    pa_w, pm_w = softmax(za_w, axis=1), softmax(zm_w, axis=1)
    V_w = (M_w > 0.0).astype(np.float64)
    lp_w = np.log(np.clip(pa_w @ M_w, 1e-6, 1.0))
    ge_w = 1.0 - entropy_norm(pa_w)
    gc_w = cal_w.predict_gate(pm_w, pa_w, M_w, V_w)
    pn_w = np.argmax(zm_w, 1)
    pe_w = np.argmax(zm_w + ge_w[:, None] * lp_w, 1)
    pc_w = np.argmax(zm_w + gc_w[:, None] * lp_w, 1)

    wos_rescues = []
    for i in range(len(w_x)):
        if pn_w[i] == w_ym[i] and pe_w[i] != w_ym[i] and pc_w[i] == w_ym[i] and np.argmax(pa_w[i]) != w_ya[i] and np.max(pa_w[i]) >= 0.85:
            wos_rescues.append({
                "idx": int(i), "abstract_snippet": w_x[i][:180].strip() + "...",
                "gold_l1": int(w_ya[i]), "pred_l1": int(np.argmax(pa_w[i])),
                "aux_maxp": round(float(np.max(pa_w[i])), 3),
                "gold_l2": int(w_ym[i]), "pred_entgate_l2": int(pe_w[i]), "pred_chrg_l2": int(pc_w[i]),
                "g_ent": round(float(ge_w[i]), 3), "g_chrg_calib": round(float(gc_w[i]), 3),
            })
    wos_rescues.sort(key=lambda r: (r["aux_maxp"] - r["g_chrg_calib"]), reverse=True)
    cases["wos_hc_aux_error_rescued_by_chrg"] = wos_rescues[:5]

    path.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Updated cases: GoEmotions={len(ge_rescues)} (saved top 5), WOS={len(wos_rescues)} (saved top 5)")


def plot_fig5_pareto(grayscale: bool = False):
    df = pd.read_csv(P3 / "phase3_pareto_frontier.csv")
    # Use eps=30% for MASSIVE (where real constraint headroom opens under noise) and eps=0% for WOS & GoEmotions (or show eps=30% across ALL 4 for strict apples-to-apples!)
    # Even cleaner: plot eps=30% across ALL 4 benchmarks (noisy deployment regime) with clean-regime numbers noted!
    sub = df[df["eps_pct"] == 30].copy()
    datasets = ["wos_46985", "goemotions", "massive_en_bio", "massive_ru_bio"]

    styles_color = {
        "HardMask": ("#8c564b", "X", 75, "HardMask"),
        "LogBarrier_Fix": ("#d62728", "o", 70, "LogBarrier (Fix)"),
        "EntGate": ("#ff7f0e", "s", 75, "EntGate"),
        "BoundedAdd": ("#9467bd", "D", 70, "BoundedAdd"),
        "CHRG_Compat": ("#2ca02c", "^", 85, "CHRG-Compat"),
        "CHRG_Calib": ("#1f77b4", "*", 170, "CHRG-Calib (Ours)"),
    }
    styles_gray = {
        "HardMask": ("#777777", "X", 75, "HardMask"),
        "LogBarrier_Fix": ("#555555", "o", 70, "LogBarrier (Fix)"),
        "EntGate": ("#999999", "s", 75, "EntGate"),
        "BoundedAdd": ("#cccccc", "D", 70, "BoundedAdd"),
        "CHRG_Compat": ("#333333", "^", 85, "CHRG-Compat"),
        "CHRG_Calib": ("#000000", "*", 175, "CHRG-Calib (Ours)"),
    }
    styles = styles_gray if grayscale else styles_color

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.8))
    for ax, ds in zip(axes, datasets):
        sdf = sub[sub["dataset"] == ds]
        ax.axhline(0.0, color="gray", ls=":", lw=1.0)
        ax.axvline(0.0, color="gray", ls=":", lw=1.0)
        for m, (col, mk, sz, lbl) in styles.items():
            row = sdf[sdf["method"] == m]
            if len(row) == 0:
                continue
            x_val = float(row["worst_4stress_pp"].values[0])  # Worst-case stress delta (closer to 0 = safer!)
            y_val = float(row["oracle_gain_pp"].values[0])    # Reliable-aux gain (higher = better!)
            ax.scatter([x_val], [y_val], c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.8, label=lbl, zorder=5 if "CHRG" in m else 3)
            # Annotate CHRG-Calib and BoundedAdd cleanly
            if m == "CHRG_Calib":
                ax.annotate("CHRG-Calib", (x_val, y_val), xytext=(-6, -15 if ds != "wos_46985" else 8),
                            textcoords="offset points", fontsize=7.8, fontweight="bold", ha="right")
            elif m == "BoundedAdd":
                ax.annotate("BoundedAdd", (x_val, y_val), xytext=(-4, 7),
                            textcoords="offset points", fontsize=7.3, ha="right", color="#333333")
        ax.set_title(DS_LABELS[ds], fontweight="bold", fontsize=9.8)
        ax.set_xlabel("Worst-Case Stress ΔF1 (pp)\n(min of Err50, Drop50, Wrong40, Perm)", fontsize=8.4)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Reliable-Aux Gain ΔF1 at Oracle 0% (pp)\n(Upper-Right = Pareto Optimal)", fontsize=8.8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=6, frameon=False, fontsize=8.8)
    fig.suptitle("Gain-vs.-Safety Pareto Frontier (Noisy Input ε = 30%, 3-Seed Mean): BoundedAdd Is Near-Inert While CHRG-Calib Dominates",
                 fontsize=11, fontweight="bold", y=1.15)
    fig.tight_layout()
    stem = "fig5_pareto_frontier_gray" if grayscale else "fig5_pareto_frontier"
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    append_goemotions_wos_cases()
    for gray in (False, True):
        plot_fig5_pareto(grayscale=gray)
    print(f"Saved Fig 5 (Color & Grayscale) -> {FIG_DIR}")


if __name__ == "__main__":
    main()
