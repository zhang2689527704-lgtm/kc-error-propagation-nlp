"""Regenerate Phase 4 Fig 1 (Entropy-Preserving 2D Phase Boundaries) with
publication-grade blue-positive / red-negative contours, per-row colorbars,
key-point numeric annotations, and synchronized grayscale variants.
"""
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib import patheffects


ROOT = Path(r"E:\Desktop\kc_error_propagation_nlp")
CSV_PATH = ROOT / "results" / "phase4" / "phase4_2d_aux_grid_entpres.csv"
P46_PATH = ROOT / "results" / "phase4" / "phase46_fatal_fixes.json"
OUT_DIR = ROOT / "results" / "phase4" / "figures"
MS_FIG_DIR = ROOT / "manuscript" / "figures"

DATASETS = [
    ("wos_46985", "WOS-46985\n(7\u2192134 Tree)", -16.0, 3.0, [-16, -8, 0, 1.5, 3]),
    ("goemotions", "GoEmotions\n(7\u219228 Tree)", -38.0, 4.0, [-38, -20, 0, 2, 4]),
    ("massive_en_bio", "MASSIVE en-US\n(60\u219455 BIO)", -8.5, 1.5, [-8, -4, 0, 0.8, 1.5]),
    ("massive_ru_bio", "MASSIVE ru-RU\n(60\u219454 BIO)", -8.0, 1.5, [-8, -4, 0, 0.8, 1.5]),
]

METHODS = [
    ("LogBarrier_Fix", "Log-Barrier\n(Fixed)"),
    ("EntGate", "EntGate\n(Ent.-Pres.)"),
    ("CHRG_Compat", "CHRG-Compat /\nTokCompat (0-Param)"),
    ("CHRG_Calib", "CHRG-Calib\n(4-View)"),
]


def make_gray_diverging_cmap():
    # Print-safe grayscale: dark charcoal for severe hurt, white at 0, cool medium-light stipple/gray for help
    # Better: use distinct luminance ramp where white=0, dark gray=negative, medium-light gray=positive
    # paired with bold dashed Delta=0 contour and '+' / '-' signed numbers.
    return LinearSegmentedColormap.from_list(
        "gray_div",
        [(0.0, "#222222"), (0.35, "#777777"), (0.5, "#ffffff"), (0.75, "#c8c8c8"), (1.0, "#8f8f8f")],
    )


def render_figure(df: pd.DataFrame, grayscale: bool = False):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
    })

    eps_vals = sorted(df["eps_pct"].unique())
    err_vals = sorted(df["aux_err_pct"].unique())
    X, Y = np.meshgrid(err_vals, eps_vals)

    fig = plt.figure(figsize=(8.8, 5.25), dpi=300)
    gs = fig.add_gridspec(
        nrows=4,
        ncols=5,
        width_ratios=[1, 1, 1, 1, 0.06],
        wspace=0.16,
        hspace=0.22,
        left=0.125,
        right=0.905,
        top=0.865,
        bottom=0.095,
    )

    cmap = plt.get_cmap("RdBu") if not grayscale else make_gray_diverging_cmap()

    for r, (ds_key, ds_label, vmin, vmax, cticks) in enumerate(DATASETS):
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
        neg_levels = np.linspace(vmin, 0.0, 9)
        pos_levels = np.linspace(0.0, vmax, 6)[1:]
        levels = np.concatenate([neg_levels, pos_levels])

        last_cf = None
        for c, (m_key, m_title) in enumerate(METHODS):
            ax = fig.add_subplot(gs[r, c])
            sub = df[(df["dataset"] == ds_key) & (df["method"] == m_key)]
            piv = sub.pivot(index="eps_pct", columns="aux_err_pct", values="delta_vs_noconst")
            Z = piv.loc[eps_vals, err_vals].to_numpy(dtype=float)

            cf = ax.contourf(
                X, Y, Z,
                levels=levels,
                cmap=cmap,
                norm=norm,
                extend="both",
            )
            last_cf = cf

            # Zero contour (Help -> Hurt boundary)
            if Z.min() < 0.0 and Z.max() > 0.0:
                ax.contour(
                    X, Y, Z,
                    levels=[0.0],
                    colors=["#111111"],
                    linewidths=1.9,
                    linestyles="--",
                )

            # Key numeric annotations at err in {0, 50, 100} and eps in {0, 30}
            annot_points = [
                (0, 30, 3.5, 26.2, "left"),
                (50, 30, 50.0, 26.2, "center"),
                (100, 30, 96.5, 26.2, "right"),
                (0, 0, 3.5, 3.3, "left"),
                (50, 0, 50.0, 3.3, "center"),
                (100, 0, 96.5, 3.3, "right"),
            ]
            for err_pt, eps_pt, tx, ty, ha in annot_points:
                val = float(piv.loc[eps_pt, err_pt])
                rgba = cmap(norm(val))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                txt_color = "#ffffff" if lum < 0.52 else "#111111"
                halo_color = "#111111" if lum < 0.52 else "#ffffff"
                label = f"{val:+.1f}"
                if label == "-0.0":
                    label = "+0.0"
                ax.text(
                    tx, ty, label,
                    ha=ha, va="center",
                    fontsize=7.6, fontweight="bold",
                    color=txt_color,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor=halo_color, edgecolor="none", alpha=0.72),
                    zorder=6,
                )

            ax.set_xlim(0, 100)
            ax.set_ylim(0, 30)
            ax.set_xticks([0, 20, 40, 60, 80, 100])
            ax.set_yticks([0, 10, 20, 30])

            if r == 0:
                ax.set_title(m_title, fontweight="bold", pad=6)
            if r < 3:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("Aux Error Rate (%)")

            if c == 0:
                ax.set_ylabel(f"{ds_label}\nNoise ε (%)", fontweight="bold")
            else:
                ax.set_yticklabels([])

            for spine in ax.spines.values():
                spine.set_linewidth(0.8)

        cax = fig.add_subplot(gs[r, 4])
        cb = fig.colorbar(last_cf, cax=cax, ticks=cticks)
        cb.ax.tick_params(labelsize=7.4)
        cb.set_label("ΔF1 (pp)", fontsize=7.8, labelpad=2)
        # Format colorbar tick labels cleanly with +/- sign
        fmt_labels = []
        for t in cticks:
            if t == 0:
                fmt_labels.append("0")
            elif abs(t - round(t)) < 1e-6:
                fmt_labels.append(f"{int(round(t)):+d}")
            else:
                fmt_labels.append(f"{t:+.1f}")
        cb.ax.set_yticklabels(fmt_labels)

    legend_hint = "Light = Help, Dark = Hurt, Dashed = ΔF1=0" if grayscale else "Blue = Help, Red = Hurt, Dashed = ΔF1=0"
    fig.suptitle(
        f"Entropy-Preserving 2D Phase Boundaries (ΔF1 vs. NoConst, 3-Seed Mean; {legend_hint})",
        fontsize=9.6,
        fontweight="bold",
        y=0.968,
    )

    stem = "fig1_2d_phase_boundary_entpres_gray" if grayscale else "fig1_2d_phase_boundary_entpres"
    out_png = OUT_DIR / f"{stem}.png"
    out_pdf = OUT_DIR / f"{stem}.pdf"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_png, out_pdf


def main():
    df = pd.read_csv(CSV_PATH)
    # Harmonize MASSIVE Column 3 with Table 2 (token-level CHRG-TokCompat from Phase 4.6)
    p46 = json.loads(P46_PATH.read_text(encoding="utf-8"))
    for ds_key in ["massive_en_bio", "massive_ru_bio"]:
        grid = p46["massive_f2_f1_fig2"][ds_key]["fig2_tokcompat_delta_grid"]
        for eps_str, rmap in grid.items():
            eps_v = int(eps_str)
            for r_str, delta_v in rmap.items():
                r_v = int(r_str)
                mask = (df["dataset"] == ds_key) & (df["method"] == "CHRG_Compat") & (df["eps_pct"] == eps_v) & (df["aux_err_pct"] == r_v)
                df.loc[mask, "delta_vs_noconst"] = float(delta_v)
    c_png, c_pdf = render_figure(df, grayscale=False)
    g_png, g_pdf = render_figure(df, grayscale=True)
    shutil.copy2(c_pdf, MS_FIG_DIR / "fig1_2d_phase_boundary_entpres.pdf")
    ieee_fig = ROOT / "manuscript_ieee" / "figures" / "fig1_2d_phase_boundary_entpres.pdf"
    if ieee_fig.parent.exists():
        shutil.copy2(c_pdf, ieee_fig)
        shutil.copy2(g_pdf, ROOT / "manuscript_ieee" / "figures" / "fig1_2d_phase_boundary_entpres_gray.pdf")
    print("Saved:", c_png, c_pdf, g_png, g_pdf)
    print("Synced to:", MS_FIG_DIR / "fig1_2d_phase_boundary_entpres.pdf", "and", ieee_fig)


if __name__ == "__main__":
    main()
