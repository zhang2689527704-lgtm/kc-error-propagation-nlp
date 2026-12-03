"""Generate publication-grade vector mechanism schematic (Figure 1) comparing
single-head EntGate failure modes vs. Cross-Head Reliability Gating (CHRG).
Exports color and grayscale 300-DPI PNG + vector PDF and syncs to manuscript/figures.
"""
from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


ROOT = Path(r"E:\Desktop\kc_error_propagation_nlp")
OUT_DIR = ROOT / "results" / "phase4" / "figures"
MS_FIG_DIR = ROOT / "manuscript" / "figures"


def draw_box(ax, x, y, w, h, title, body="", fc="#ffffff", ec="#334155",
             title_color="#0f172a", body_color="#334155", lw=1.3, radius=0.018,
             title_size=8.6, body_size=7.4, ls="-", zorder=3,
             title_y_frac=0.67, body_y_frac=0.30):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if body:
        ax.text(cx, y + h * title_y_frac, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=zorder + 1)
        ax.text(cx, y + h * body_y_frac, body, ha="center", va="center",
                fontsize=body_size, color=body_color, linespacing=1.25, zorder=zorder + 1)
    else:
        ax.text(cx, y + h / 2.0, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=zorder + 1)
    return patch


def draw_arrow(ax, p1, p2, color="#334155", lw=1.4, ls="-", rad=0.0, zorder=4):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(arr)


def render_mechanism(grayscale: bool = False):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
    })

    if not grayscale:
        C = {
            "bg_a": "#fff8f6",
            "ec_a": "#dc2626",
            "title_a": "#991b1b",
            "bg_b": "#f4f9ff",
            "ec_b": "#1d4ed8",
            "title_b": "#1e3a8a",
            "neutral_fc": "#ffffff",
            "neutral_ec": "#475569",
            "aux_err_fc": "#fee2e2",
            "aux_err_ec": "#b91c1c",
            "main_ok_fc": "#dcfce7",
            "main_ok_ec": "#15803d",
            "kb_fc": "#fef3c7",
            "kb_ec": "#b45309",
            "gate_bad_fc": "#fecaca",
            "gate_bad_ec": "#b91c1c",
            "gate_good_fc": "#dbeafe",
            "gate_good_ec": "#1d4ed8",
            "out_bad_fc": "#991b1b",
            "out_good_fc": "#1e40af",
            "case_block_fc": "#eff6ff",
            "case_open_fc": "#ecfdf5",
            "case_open_ec": "#047857",
            "arrow_dark": "#334155",
            "arrow_red": "#b91c1c",
            "arrow_blue": "#1d4ed8",
            "arrow_amber": "#b45309",
            "arrow_green": "#15803d",
            "muted": "#64748b",
        }
    else:
        C = {
            "bg_a": "#f7f7f7",
            "ec_a": "#444444",
            "title_a": "#111111",
            "bg_b": "#f2f2f2",
            "ec_b": "#111111",
            "title_b": "#111111",
            "neutral_fc": "#ffffff",
            "neutral_ec": "#444444",
            "aux_err_fc": "#e2e2e2",
            "aux_err_ec": "#333333",
            "main_ok_fc": "#f5f5f5",
            "main_ok_ec": "#222222",
            "kb_fc": "#ebebeb",
            "kb_ec": "#444444",
            "gate_bad_fc": "#d9d9d9",
            "gate_bad_ec": "#222222",
            "gate_good_fc": "#e8e8e8",
            "gate_good_ec": "#111111",
            "out_bad_fc": "#333333",
            "out_good_fc": "#111111",
            "case_block_fc": "#ffffff",
            "case_open_fc": "#f0f0f0",
            "case_open_ec": "#333333",
            "arrow_dark": "#333333",
            "arrow_red": "#333333",
            "arrow_blue": "#111111",
            "arrow_amber": "#555555",
            "arrow_green": "#222222",
            "muted": "#555555",
        }

    fig, ax = plt.subplots(figsize=(12.6, 3.85), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Panel containers
    panel_a = FancyBboxPatch(
        (0.008, 0.03), 0.445, 0.92,
        boxstyle="round,pad=0.006,rounding_size=0.02",
        facecolor=C["bg_a"], edgecolor=C["ec_a"], linewidth=1.35, zorder=1,
    )
    panel_b = FancyBboxPatch(
        (0.472, 0.03), 0.520, 0.92,
        boxstyle="round,pad=0.006,rounding_size=0.02",
        facecolor=C["bg_b"], edgecolor=C["ec_b"], linewidth=1.35, zorder=1,
    )
    ax.add_patch(panel_a)
    ax.add_patch(panel_b)

    ax.text(0.230, 0.915, "(A) Why Single-Head Entropy Gating (EntGate) Fails",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color=C["title_a"], zorder=5)
    ax.text(0.732, 0.915, "(B) Cross-Head Reliability Gating (CHRG: Ours)",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color=C["title_b"], zorder=5)

    # ==================== PANEL A ====================
    # Input + Encoder
    draw_box(ax, 0.022, 0.55, 0.112, 0.25,
             "Input x", "Clean / Noisy\n(RoBERTa, XLM-R,\nDeBERTa-L, Qwen)",
             fc=C["neutral_fc"], ec=C["neutral_ec"], title_size=8.2, body_size=6.7)

    # Aux head (overconfident error)
    draw_box(ax, 0.158, 0.67, 0.125, 0.18,
             r"Aux Head $\pi$", "Overconfident Error\n(max p = 0.97, H ≈ 0)",
             fc=C["aux_err_fc"], ec=C["aux_err_ec"], title_color=C["title_a"],
             title_size=8.1, body_size=6.8)

    # KB Matrix (missing edges / drift)
    draw_box(ax, 0.158, 0.42, 0.125, 0.17,
             "KB Matrix (M, V)", "Missing Edges / Drift\n(−13.2 to −47.9 pp risk)",
             fc=C["kb_fc"], ec=C["kb_ec"], title_size=8.0, body_size=6.7)

    # Main head (confident correct)
    draw_box(ax, 0.158, 0.12, 0.125, 0.19,
             r"Main Head $z_0, p_{\mathrm{main}}$", "Confident Correct\n(e.g. gold span/label)",
             fc=C["main_ok_fc"], ec=C["main_ok_ec"], title_size=7.9, body_size=6.8)

    # EntGate box (sees ONLY pi)
    draw_box(ax, 0.312, 0.63, 0.128, 0.21,
             "EntGate (Blind)", r"$g_{\mathrm{ent}} = 1 - H(\pi)/\log K$" + "\n= 0.94  (High!)",
             fc=C["gate_bad_fc"], ec=C["gate_bad_ec"], title_color=C["title_a"],
             title_size=8.1, body_size=6.9)

    # Barrier / Fusion collapse box
    draw_box(ax, 0.312, 0.28, 0.128, 0.23,
             "Wrong Barrier", r"$z_0 + \gamma g_{\mathrm{ent}}\,\ell(\pi, M)$" + "\nOverwrites gold\n" + r"$\Rightarrow$ Harmful Flip!",
             fc=C["out_bad_fc"], ec=C["out_bad_fc"],
             title_color="#ffffff", body_color="#fee2e2" if not grayscale else "#f0f0f0",
             title_size=8.1, body_size=6.9)

    # Blindness callout in Panel A
    ax.text(0.230, 0.068,
            "Blind to M & main certainty:  Flip-AUROC 0.40–0.48 (below chance);  Temp-scaling still collapses on KB drift",
            ha="center", va="center", fontsize=6.7, style="italic", color=C["title_a"], zorder=5)

    # Arrows Panel A
    draw_arrow(ax, (0.138, 0.72), (0.155, 0.75), color=C["arrow_dark"])
    draw_arrow(ax, (0.138, 0.61), (0.155, 0.24), color=C["arrow_dark"], rad=0.14)
    draw_arrow(ax, (0.287, 0.76), (0.309, 0.74), color=C["arrow_red"], lw=1.6)
    draw_arrow(ax, (0.287, 0.50), (0.309, 0.43), color=C["arrow_amber"], lw=1.4)
    draw_arrow(ax, (0.287, 0.22), (0.309, 0.33), color=C["arrow_green"], lw=1.4)
    draw_arrow(ax, (0.376, 0.625), (0.376, 0.518), color=C["arrow_red"], lw=1.7)

    # Red X indicating no link from KB/Main to EntGate (cleanly in the vertical gap)
    ax.plot([0.289, 0.310], [0.585, 0.660], color=C["muted"], lw=0.9, ls=":", zorder=3)
    ax.text(0.300, 0.625, "×", ha="center", va="center", fontsize=11.5,
            fontweight="bold", color=C["arrow_red"], zorder=6)
    ax.text(0.244, 0.628, "ignored", ha="center", va="center", fontsize=6.2,
            style="italic", color=C["muted"], zorder=6)

    # ==================== PANEL B ====================
    # Three inputs column
    draw_box(ax, 0.488, 0.67, 0.112, 0.18,
             r"Aux Head $\pi$", "Shared, DeB-L,\nor 0/7-shot Qwen",
             fc=C["neutral_fc"], ec=C["neutral_ec"], title_size=8.0, body_size=6.7)
    draw_box(ax, 0.488, 0.42, 0.112, 0.17,
             "KB (M, V)", r"Support $\pi V$" + "\n" + r"Prior $\tilde{q}\propto\pi M$",
             fc=C["kb_fc"], ec=C["kb_ec"], title_size=8.0, body_size=6.7)
    draw_box(ax, 0.488, 0.14, 0.112, 0.19,
             r"Main $z_0, p_{\mathrm{main}}$", "Certainty +\nClass / BIO mass",
             fc=C["main_ok_fc"], ec=C["main_ok_ec"], title_size=7.9, body_size=6.7)

    # Central CHRG Gate Module
    draw_box(ax, 0.630, 0.43, 0.168, 0.42,
             "Cross-Head Reliability Gate",
             "1. Zero-Param Gate (CHRG-Hybrid / Tok)\n"
             r"$g_{\mathrm{compat}} = \sum_j p_{\mathrm{main}}(j)\,(\pi V)_j$" + "  (BIO: " + r"$g_{\mathrm{tok}}$" + ")\n"
             "─────────────────────────\n"
             "2. Calibrated Plugin (CHRG-Calib / 2Feat)\n"
             r"$\hat{P}(\mathrm{helpful\ flip} \mid \phi)^p$:  $-w_{\mathrm{main}}$ (12/12)" + "\n"
             r"$+\,w_{\mathrm{compat}}$ (11/12)  |  0-shot transfer",
             fc=C["gate_good_fc"], ec=C["gate_good_ec"], title_color=C["title_b"],
             title_size=8.3, body_size=6.5, title_y_frac=0.87, body_y_frac=0.40)

    # Gated fusion box at bottom middle
    draw_box(ax, 0.630, 0.14, 0.168, 0.19,
             "Adaptive Gated Fusion",
             r"$z_{\mathrm{Gated}} = z_0 + \gamma\,g(x)\,\ell(\pi, M)$" + "\nGuardrail OR End-to-End (Tr-CHRG-Tok)",
             fc=C["out_good_fc"], ec=C["out_good_fc"],
             title_color="#ffffff", body_color="#dbeafe" if not grayscale else "#f0f0f0",
             title_size=8.0, body_size=6.6)

    # Two outcome regimes on right
    draw_box(ax, 0.828, 0.56, 0.150, 0.28,
             "Regime 1: Conflict",
             "Aux error or missing KB\n"
             r"$p_{\mathrm{main}}$ mass outside $\pi V$" + "\n"
             r"$\Rightarrow g \to 0$ (e.g. 0.10)" + "\nBlocks harmful override",
             fc=C["case_block_fc"], ec=C["gate_good_ec"], title_color=C["title_b"],
             title_size=8.0, body_size=6.6, title_y_frac=0.82, body_y_frac=0.38)

    draw_box(ax, 0.828, 0.16, 0.150, 0.29,
             "Regime 2: Rescue",
             "Noisy input (ε = 30%)\n"
             r"$p_{\mathrm{main}}$ uncertain, agrees $\pi V$" + "\n"
             r"$\Rightarrow g$ opens (e.g. 0.55)" + "\nRescues gold prediction",
             fc=C["case_open_fc"], ec=C["case_open_ec"], title_color=C["case_open_ec"],
             title_size=8.0, body_size=6.6, title_y_frac=0.82, body_y_frac=0.38)

    # Bottom summary note Panel B
    ax.text(0.732, 0.068,
            "Safe zones 1.4–5.9× (primary slices)  |  Stress vs. Ent/Temp (+1.9 to +44.6 pp)  |  5-seed: +1.45 pp BIO, +0.90–0.98 pp ASR",
            ha="center", va="center", fontsize=6.4, style="italic", color=C["title_b"], zorder=5)

    # Arrows Panel B
    draw_arrow(ax, (0.604, 0.76), (0.627, 0.73), color=C["arrow_blue"], lw=1.4)
    draw_arrow(ax, (0.604, 0.50), (0.627, 0.56), color=C["arrow_amber"], lw=1.4)
    draw_arrow(ax, (0.604, 0.25), (0.627, 0.47), color=C["arrow_green"], lw=1.4, rad=-0.08)
    # Main head direct to fusion
    draw_arrow(ax, (0.604, 0.20), (0.627, 0.21), color=C["arrow_dark"], lw=1.4)
    # Gate -> Fusion
    draw_arrow(ax, (0.714, 0.425), (0.714, 0.338), color=C["arrow_blue"], lw=1.7)
    ax.text(0.738, 0.382, r"$g(x)$", ha="left", va="center", fontsize=7.6,
            fontweight="bold", color=C["arrow_blue"], zorder=6)
    # Fusion / Gate -> Two Regimes
    draw_arrow(ax, (0.802, 0.66), (0.825, 0.69), color=C["arrow_blue"], lw=1.4)
    draw_arrow(ax, (0.802, 0.24), (0.825, 0.29), color=C["arrow_green"], lw=1.4)

    plt.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    stem = "fig0_chrg_mechanism_gray" if grayscale else "fig0_chrg_mechanism"
    out_png = OUT_DIR / f"{stem}.png"
    out_pdf = OUT_DIR / f"{stem}.pdf"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_png, out_pdf


def main():
    c_png, c_pdf = render_mechanism(grayscale=False)
    g_png, g_pdf = render_mechanism(grayscale=True)
    shutil.copy2(c_pdf, MS_FIG_DIR / "fig0_chrg_mechanism.pdf")
    ieee_fig = ROOT / "manuscript_ieee" / "figures" / "fig1_chrg_mechanism.pdf"
    if ieee_fig.parent.exists():
        shutil.copy2(c_pdf, ieee_fig)
    print("Saved:", c_png, c_pdf, g_png, g_pdf)
    print("Synced to:", MS_FIG_DIR / "fig0_chrg_mechanism.pdf", "and", ieee_fig)


if __name__ == "__main__":
    main()
