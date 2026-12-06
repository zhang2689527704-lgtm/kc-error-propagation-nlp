"""Generate publication-grade 3-panel Figure 7 (Phase 5.7 controls):
  (A) Matched-Precision LLM Scaling Paradox (7B-BF16 -> 7B-NF4 -> 14B-NF4)
  (B) Exact BIO-CRF Primary-Head Hollowing & KB-Drift Invariant (MASSIVE en-US)
  (C) Bilingual Dual-WER Brittleness-Amplification Slope Chart (Speech-MASSIVE)
Exports 300-DPI Color & Grayscale PNG + vector PDF and syncs to manuscript_ieee/figures/.
"""
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ROOT = Path(r"E:\Desktop\kc_error_propagation_nlp")
P56_JSON = ROOT / "results" / "phase56" / "phase56_cpu_reconcile.json"
P57_JSON = ROOT / "results" / "phase57" / "phase57_full_audit.json"
OUT_DIR = ROOT / "results" / "phase57" / "figures"
IEEE_FIG = ROOT / "manuscript_ieee" / "figures" / "fig7_phase57_controls.pdf"


def load_data():
    d56 = json.load(open(P56_JSON, encoding="utf-8"))["external_priors_unified_ddof1"]
    d57 = json.load(open(P57_JSON, encoding="utf-8"))

    # Panel A: 7B-BF16, 7B-NF4, 14B-NF4
    llm = {
        "labels": ["7B\n(BF16)", "7B\n(NF4)", "14B\n(NF4)"],
        "goe_hc80": [
            d56["GoE_Qwen7B"]["hc80"]["mean"],
            d57["task57c_qwen7b_nf4"]["GoE"]["hc80"],
            d56["GoE_Qwen14B"]["hc80"]["mean"],
        ],
        "wos_hc80": [
            d56["WOS_Qwen7B"]["hc80"]["mean"],
            d57["task57c_qwen7b_nf4"]["WOS"]["hc80"],
            d56["WOS_Qwen14B"]["hc80"]["mean"],
        ],
        "wos_acc": [
            d56["WOS_Qwen7B"]["aux_acc"]["mean"],
            d57["task57c_qwen7b_nf4"]["WOS"]["aux_acc"],
            d56["WOS_Qwen14B"]["aux_acc"]["mean"],
        ],
        "ent": [
            d56["WOS_Qwen7B"]["macro_f1_ddof1"]["eps00_wrong40"]["EntGate"]["mean"],
            d57["task57c_qwen7b_nf4"]["WOS"]["macro_f1_ddof1"]["wrong40"]["EntGate"]["mean"],
            d56["WOS_Qwen14B"]["macro_f1_ddof1"]["eps00_wrong40"]["EntGate"]["mean"],
        ],
        "ent_sd": [
            d56["WOS_Qwen7B"]["macro_f1_ddof1"]["eps00_wrong40"]["EntGate"]["sd"],
            d57["task57c_qwen7b_nf4"]["WOS"]["macro_f1_ddof1"]["wrong40"]["EntGate"]["sd"],
            d56["WOS_Qwen14B"]["macro_f1_ddof1"]["eps00_wrong40"]["EntGate"]["sd"],
        ],
        "temp": [
            d56["WOS_Qwen7B"]["macro_f1_ddof1"]["eps00_wrong40"]["Temp_Ent"]["mean"],
            d57["task57c_qwen7b_nf4"]["WOS"]["macro_f1_ddof1"]["wrong40"]["Temp_Ent"]["mean"],
            d56["WOS_Qwen14B"]["macro_f1_ddof1"]["eps00_wrong40"]["Temp_Ent"]["mean"],
        ],
        "temp_sd": [
            d56["WOS_Qwen7B"]["macro_f1_ddof1"]["eps00_wrong40"]["Temp_Ent"]["sd"],
            d57["task57c_qwen7b_nf4"]["WOS"]["macro_f1_ddof1"]["wrong40"]["Temp_Ent"]["sd"],
            d56["WOS_Qwen14B"]["macro_f1_ddof1"]["eps00_wrong40"]["Temp_Ent"]["sd"],
        ],
        "hyb": [
            d56["WOS_Qwen7B"]["macro_f1_ddof1"]["eps00_wrong40"]["CHRG_Hybrid"]["mean"],
            d57["task57c_qwen7b_nf4"]["WOS"]["macro_f1_ddof1"]["wrong40"]["CHRG_Hybrid"]["mean"],
            d56["WOS_Qwen14B"]["macro_f1_ddof1"]["eps00_wrong40"]["CHRG_Hybrid"]["mean"],
        ],
        "hyb_sd": [
            d56["WOS_Qwen7B"]["macro_f1_ddof1"]["eps00_wrong40"]["CHRG_Hybrid"]["sd"],
            d57["task57c_qwen7b_nf4"]["WOS"]["macro_f1_ddof1"]["wrong40"]["CHRG_Hybrid"]["sd"],
            d56["WOS_Qwen14B"]["macro_f1_ddof1"]["eps00_wrong40"]["CHRG_Hybrid"]["sd"],
        ],
    }

    # Panel B: BIO-CRF
    crf_raw = d57["task57a_bio_crf"]["models_3seed_ddof1"]
    regimes = ["clean", "raw_z0", "drop50", "wrong40", "perm"]
    crf_models = ["NoConst_CRF", "Train_BoundedAdd_CRF", "Train_EntGate_CRF", "Train_CHRG_TokOnly_CRF"]
    crf = {
        m: {
            "mean": [crf_raw[m][r]["mean"] for r in regimes],
            "sd": [crf_raw[m][r]["sd"] for r in regimes],
        }
        for m in crf_models
    }

    # Panel C: Speech-MASSIVE Native-ID Dual-WER
    sp_raw = d57["task57b_speech_nativeid_dualwer"]
    speech = {}
    for loc in ["ru-RU", "de-DE"]:
        m = sp_raw[loc]["models_3seed_ddof1"]
        t = sp_raw[loc]["tests"]
        speech[loc] = {
            "wer": (sp_raw[loc]["wer_small"], sp_raw[loc]["wer_large_v3"]),
            "noc": [m["NoConst"]["small"]["asr"]["mean"], m["NoConst"]["v3"]["asr"]["mean"]],
            "tok_asr": [m["Train_CHRG_TokOnly"]["small"]["asr"]["mean"], m["Train_CHRG_TokOnly"]["v3"]["asr"]["mean"]],
            "tok_perm": [m["Train_CHRG_TokOnly"]["small"]["perm"]["mean"], m["Train_CHRG_TokOnly"]["v3"]["perm"]["mean"]],
            "ent_perm": [m["Train_EntGate"]["small"]["perm"]["mean"], m["Train_EntGate"]["v3"]["perm"]["mean"]],
            "gain_vs_noc": [t["small"]["Tok_vs_NoConst_asr"]["fixed_boot"]["diff"], t["v3"]["Tok_vs_NoConst_asr"]["fixed_boot"]["diff"]],
            "perm_gap": [t["small"]["Tok_vs_Ent_perm"]["fixed_boot"]["diff"], t["v3"]["Tok_vs_Ent_perm"]["fixed_boot"]["diff"]],
        }
    return llm, crf, speech


def render(llm, crf, speech, grayscale: bool = False):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    if not grayscale:
        PAL = {
            "noc": "#94a3b8",
            "noc_line": "#475569",
            "bnd": "#0f766e",
            "ent": "#dc2626",
            "temp": "#d97706",
            "chrg": "#1d4ed8",
            "chrg_perm": "#60a5fa",
            "wos_hc": "#1e3a8a",
            "goe_hc": "#b45309",
            "shade": "#eff6ff",
            "gap_arrow": "#991b1b",
            "gain_txt": "#1e3a8a",
        }
    else:
        PAL = {
            "noc": "#ffffff",
            "noc_line": "#444444",
            "bnd": "#bdbdbd",
            "ent": "#636363",
            "temp": "#969696",
            "chrg": "#111111",
            "chrg_perm": "#525252",
            "wos_hc": "#111111",
            "goe_hc": "#666666",
            "shade": "#f0f0f0",
            "gap_arrow": "#222222",
            "gain_txt": "#111111",
        }

    fig = plt.figure(figsize=(8.9, 3.25), dpi=300)
    outer = gridspec.GridSpec(1, 3, width_ratios=[1.02, 1.34, 1.22], wspace=0.28,
                              left=0.062, right=0.988, top=0.86, bottom=0.22)

    # =========================================================================
    # PANEL (A): Matched-Precision LLM Scaling Paradox (2 stacked sub-axes)
    # =========================================================================
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.05, 1.10], hspace=0.16)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1], sharex=ax_a1)
    x = np.arange(3)

    # Highlight matched 4-bit NF4 pair (x=1..2)
    for ax in (ax_a1, ax_a2):
        ax.axvspan(0.55, 2.42, color=PAL["shade"], zorder=0)
        ax.grid(axis="y", ls=":", lw=0.6, alpha=0.65, zorder=0)

    # Top sub-axis: HC80 (%)
    ax_a1.plot(x, llm["wos_hc80"], "-o", color=PAL["wos_hc"], lw=1.8, ms=5.2, label="WOS HC80", zorder=4)
    ax_a1.plot(x, llm["goe_hc80"], "--s", color=PAL["goe_hc"], lw=1.7, ms=4.8, mfc="white", mew=1.4, label="GoE HC80", zorder=4)
    ax_a1.set_ylim(54, 110)
    ax_a1.set_yticks([60, 75, 90])
    ax_a1.set_ylabel("HC80 (%)", labelpad=3)
    ax_a1.set_title("(A) Matched-Precision LLM Scaling", fontweight="bold", pad=8)
    plt.setp(ax_a1.get_xticklabels(), visible=False)
    ax_a1.tick_params(axis="x", length=0)

    # Value labels on HC80 (zero collisions!)
    ax_a1.text(0, llm["wos_hc80"][0] + 3.5, f"{llm['wos_hc80'][0]:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=PAL["wos_hc"])
    ax_a1.text(1, llm["wos_hc80"][1] + 3.5, f"{llm['wos_hc80'][1]:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=PAL["wos_hc"])
    ax_a1.text(2, llm["wos_hc80"][2] + 3.2, f"{llm['wos_hc80'][2]:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=PAL["wos_hc"])
    ax_a1.text(0, llm["goe_hc80"][0] - 4.8, f"{llm['goe_hc80'][0]:.1f}", ha="center", va="top", fontsize=6.5, color=PAL["goe_hc"])
    ax_a1.text(1, llm["goe_hc80"][1] + 4.0, f"{llm['goe_hc80'][1]:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=PAL["goe_hc"])
    ax_a1.text(2, llm["goe_hc80"][2] - 5.2, f"{llm['goe_hc80'][2]:.1f}", ha="center", va="top", fontsize=6.5, color=PAL["goe_hc"])
    ax_a1.text(1.48, 108.5, "Matched NF4 (WOS +10.5 / GoE +22.5)", ha="center", va="top", fontsize=6.0, style="italic", color=PAL["wos_hc"])
    ax_a1.legend(loc="lower left", frameon=False, ncol=2, columnspacing=0.7, handlelength=1.4, bbox_to_anchor=(-0.03, -0.08))

    # Bottom sub-axis: WOS Wrong40 Macro-F1 (%)
    ax_a2.errorbar(x, llm["hyb"], yerr=llm["hyb_sd"], fmt="-s", color=PAL["chrg"], lw=1.9, ms=5.0, capsize=2.2, label="CHRG-Hyb", zorder=5)
    ax_a2.errorbar(x, llm["temp"], yerr=llm["temp_sd"], fmt="--^", color=PAL["temp"], lw=1.5, ms=4.8, mfc="white", mew=1.3, capsize=2.2, label="Temp-Ent", zorder=4)
    ax_a2.errorbar(x, llm["ent"], yerr=llm["ent_sd"], fmt="-D", color=PAL["ent"], lw=1.8, ms=4.8, capsize=2.2, label="EntGate", zorder=4)
    ax_a2.set_ylim(14, 92)
    ax_a2.set_yticks([25, 50, 75])
    ax_a2.set_ylabel("WOS Wr40 F1 (%)", labelpad=3)
    ax_a2.set_xticks(x)
    ax_a2.set_xticklabels(llm["labels"])
    ax_a2.set_xlim(-0.35, 2.42)

    ax_a2.text(2.0, llm["hyb"][2] + 3.5, f"{llm['hyb'][2]:.1f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=PAL["chrg"])
    ax_a2.text(1.0, llm["ent"][1] + 8.0, f"{llm['ent'][1]:.1f}%", ha="center", va="bottom", fontsize=6.4, color=PAL["ent"])
    ax_a2.text(2.0, llm["ent"][2] - 7.5, f"{llm['ent'][2]:.1f}% (−7.0)", ha="center", va="top", fontsize=6.4, fontweight="bold", color=PAL["ent"])
    ax_a2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.90, edgecolor="none",
                 ncol=1, handlelength=1.4, borderpad=0.20, labelspacing=0.14, fontsize=6.4, bbox_to_anchor=(0.01, 0.02))

    # =========================================================================
    # PANEL (B): Exact Linear-Chain BIO-CRF Control (MASSIVE en-US)
    # =========================================================================
    ax_b = fig.add_subplot(outer[1])
    x_reg = np.arange(5)
    reg_labels = ["Clean", "Raw\nz₀", "Drop\n50", "Wrong\n40", "Perm"]
    w = 0.195
    specs = [
        ("NoConst_CRF", "NoConst-CRF", PAL["noc"], "#334155", ""),
        ("Train_BoundedAdd_CRF", "Tr-BndAdd-CRF", PAL["bnd"], "#0f172a", "//"),
        ("Train_EntGate_CRF", "Tr-EntGate-CRF", PAL["ent"], "#0f172a", "xx"),
        ("Train_CHRG_TokOnly_CRF", "Tr-CHRG-Tok-CRF", PAL["chrg"], "#0f172a", ""),
    ]
    ax_b.grid(axis="y", ls=":", lw=0.6, alpha=0.65, zorder=0)
    base_crf = crf["NoConst_CRF"]["mean"][0]
    ax_b.axhline(base_crf, color=PAL["noc_line"], ls="--", lw=1.1, zorder=2)

    for idx, (mkey, mlab, col, ec, hatch) in enumerate(specs):
        offs = x_reg + (idx - 1.5) * w
        means = crf[mkey]["mean"]
        sds = crf[mkey]["sd"]
        ax_b.bar(
            offs, means, width=w, yerr=sds, capsize=1.8,
            color=col, edgecolor=ec, linewidth=0.7,
            hatch=hatch if grayscale else "",
            error_kw=dict(lw=0.8, ecolor="#1e293b"),
            label=mlab, zorder=3,
        )

    ax_b.set_ylim(0, 102)
    ax_b.set_yticks([0, 20, 40, 60, 80])
    ax_b.set_xticks(x_reg)
    ax_b.set_xticklabels(reg_labels)
    ax_b.set_ylabel("CoNLL Entity-F1 (%)", labelpad=3)
    ax_b.set_title("(B) Exact BIO-CRF Hollowing & Drift Collapse", fontweight="bold", pad=8)
    ax_b.text(2.45, base_crf + 2.2, f"NoConst-CRF = {base_crf:.2f}%", ha="center", fontsize=6.4, color=PAL["noc_line"], va="bottom")

    # Callout 1: Raw z0 hollowing (-2.46 pp) placed cleanly ABOVE bars on pure white!
    x_ent_z0 = 1 + (2 - 1.5) * w
    y_ent_z0 = crf["Train_EntGate_CRF"]["mean"][1]
    ax_b.annotate(
        "Raw z₀: −2.46 pp", xy=(x_ent_z0, y_ent_z0 + 1.8), xytext=(0.95, 95.0),
        ha="center", va="center", fontsize=6.5, fontweight="bold", color=PAL["ent"],
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PAL["ent"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PAL["ent"], lw=1.1),
        zorder=6,
    )

    # Callout 2: Perm collapse (-22.21 pp) placed cleanly ABOVE bars on pure white — zero bar coverage!
    x_ent_pm = 4 + (2 - 1.5) * w
    y_ent_pm = crf["Train_EntGate_CRF"]["mean"][4]
    ax_b.annotate(
        "58.6% (−22.2 pp)", xy=(x_ent_pm, y_ent_pm + 3.0), xytext=(3.55, 95.0),
        ha="center", va="center", fontsize=6.5, fontweight="bold", color=PAL["ent"],
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PAL["ent"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PAL["ent"], lw=1.1),
        zorder=6,
    )

    ax_b.legend(loc="lower center", bbox_to_anchor=(0.50, -0.35), frameon=False,
                ncol=2, columnspacing=0.9, handlelength=1.1, fontsize=6.8)

    # =========================================================================
    # PANEL (C): Dual-WER Brittleness-Amplification Slope Chart (ru-RU & de-DE)
    # =========================================================================
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], wspace=0.14)
    ax_c1 = fig.add_subplot(gs_c[0])
    ax_c2 = fig.add_subplot(gs_c[1], sharey=ax_c1)

    for ax_c, loc, short_loc, show_y in [
        (ax_c1, "ru-RU", "ru-RU", True),
        (ax_c2, "de-DE", "de-DE", False),
    ]:
        sp = speech[loc]
        xs = [0, 1]
        ax_c.grid(axis="y", ls=":", lw=0.6, alpha=0.65, zorder=0)

        ax_c.plot(xs, sp["tok_asr"], "-s", color=PAL["chrg"], lw=2.0, ms=5.0, label="Tr-CHRG-Tok (ASR)", zorder=5)
        ax_c.plot(xs, sp["noc"], "--o", color=PAL["noc_line"], lw=1.3, ms=4.2, mfc="white", mew=1.2, label="NoConst (ASR)", zorder=3)
        ax_c.plot(xs, sp["tok_perm"], ":^", color=PAL["chrg_perm"], lw=1.5, ms=4.6, label="Tr-CHRG-Tok (Perm)", zorder=4)
        ax_c.plot(xs, sp["ent_perm"], "-D", color=PAL["ent"], lw=2.0, ms=4.8, label="Tr-EntGate (Perm)", zorder=5)

        ax_c.set_xlim(-0.22, 1.24)
        ax_c.set_ylim(21, 66)
        ax_c.set_xticks([0, 1])
        ax_c.set_xticklabels([f"Small\n({sp['wer'][0]:.1f}%)", f"Large-v3\n({sp['wer'][1]:.1f}%)"])
        ax_c.set_title(f"{short_loc} (WER ↓)", fontsize=8.0, fontweight="bold", pad=4)

        if show_y:
            ax_c.set_ylabel("Spoken Slot-Val F1 (%)", labelpad=3)
            ax_c.set_yticks([25, 35, 45, 55, 65])
        else:
            plt.setp(ax_c.get_yticklabels(), visible=False)
            ax_c.tick_params(axis="y", length=0)

        # Annotate exact JSON Clean ASR gain widening above top line
        g0, g1 = sp["gain_vs_noc"]
        ax_c.text(0.50, max(sp["tok_asr"]) + 2.5, f"vs NoC: +{g0:.2f}→+{g1:.2f}",
                  ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=PAL["gain_txt"])

        # Annotate widening Perm collapse gap arrows INSIDE x in [0, 1] — zero edge clipping or label touch!
        d0, d1 = sp["perm_gap"]
        ax_c.annotate("", xy=(0.06, sp["tok_perm"][0] - 0.8), xytext=(0.06, sp["ent_perm"][0] + 0.8),
                      arrowprops=dict(arrowstyle="<->", color=PAL["gap_arrow"], lw=1.0))
        ax_c.text(0.11, 0.5 * (sp["tok_perm"][0] + sp["ent_perm"][0]) - 2.8, f"+{d0:.1f}",
                  ha="left", va="center", fontsize=6.4, fontweight="bold", color=PAL["gap_arrow"])

        ax_c.annotate("", xy=(0.94, sp["tok_perm"][1] - 0.8), xytext=(0.94, sp["ent_perm"][1] + 0.8),
                      arrowprops=dict(arrowstyle="<->", color=PAL["gap_arrow"], lw=1.15))
        ax_c.text(0.89, 0.5 * (sp["tok_perm"][1] + sp["ent_perm"][1]) + 2.8, f"+{d1:.1f}",
                  ha="right", va="center", fontsize=6.4, fontweight="bold", color=PAL["gap_arrow"])

        # Bottom Perm endpoint values
        ax_c.text(0.0, sp["ent_perm"][0] - 2.3, f"{sp['ent_perm'][0]:.1f}", ha="center", va="top", fontsize=6.2, color=PAL["ent"])
        ax_c.text(1.0, sp["ent_perm"][1] - 2.3, f"{sp['ent_perm'][1]:.1f}", ha="center", va="top", fontsize=6.2, fontweight="bold", color=PAL["ent"])

    # Shared super-title for Panel C + unified clean legend cleanly below x-tick labels
    pos_c1 = ax_c1.get_position()
    pos_c2 = ax_c2.get_position()
    cx_mid = 0.5 * (pos_c1.x0 + pos_c2.x1)
    fig.text(cx_mid, 0.945, "(C) Dual-WER Brittleness (Native-id)",
             ha="center", va="center", fontsize=8.5, fontweight="bold")
    handles, labels = ax_c1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(cx_mid, 0.006),
               ncol=2, frameon=False, fontsize=6.6, columnspacing=0.9, handlelength=1.4)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = "fig7_phase57_controls_gray" if grayscale else "fig7_phase57_controls"
    out_png = OUT_DIR / f"{stem}.png"
    out_pdf = OUT_DIR / f"{stem}.pdf"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_png, out_pdf


def main():
    llm, crf, speech = load_data()
    c_png, c_pdf = render(llm, crf, speech, grayscale=False)
    g_png, g_pdf = render(llm, crf, speech, grayscale=True)
    shutil.copy2(c_pdf, IEEE_FIG)
    print("Saved:", c_png, c_pdf, g_png)
    print("Synced to:", IEEE_FIG)


if __name__ == "__main__":
    main()
