"""
Regenerate Figure 6 for IEEE Access manuscript with Phase 5.6 final verified data:
  - Panel A: External Priors under K=10 Wrong40 (uncapped T; DeB-L, Qwen 7B & 14B; adds CoCoA-RenyiEnt!)
  - Panel B: Matched Deep-Tree WOS-46985 E2E (3-seed, matched seed=2055)
  - Panel C: 5-Seed Bilingual Authentic Whisper-small ASR (ru-RU 16.3% WER & de-DE 17.1% WER,
             including 3-seed Tr-SemLoss + 5-seed NoConst / Tr-BndAdd / Tr-EntGate / Tr-CHRG-Tok!)

Saves 300-DPI Color + Grayscale PNGs to `results/phase56/figures/` and vector PDF to
`manuscript_ieee/figures/fig6_hetero_llm_and_massive_traintime.pdf`.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
P5_JSON = ROOT / "results" / "phase5" / "phase5_full_statistical_audit.json"
P55_JSON = ROOT / "results" / "phase55" / "phase55_full_audit.json"
P56_CPU = ROOT / "results" / "phase56" / "phase56_cpu_reconcile.json"
P56_GPU = ROOT / "results" / "phase56" / "phase56_gpu_full_audit.json"
OUT_DIR = ROOT / "results" / "phase56" / "figures"
IEEE_FIG_DIR = ROOT / "manuscript_ieee" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    p5 = json.loads(P5_JSON.read_text(encoding="utf-8"))["master"]
    p55 = json.loads(P55_JSON.read_text(encoding="utf-8"))
    cpu = json.loads(P56_CPU.read_text(encoding="utf-8"))["external_priors_unified_ddof1"]
    gpu = json.loads(P56_GPU.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 8.7,
        "axes.labelsize": 8.1,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.0,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.7), dpi=300, gridspec_kw={"width_ratios": [1.26, 0.90, 1.24]})

    # ------------------------------------------------------------------
    # Panel A: External Priors under K=10 Wrong40 (Uncapped T + CoCoA)
    # ------------------------------------------------------------------
    ax = axes[0]
    a_items = [
        ("GoE\nDeB-L", cpu["GoE_DeBL"]["macro_f1_ddof1"]["eps00_wrong40"]),
        ("WOS\nDeB-L", cpu["WOS_DeBL"]["macro_f1_ddof1"]["eps00_wrong40"]),
        ("GoE\nQ-7B", cpu["GoE_Qwen7B"]["macro_f1_ddof1"]["eps00_wrong40"]),
        ("WOS\nQ-7B", cpu["WOS_Qwen7B"]["macro_f1_ddof1"]["eps00_wrong40"]),
        ("GoE\nQ-14B", cpu["GoE_Qwen14B"]["macro_f1_ddof1"]["eps00_wrong40"]),
        ("WOS\nQ-14B", cpu["WOS_Qwen14B"]["macro_f1_ddof1"]["eps00_wrong40"]),
    ]
    a_methods = [
        ("NoConst", "NoConst", "#ffffff", ""),
        ("EntGate", "EntGate", "#dc2626", "//"),
        ("Temp_Ent", "Temp-Ent (uncap.)", "#f59e0b", ".."),
        ("CoCoA_Renyi", "CoCoA-Rényi", "#94a3b8", "xx"),
        ("CHRG_Hybrid", "CHRG-Hybrid", "#1e3a8a", ""),
    ]
    x = np.arange(len(a_items))
    w = 0.165
    for i, (mk, ml, col, ht) in enumerate(a_methods):
        means = [d[mk]["mean"] for _, d in a_items]
        sds = [d[mk]["sd"] for _, d in a_items]
        off = (i - (len(a_methods) - 1) / 2.0) * w
        ax.bar(x + off, means, w, yerr=sds, capsize=1.1, error_kw={"lw": 0.6},
               label=ml, color=col, hatch=ht, edgecolor="#111111", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([k for k, _ in a_items])
    ax.set_ylabel("Macro-F1 (%) [K=10 Wrong40]")
    ax.set_ylim(0, 88)
    ax.set_title("A. External Priors (Uncapped T, +CoCoA)", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, columnspacing=0.8)

    # ------------------------------------------------------------------
    # Panel B: Matched Deep-Tree WOS-46985 End-to-End (3-Seed)
    # ------------------------------------------------------------------
    ax = axes[1]
    wos_e2e = p5["wos_traintime_k10"]
    wos_al = p55["task55a_wos_aligned"]["summary"]
    b_labels = ["Clean\n(ε=0%)", "Noisy\n(s2055)", "Drop50\n(K=10)", "Perm\n(K=10)"]
    b_data = {
        "NoConst": [wos_al["NoConst_Aligned_2055"]["clean"], wos_al["NoConst_Aligned_2055"]["eps30"], wos_al["NoConst_Aligned_2055"]["clean"], wos_al["NoConst_Aligned_2055"]["clean"]],
        "Train_BoundedAdd": [wos_e2e["Train_BoundedAdd"]["clean"], wos_e2e["Train_BoundedAdd"]["eps30"], wos_e2e["Train_BoundedAdd"]["drop50_k10"], wos_e2e["Train_BoundedAdd"]["perm_k10"]],
        "Train_EntGate": [wos_e2e["Train_EntGate"]["clean"], wos_e2e["Train_EntGate"]["eps30"], wos_e2e["Train_EntGate"]["drop50_k10"], wos_e2e["Train_EntGate"]["perm_k10"]],
        "Train_CHRG": [wos_e2e["Train_CHRG"]["clean"], wos_e2e["Train_CHRG"]["eps30"], wos_e2e["Train_CHRG"]["drop50_k10"], wos_e2e["Train_CHRG"]["perm_k10"]],
    }
    b_methods = [
        ("NoConst", "NoConst (Matched)", "#ffffff", ""),
        ("Train_BoundedAdd", "Tr-BndAdd", "#10b981", ".."),
        ("Train_EntGate", "Tr-EntGate", "#dc2626", "//"),
        ("Train_CHRG", "Tr-CHRG", "#1e3a8a", ""),
    ]
    x = np.arange(len(b_labels))
    w = 0.195
    for i, (mk, ml, col, ht) in enumerate(b_methods):
        means = [d["mean"] for d in b_data[mk]]
        sds = [d["sd"] for d in b_data[mk]]
        off = (i - (len(b_methods) - 1) / 2.0) * w
        ax.bar(x + off, means, w, yerr=sds, capsize=1.2, error_kw={"lw": 0.6},
               label=ml, color=col, hatch=ht, edgecolor="#111111", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(b_labels)
    ax.set_ylabel("WOS Macro-F1 (%) [3-Seed E2E]")
    ax.set_ylim(0, 88)
    ax.set_title("B. Matched Deep-Tree WOS-46985 E2E", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)

    # ------------------------------------------------------------------
    # Panel C: 5-Seed Bilingual Whisper-small ASR (ru-RU & de-DE)
    # ------------------------------------------------------------------
    ax = axes[2]
    ru5 = gpu["speech_massive_ru_5seed_plus_loss"]["core_5seed_ddof1"]
    ru3l = gpu["speech_massive_ru_5seed_plus_loss"]["loss_only_3seed_ddof1"]
    de5 = gpu["speech_massive_de_5seed_plus_loss"]["core_5seed_ddof1"]
    de3l = gpu["speech_massive_de_5seed_plus_loss"]["loss_only_3seed_ddof1"]

    def get_asr_bar(loc_core, loc_loss, mk, rk):
        return loc_loss[mk][rk] if mk == "Train_SemanticLoss" else loc_core[mk][rk]

    c_items = [
        ("ru\nASR", ru5, ru3l, "asr"),
        ("ru\nDrop50", ru5, ru3l, "asr_drop50"),
        ("ru\nPerm", ru5, ru3l, "asr_perm"),
        ("de\nASR", de5, de3l, "asr"),
        ("de\nDrop50", de5, de3l, "asr_drop50"),
        ("de\nPerm", de5, de3l, "asr_perm"),
    ]
    c_methods = [
        ("NoConst", "NoConst (5-sd)", "#ffffff", ""),
        ("Train_SemanticLoss", "Tr-SemLoss (3-sd)", "#cbd5e1", "xx"),
        ("Train_BoundedAdd", "Tr-BndAdd (5-sd)", "#10b981", ".."),
        ("Train_EntGate", "Tr-EntGate (5-sd)", "#dc2626", "//"),
        ("Train_CHRG_TokOnly", "Tr-CHRG-Tok (5-sd)", "#1e3a8a", ""),
    ]
    x = np.arange(len(c_items))
    w = 0.165
    for i, (mk, ml, col, ht) in enumerate(c_methods):
        means = [get_asr_bar(sc, sl, mk, rk)["mean"] for _, sc, sl, rk in c_items]
        sds = [get_asr_bar(sc, sl, mk, rk)["sd"] for _, sc, sl, rk in c_items]
        off = (i - (len(c_methods) - 1) / 2.0) * w
        ax.bar(x + off, means, w, yerr=sds, capsize=1.1, error_kw={"lw": 0.6},
               label=ml, color=col, hatch=ht, edgecolor="#111111", linewidth=0.5)
    ax.axvline(2.5, color="#64748b", ls="--", lw=0.8)
    ax.text(1.0, 61.5, "ru-RU (16.3% WER)", ha="center", va="top", fontsize=7.0, fontweight="bold", color="#334155")
    ax.text(4.0, 61.5, "de-DE (17.1% WER)", ha="center", va="top", fontsize=7.0, fontweight="bold", color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels([k for k, _, _, _ in c_items])
    ax.set_ylabel("Spoken Entity-Value F1 (%)")
    ax.set_ylim(0, 64)
    ax.set_title("C. 5-Seed Bilingual Whisper ASR (ru & de)", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, columnspacing=0.7)

    fig.tight_layout(w_pad=1.5)
    png_path = OUT_DIR / "fig6_phase56_ieee.png"
    pdf_path = OUT_DIR / "fig6_phase56_ieee.pdf"
    gray_path = OUT_DIR / "fig6_phase56_ieee_grayscale.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    Image.open(png_path).convert("L").save(gray_path)
    shutil.copy2(pdf_path, IEEE_FIG_DIR / "fig6_hetero_llm_and_massive_traintime.pdf")
    print(f"[FIG6 Phase 5.6] Saved Color + Grayscale -> {png_path} & synced to {IEEE_FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
