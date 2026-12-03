"""
Regenerate Figure 6 for IEEE Access manuscript with Phase 5.5 results:
  - Panel A: External Priors under K=10 Wrong40 (DeB-L 3-seed, Qwen-7B 7-shot, Qwen-14B 7-shot)
  - Panel B: Deep-Tree WOS-46985 E2E with exact matched NoConst (Clean, eps30 s2055, Drop50, Perm)
  - Panel C: Bilingual Authentic Whisper-small ASR (Speech-MASSIVE ru-RU 16.3% WER & de-DE 17.1% WER)

Saves 300-DPI Color + Grayscale PNGs to `results/phase55/figures/` and vector PDF to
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
OUT_DIR = ROOT / "results" / "phase55" / "figures"
IEEE_FIG_DIR = ROOT / "manuscript_ieee" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    p5 = json.loads(P5_JSON.read_text(encoding="utf-8"))["master"]
    p55 = json.loads(P55_JSON.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.65), dpi=300, gridspec_kw={"width_ratios": [1.22, 0.92, 1.18]})

    # ------------------------------------------------------------------
    # Panel A: External Priors under K=10 Wrong40 (DeB-L, Qwen-7B, Qwen-14B)
    # ------------------------------------------------------------------
    ax = axes[0]
    a_items = [
        ("GoE\nDeB-L", p5["deberta_3seed_goemotions"]["macro_f1"]["eps00_wrong40"]),
        ("WOS\nDeB-L", p5["deberta_3seed_wos"]["macro_f1"]["eps00_wrong40"]),
        ("GoE\nQ-7B", p5["qwen7b_7shot_goemotions"]["macro_f1"]["eps00_wrong40"]),
        ("WOS\nQ-7B", p5["qwen7b_7shot_wos"]["macro_f1"]["eps00_wrong40"]),
        ("GoE\nQ-14B", p55["task55b_qwen14b"]["goemotions"]["eval_k10"]["macro_f1"]["eps00_wrong40"]),
        ("WOS\nQ-14B", p55["task55b_qwen14b"]["wos_46985"]["eval_k10"]["macro_f1"]["eps00_wrong40"]),
    ]
    a_methods = [
        ("NoConst", "NoConst", "#ffffff", ""),
        ("EntGate", "EntGate", "#dc2626", "//"),
        ("TempScaled_EntGate", "Temp-Ent", "#f59e0b", ".."),
        ("CHRG_Hybrid", "CHRG-Hybrid (Ours)", "#1e3a8a", ""),
    ]
    x = np.arange(len(a_items))
    w = 0.195
    for i, (mk, ml, col, ht) in enumerate(a_methods):
        means = [d[mk]["mean"] for _, d in a_items]
        sds = [d[mk]["sd"] for _, d in a_items]
        off = (i - (len(a_methods) - 1) / 2.0) * w
        ax.bar(x + off, means, w, yerr=sds, capsize=1.3, error_kw={"lw": 0.65},
               label=ml, color=col, hatch=ht, edgecolor="#111111", linewidth=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels([k for k, _ in a_items])
    ax.set_ylabel("Macro-F1 (%) [K=10 Wrong40]")
    ax.set_ylim(0, 88)
    ax.set_title("A. External Priors (DeB-L, Qwen 7B & 14B)", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)

    # ------------------------------------------------------------------
    # Panel B: Matched Deep-Tree WOS-46985 End-to-End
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
        ("Train_CHRG", "Tr-CHRG (Ours)", "#1e3a8a", ""),
    ]
    x = np.arange(len(b_labels))
    w = 0.195
    for i, (mk, ml, col, ht) in enumerate(b_methods):
        means = [d["mean"] for d in b_data[mk]]
        sds = [d["sd"] for d in b_data[mk]]
        off = (i - (len(b_methods) - 1) / 2.0) * w
        ax.bar(x + off, means, w, yerr=sds, capsize=1.3, error_kw={"lw": 0.65},
               label=ml, color=col, hatch=ht, edgecolor="#111111", linewidth=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(b_labels)
    ax.set_ylabel("WOS Macro-F1 (%) [3-Seed E2E]")
    ax.set_ylim(0, 88)
    ax.set_title("B. Matched Deep-Tree WOS-46985 E2E", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)

    # ------------------------------------------------------------------
    # Panel C: Bilingual Authentic Whisper-small ASR (ru-RU & de-DE)
    # ------------------------------------------------------------------
    ax = axes[2]
    ru_m = p5["speech_massive_ru_asr"]["models"]
    de_m = p55["task55c_speech_massive_de"]["models"]
    c_items = [
        ("ru\nASR", ru_m, "asr_f1"),
        ("ru\nDrop50", ru_m, "asr_drop50_k10"),
        ("ru\nPerm", ru_m, "asr_perm_k10"),
        ("de\nASR", de_m, "asr_f1"),
        ("de\nDrop50", de_m, "asr_drop50_k10"),
        ("de\nPerm", de_m, "asr_perm_k10"),
    ]
    c_methods = [
        ("NoConst", "NoConst (Matched)", "#ffffff", ""),
        ("Train_BoundedAdd", "Tr-BndAdd", "#10b981", ".."),
        ("Train_EntGate", "Tr-EntGate", "#dc2626", "//"),
        ("Train_CHRG_TokOnly", "Tr-CHRG-Tok (Ours)", "#1e3a8a", ""),
    ]
    x = np.arange(len(c_items))
    w = 0.195
    for i, (mk, ml, col, ht) in enumerate(c_methods):
        means = [src[mk][rk]["mean"] for _, src, rk in c_items]
        sds = [src[mk][rk]["sd"] for _, src, rk in c_items]
        off = (i - (len(c_methods) - 1) / 2.0) * w
        ax.bar(x + off, means, w, yerr=sds, capsize=1.3, error_kw={"lw": 0.65},
               label=ml, color=col, hatch=ht, edgecolor="#111111", linewidth=0.55)
    ax.axvline(2.5, color="#64748b", ls="--", lw=0.8)
    ax.text(1.0, 61.5, "ru-RU (16.3% WER)", ha="center", va="top", fontsize=7.1, fontweight="bold", color="#334155")
    ax.text(4.0, 61.5, "de-DE (17.1% WER)", ha="center", va="top", fontsize=7.1, fontweight="bold", color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels([k for k, _, _ in c_items])
    ax.set_ylabel("Spoken Entity-Value F1 (%)")
    ax.set_ylim(0, 64)
    ax.set_title("C. Bilingual Whisper-small ASR (ru & de)", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)

    fig.tight_layout(w_pad=1.6)
    png_path = OUT_DIR / "fig6_phase55_ieee.png"
    pdf_path = OUT_DIR / "fig6_phase55_ieee.pdf"
    gray_path = OUT_DIR / "fig6_phase55_ieee_grayscale.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    Image.open(png_path).convert("L").save(gray_path)
    shutil.copy2(pdf_path, IEEE_FIG_DIR / "fig6_hetero_llm_and_massive_traintime.pdf")
    print(f"[FIG6 Phase 5.5] Saved Color + Grayscale -> {png_path} & synced to {IEEE_FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
