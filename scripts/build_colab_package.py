"""
Generates the turnkey L4-GPU Google Colab notebook (`textcolab.ipynb`)
and packages `colab_phase3_bundle.zip` (`src/` + `scripts/` + `data/` + `RESEARCH_PLAN.md`)
for single-file upload to Google Drive or Colab.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def build_notebook() -> dict:
    cells = [
        md("""# Project 2 — Phase 3 Full Benchmark on Google Colab (NVIDIA L4 24 GB)

**Paper**: *When Do Knowledge Constraints Help or Hurt? Causal Error Propagation and Cross-Head Reliability Gating in Noisy Multi-Task NLP*

### 本笔记本包含全部 Phase 3 实验（每个 seed / 模式均支持断点续跑）：
1. **WOS-46985（7 → 134 严格树对照）**：`roberta-base`，3 seeds (`42, 43, 44`)，L4 `bs=64, bf16 + TF32`，预计 **~15 分钟**
2. **MASSIVE `en-US` + `ru-RU`（60 Intents ↔ 55/54 词级 BIO 槽位填充）**：`xlm-roberta-base`，2 语言 × 3 seeds，预计 **~10–12 分钟**
3. **GoEmotions（7 Ekman → 28 细粒度情绪）**：`NoConst` + 5 种训练期基线（`SemanticLoss` / `ForbiddenMass` / `BoundedAdd` / `EntGate` / `Train_CHRG`）× 3 seeds，预计 **~20–25 分钟**
4. **全量 4 因子因果评估 + 验证集校准 `CHRG_Calib` + Bootstrap 检验 + 4 组发表级 300-DPI 彩色/灰度图**：预计 **~2 分钟**

### 上传方式（二选一）：
- **方式 A（推荐，防断线）**：把本地 `colab_phase3_bundle.zip`（约 39 MB，已打包 `src/` + `scripts/` + `data/`）上传到 Google Drive 的 `MyDrive/kc_error_propagation_nlp/`；结果会**实时写入 Google Drive**，断线重跑自动跳过已完成项。
- **方式 B（免挂载 Drive）**：把 `USE_GOOGLE_DRIVE = False`，直接把 `colab_phase3_bundle.zip` 拖到左侧 Colab `/content/`，跑完在最后一格一键打包下载。"""),

        md("## Step 1. 检查 L4 GPU 并同步代码与 `data/` 到高速本地盘"),
        code("""import os, shutil, zipfile
from pathlib import Path
import torch

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("请先在 Colab 菜单选择：Runtime -> Change runtime type -> L4 GPU！")

gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | BF16: {torch.cuda.is_bf16_supported()}")

# === 配置区 ===
USE_GOOGLE_DRIVE = True
DRIVE_PROJECT_DIR = Path("/content/drive/MyDrive/kc_error_propagation_nlp")
WORK_DIR = Path("/content/kc_work")       # 高速本地 NVMe，放代码与 data/
HF_CACHE_DIR = Path("/content/hf_cache")  # 高速本地 NVMe，放 roberta/xlmr 预训练权重

os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["HF_DATASETS_CACHE"] = str(HF_CACHE_DIR / "datasets")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

if USE_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR = DRIVE_PROJECT_DIR / "results" / "phase3"
else:
    OUT_DIR = WORK_DIR / "results" / "phase3"

OUT_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)

# 自动定位 colab_phase3_bundle.zip 或 Drive 里的散装目录
bundle_candidates = [
    DRIVE_PROJECT_DIR / "colab_phase3_bundle.zip",
    Path("/content/colab_phase3_bundle.zip"),
    Path("/content/drive/MyDrive/colab_phase3_bundle.zip"),
]
bundle_zip = next((p for p in bundle_candidates if p.exists()), None)

if bundle_zip is not None:
    print(f"Extracting {bundle_zip} -> {WORK_DIR} ...")
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        zf.extractall(WORK_DIR)
elif (DRIVE_PROJECT_DIR / "src").exists() and (DRIVE_PROJECT_DIR / "data").exists():
    print(f"Syncing src/, scripts/, data/ from {DRIVE_PROJECT_DIR} -> {WORK_DIR} ...")
    for sub in ["src", "scripts", "data"]:
        dst = WORK_DIR / sub
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(DRIVE_PROJECT_DIR / sub, dst)
else:
    raise FileNotFoundError(
        "未找到项目文件！请把本地的 colab_phase3_bundle.zip（或 src/+scripts/+data/）"
        f"上传到 {DRIVE_PROJECT_DIR} 或 /content/ 后重新运行本单元。"
    )

os.chdir(WORK_DIR)
print("Working dir:", Path.cwd())
print("Persistent OUT_DIR:", OUT_DIR)
print("Data files:", sorted([p.name for p in (WORK_DIR / "data").iterdir()]))"""),

        md("## Step 2. 安装/检查依赖并验证 `data/` 离线数据加载"),
        code("""!pip -q install -U "transformers>=4.44.0" accelerate pyarrow pandas scikit-learn scipy matplotlib

import sys
sys.path.insert(0, str(Path.cwd() / "src"))
import env_paths
from data_loaders import load_wos46985, load_goemotions, load_massive_bio

wtr, wva, wte, wM = load_wos46985()
gtr, gva, gte, gM, ek, fn = load_goemotions()
mtr_en, mva_en, mte_en, mM_en, _, _, bios_en = load_massive_bio("en-US")
mtr_ru, mva_ru, mte_ru, mM_ru, _, _, bios_ru = load_massive_bio("ru-RU")

print(f"[OK] WOS-46985     : train={len(wtr[0])}, val={len(wva[0])}, test={len(wte[0])}, M={wM.shape}")
print(f"[OK] GoEmotions    : train={len(gtr[0])}, val={len(gva[0])}, test={len(gte[0])}, M={gM.shape}")
print(f"[OK] MASSIVE en-US : train={len(mtr_en[0])}, val={len(mva_en[0])}, test={len(mte_en[0])}, M={mM_en.shape}, BIO={len(bios_en)}")
print(f"[OK] MASSIVE ru-RU : train={len(mtr_ru[0])}, val={len(mva_ru[0])}, test={len(mte_ru[0])}, M={mM_ru.shape}, BIO={len(bios_ru)}")"""),

        md("## Step 3. 实验 1 — WOS-46985 严格树（3 seeds, L4 `bs=64, bf16 + TF32`, ~15 分钟）"),
        code("""WOS_BS = 64 if vram_gb >= 20 else 32
print(f"Running WOS-46985 (bs={WOS_BS}) -> {OUT_DIR}")

!python -B scripts/run_phase3_wos.py \\
    --seeds 42 43 44 \\
    --batch_size {WOS_BS} \\
    --epochs 4 \\
    --max_len 256 \\
    --lr 3e-5 \\
    --num_workers 2 \\
    --out_dir "{OUT_DIR}" """),

        md("## Step 4. 实验 2 — MASSIVE `en-US` + `ru-RU` 词级 BIO 槽位填充（`xlm-roberta-base`, 3 seeds, ~10–12 分钟）"),
        code("""MASSIVE_BS = 64 if vram_gb >= 20 else 32
print(f"Running MASSIVE en-US & ru-RU BIO (bs={MASSIVE_BS}) -> {OUT_DIR}")

!python -B scripts/run_phase3_massive_bio.py \\
    --locales en-US ru-RU \\
    --seeds 42 43 44 \\
    --batch_size {MASSIVE_BS} \\
    --epochs 6 \\
    --lr 3e-5 \\
    --num_workers 2 \\
    --out_dir "{OUT_DIR}" """),

        md("## Step 5. 实验 3 — GoEmotions 3-Seed + 5 种训练期约束基线（`roberta-base`, ~20–25 分钟）"),
        code("""GOE_BS = 64
print(f"Running GoEmotions NoConst + 5 Training-Time Baselines (bs={GOE_BS}) -> {OUT_DIR}")

!python -B scripts/run_phase3_goemotions.py \\
    --modes NoConst Train_SemanticLoss Train_ForbiddenMass Train_BoundedAdd Train_EntGate Train_CHRG \\
    --seeds 42 43 44 \\
    --batch_size {GOE_BS} \\
    --epochs 4 \\
    --max_len 80 \\
    --lr 2.5e-5 \\
    --num_workers 2 \\
    --out_dir "{OUT_DIR}" """),

        md("## Step 6. 全量 4 因子因果评估、Bootstrap + Holm 校正与 4 组发表级图表（~2 分钟）"),
        code("""!python -B scripts/run_phase3_eval_and_aggregate.py --p3_dir "{OUT_DIR}"
!python -B scripts/plot_phase3_figures.py --p3_dir "{OUT_DIR}"

import json
summary = json.loads((OUT_DIR / "phase3_master_summary.json").read_text(encoding="utf-8"))
for ds in ["wos_46985", "goemotions", "massive_en_bio", "massive_ru_bio"]:
    if ds in summary and summary[ds]:
        rel0 = summary[ds]["reliability"]["eps_00"]
        kr = summary[ds]["key_regimes"]
        print("=" * 90)
        print(f"[{ds}] seeds={summary[ds]['n_seeds']} | AuxAcc={rel0['aux_acc']}% MainF1={rel0['main_f1']}% | HC>=0.8={rel0['hc80']}%")
        print(f"  Flip-AUROC: Ent={rel0['auroc_flip_ent']} vs Compat={rel0['auroc_flip_cmp']} vs CHRG_Calib={rel0['auroc_flip_cal']}")
        for rname in ["eps00_real", "eps00_err50", "eps00_drop50", "eps00_wrong40", "eps00_perm", "eps30_real"]:
            row = kr[rname]
            print(
                f"  {rname:14s}: No={row['NoConst']['mean']:5.2f} | Fix={row['LogBarrier_Fix']['mean']:5.2f} | "
                f"Ent={row['EntGate']['mean']:5.2f} | CHRG_Calib={row['CHRG_Calib']['mean']:5.2f}+-{row['CHRG_Calib']['sd']:.2f}"
            )"""),

        md("## Step 7. 在线预览 4 组发表级图表 & 一键打包回传本地"),
        code("""from IPython.display import Image, display

fig_dir = OUT_DIR / "figures"
for name in [
    "fig1_2d_phase_boundary_contours.png",
    "fig2_kb_asymmetry_curves.png",
    "fig3_flip_auroc_paradox.png",
    "fig4_train_vs_inference_chrg.png",
]:
    p = fig_dir / name
    if p.exists():
        print(f"\\n--- {name} ---")
        display(Image(filename=str(p), width=920))

# 1) 完整包（含全部 .npz 原始 logits + 汇总 CSV/JSON + 彩色/灰度图），解压到本地 results/phase3/ 即可复现所有图表
full_zip = Path("/content/phase3_results_full.zip")
with zipfile.ZipFile(full_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(OUT_DIR.rglob("*")):
        if f.is_file():
            zf.write(f, arcname=f.relative_to(OUT_DIR))
print(f"\\n[DONE] Full results zip -> {full_zip} ({full_zip.stat().st_size / 1024 / 1024:.1f} MB)")

# 2) 轻量包（仅汇总 JSON/CSV + 全部彩色/灰度 PDF/PNG 图，不含大 NPZ）
lite_zip = Path("/content/phase3_tables_and_figures_lite.zip")
with zipfile.ZipFile(lite_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(OUT_DIR.rglob("*")):
        if f.is_file() and f.suffix != ".npz":
            zf.write(f, arcname=f.relative_to(OUT_DIR))
print(f"[DONE] Lite summary+figures zip -> {lite_zip} ({lite_zip.stat().st_size / 1024 / 1024:.2f} MB)")

# 若希望浏览器自动弹出下载，取消下面两行注释：
# from google.colab import files
# files.download(str(lite_zip))"""),
    ]

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "L4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    nb = build_notebook()
    nb_path = ROOT / "textcolab.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {nb_path} ({len(nb['cells'])} cells)")

    zip_path = ROOT / "colab_phase3_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for folder in ["src", "scripts", "data"]:
            for p in sorted((ROOT / folder).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    zf.write(p, arcname=p.relative_to(ROOT).as_posix())
        for extra in ["RESEARCH_PLAN.md"]:
            ep = ROOT / extra
            if ep.exists():
                zf.write(ep, arcname=extra)
    print(f"Created {zip_path} ({zip_path.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
