"""
Builds the turnkey Colab L4 GPU package for Phase 3.5 (ACL Main-Conference Upgrade):
  1. `colab_phase35_main_upgrade.ipynb` (nbformat 4, L4 GPU metadata)
  2. `colab_phase35_bundle.zip` (`src/` + `scripts/` + `data/`, self-contained)

All Phase 3.5 outputs persist directly to Google Drive:
  `/content/drive/MyDrive/kc_error_propagation_nlp/results/phase35/`
and read frozen 3-seed Phase 3 logits directly from:
  `/content/drive/MyDrive/kc_error_propagation_nlp/results/phase3/`
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "colab_phase35_main_upgrade.ipynb"
ZIP_PATH = ROOT / "colab_phase35_bundle.zip"


def md_cell(lines: list[str]) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [l if l.endswith("\n") else l + "\n" for l in lines],
    }


def code_cell(lines: list[str]) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l if l.endswith("\n") else l + "\n" for l in lines],
    }


def build_notebook() -> dict:
    cells = [
        md_cell([
            "# Phase 3.5 — ACL Main-Conference Upgrade (Colab L4 24GB)",
            "",
            "Runs the three targeted Route-B experiments to close Reviewer-2 edge cases:",
            "1. **B1a — Heterogeneous Strong Auxiliary (`microsoft/deberta-v3-large`, 435M)** paired with frozen 3-seed `roberta-base` primary logits on GoEmotions (7->28) & WOS-46985 (7->134) — tests error decorrelation & clean-ID net gains over `NoConst`.",
            "2. **B1b — Off-the-Shelf Zero-Shot Modern LLM (`Qwen/Qwen2.5-3B-Instruct`)** exact A–G next-token scoring on GoEmotions & WOS-46985 — tests non-synthetic overconfident LLM errors, the Flip-AUROC paradox, and `CHRG-Calib` protection.",
            "3. **B2 — Second-Topology Training-Time Comparison (`MASSIVE en-US` BIO, 3 seeds)** — `Train_BoundedAdd`, `Train_EntGate`, `Train_CHRG` (`xlm-roberta-base`), compared directly against Phase 3 `NoConst` and `PostHoc_CHRG_Calib`.",
            "",
            "- **Recommended Runtime**: `Runtime -> Change runtime type -> L4 GPU (24 GB)` (~38–45 min total).",
            "- **Resumable & Persistent**: Every `.npz` and `_audit.json` is saved directly to Google Drive (`MyDrive/kc_error_propagation_nlp/results/phase35/`). If disconnected, simply re-run — finished models are skipped automatically.",
        ]),
        code_cell([
            "# Cell 1: Mount Google Drive, check L4 GPU, extract bundle to fast /content SSD",
            "import os, shutil, subprocess, zipfile",
            "from pathlib import Path",
            "from google.colab import drive",
            "",
            "drive.mount('/content/drive', force_remount=False)",
            "!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv",
            "",
            "DRIVE_ROOT = Path('/content/drive/MyDrive/kc_error_propagation_nlp')",
            "BUNDLE_ZIP = DRIVE_ROOT / 'colab_phase35_bundle.zip'",
            "P3_DIR = DRIVE_ROOT / 'results' / 'phase3'",
            "P35_DIR = DRIVE_ROOT / 'results' / 'phase35'",
            "P35_DIR.mkdir(parents=True, exist_ok=True)",
            "",
            "assert BUNDLE_ZIP.exists(), f'Missing {BUNDLE_ZIP} on Drive!'",
            "assert (P3_DIR / 'phase3_master_summary.json').exists(), f'Missing Phase 3 results in {P3_DIR}!'",
            "",
            "WORK_DIR = Path('/content/kc_work')",
            "if WORK_DIR.exists():",
            "    shutil.rmtree(WORK_DIR)",
            "WORK_DIR.mkdir(parents=True, exist_ok=True)",
            "with zipfile.ZipFile(BUNDLE_ZIP, 'r') as zf:",
            "    zf.extractall(WORK_DIR)",
            "",
            "os.chdir(WORK_DIR)",
            "os.environ['HF_HOME'] = '/content/hf_cache'",
            "os.environ['HF_DATASETS_CACHE'] = '/content/hf_cache/datasets'",
            "os.environ['HUGGINGFACE_HUB_CACHE'] = '/content/hf_cache/hub'",
            "os.environ['TOKENIZERS_PARALLELISM'] = 'false'",
            "",
            "print('WORK_DIR:', WORK_DIR)",
            "print('P3_DIR files:', len(list(P3_DIR.glob('*.npz'))), 'npz files found')",
            "print('P35_DIR:', P35_DIR)",
        ]),
        code_cell([
            "# Cell 2: Install required packages (sentencepiece/protobuf/tiktoken needed for DeBERTa-v3-large)",
            "!pip -q install -U 'transformers>=4.44.0' accelerate sentencepiece protobuf tiktoken pyarrow pandas scikit-learn scipy matplotlib",
            "import torch, transformers",
            "print(f'PyTorch {torch.__version__} | CUDA={torch.cuda.is_available()} | BF16={torch.cuda.is_bf16_supported()} | Transformers {transformers.__version__}')",
        ]),
        code_cell([
            "# Cell 3: Experiment B1 — Heterogeneous DeBERTa-v3-large (~15 min) + Zero-Shot Qwen2.5-3B-Instruct (~8 min)",
            "!python -B scripts/run_phase35_hetero_and_llm.py --out_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase35",
        ]),
        code_cell([
            "# Cell 4: Experiment B2 — MASSIVE en-US BIO 3-Seed Training-Time Baselines (~14 min on L4)",
            "!python -B scripts/run_phase35_massive_traintime.py \\",
            "    --modes Train_BoundedAdd Train_EntGate Train_CHRG \\",
            "    --seeds 42 43 44 \\",
            "    --batch_size 64 \\",
            "    --epochs 6 \\",
            "    --lr 3e-5 \\",
            "    --num_workers 2 \\",
            "    --out_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase35",
        ]),
        code_cell([
            "# Cell 5: Full Statistical Audit (Paired Bootstrap + Holm-Bonferroni), CSV/JSON Export, & Figure 6",
            "!python -B scripts/run_phase35_eval_and_plot.py \\",
            "    --p3_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase3 \\",
            "    --p35_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase35",
            "",
            "from pathlib import Path",
            "from IPython.display import Image, display",
            "p35 = Path('/content/drive/MyDrive/kc_error_propagation_nlp/results/phase35')",
            "print('\\nSaved Phase 3.5 files on Drive:')",
            "for p in sorted(p35.rglob('*')):",
            "    if p.is_file():",
            "        print(f'  {p.relative_to(p35)} ({p.stat().st_size/1e6:.2f} MB)')",
            "",
            "fig_p = p35 / 'figures' / 'fig6_hetero_llm_and_massive_traintime.png'",
            "if fig_p.exists():",
            "    display(Image(filename=str(fig_p)))",
        ]),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "provenance": [],
                "gpuType": "L4",
                "machine_shape": "hm",
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def build_zip() -> None:
    include_dirs = ["src", "scripts", "data"]
    skip_suffixes = {".pyc", ".pyo", ".zip", ".log"}
    n_files = 0
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for d in include_dirs:
            base = ROOT / d
            if not base.exists():
                continue
            for p in sorted(base.rglob("*")):
                if p.is_dir() or "__pycache__" in p.parts or p.suffix in skip_suffixes:
                    continue
                arc = p.relative_to(ROOT).as_posix()
                zf.write(p, arc)
                n_files += 1
    print(f"[ZIP] Wrote {ZIP_PATH.name} ({n_files} files, {ZIP_PATH.stat().st_size / 1e6:.2f} MB)")


def main():
    nb = build_notebook()
    NB_PATH.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[NB]  Wrote {NB_PATH.name} ({len(nb['cells'])} cells, {NB_PATH.stat().st_size / 1e3:.1f} KB)")
    build_zip()


if __name__ == "__main__":
    main()
