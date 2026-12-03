"""
Builds the turnkey Colab L4 GPU package for Phase 4 (ACL Peer-Review Hardening & Rebuttal Suite):
  1. `colab_phase4_rebuttal_hardening.ipynb` (~18-20 min total on L4 GPU)
  2. `colab_phase4_bundle.zip` (`src/` + `scripts/` + `data/`)

Reads frozen logits from:
  - `/content/drive/MyDrive/kc_error_propagation_nlp/results/phase3/`
  - `/content/drive/MyDrive/kc_error_propagation_nlp/results/phase35/`
Saves all Phase 4 outputs persistently to:
  - `/content/drive/MyDrive/kc_error_propagation_nlp/results/phase4/`
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "colab_phase4_rebuttal_hardening.ipynb"
ZIP_PATH = ROOT / "colab_phase4_bundle.zip"


def md_cell(lines: list[str]) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [l if l.endswith("\n") else l + "\n" for l in lines]}


def code_cell(lines: list[str]) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l if l.endswith("\n") else l + "\n" for l in lines]}


def build_notebook() -> dict:
    cells = [
        md_cell([
            "# Phase 4 — ACL Main-Conference Peer-Review Hardening Suite (Colab L4, ~18–20 min)",
            "",
            "Resolves **100% of all 3 Consensus Blocking Concerns + Major Concerns** from our 3-reviewer blind mock review:",
            "1. **Cell 3 (GPU, ~15 min)**: Trains the 3 missing `MASSIVE en-US` BIO end-to-end baselines/ablations (`Train_SemanticLoss`, `Train_ForbiddenMass`, `Train_CHRG_TokOnly` without `0.5*tok_maxp`, 3 seeds `42/43/44`, `xlm-roberta-base`, FP32 master weights + BF16 autocast).",
            "2. **Cell 4 (Eval & Stats, ~4 min)**: Runs the complete post-hoc hardening suite on Drive-archived Phase 3 + Phase 3.5 + Phase 4 logits:",
            "   - **Entropy-preserving `do(p_aux)`** top-2 logit swap (+ stratified real-sample resampling check) -> fair 2D phase boundaries & updated `fig1` (`EntGate` stays 100% active!).",
            "   - **Fair baselines under equal validation budget**: `TempScaled_EntGate`, `Calib_EntGate`, `Matched_ConstGate`, `MainUncert_Analytic`, zero-param `CHRG_Compat`/`CHRG_TokCompat`/`CHRG_Hybrid`, non-collinear 2-feature `CHRG_Calib_2Feat`, `CleanValOnly`, Leave-One-Stress-Out (`LOSO`), and external-prior **Zero-Shot Transfer vs. Refit**.",
            "   - **Alternative constraint bases**: `Smoothed_LogBarrier`, `Debiased_LLR`, `ProbMix_MoE` + `K=10` KB corruption draws.",
            "   - **Exact dataset-level Macro-F1 & CoNLL Entity-F1 paired bootstrap** (2,000 replicates, all 6 pre-registered regimes, Holm-Bonferroni `m=6`) + full Micro-Accuracy columns + full Table 3 SDs & bootstrap + unified BIO Flip-AUROC.",
            "",
            "- **Recommended Runtime**: `Runtime -> Change runtime type -> L4 GPU (24 GB)` (~18–20 min total, fully resumable).",
        ]),
        code_cell([
            "# Cell 1: Mount Google Drive, verify L4 GPU & existing Phase 3 / Phase 3.5 outputs, extract bundle",
            "import os, shutil, zipfile",
            "from pathlib import Path",
            "from google.colab import drive",
            "",
            "drive.mount('/content/drive', force_remount=False)",
            "!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv",
            "",
            "DRIVE_ROOT = Path('/content/drive/MyDrive/kc_error_propagation_nlp')",
            "BUNDLE_ZIP = DRIVE_ROOT / 'colab_phase4_bundle.zip'",
            "P3_DIR = DRIVE_ROOT / 'results' / 'phase3'",
            "P35_DIR = DRIVE_ROOT / 'results' / 'phase35'",
            "P4_DIR = DRIVE_ROOT / 'results' / 'phase4'",
            "P4_DIR.mkdir(parents=True, exist_ok=True)",
            "",
            "assert BUNDLE_ZIP.exists(), f'Missing {BUNDLE_ZIP} on Drive!'",
            "assert (P3_DIR / 'phase3_master_summary.json').exists(), f'Missing Phase 3 in {P3_DIR}!'",
            "assert (P35_DIR / 'phase35_master_summary.json').exists(), f'Missing Phase 3.5 in {P35_DIR}!'",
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
            "print('P3 npz:', len(list(P3_DIR.glob('*.npz'))), '| P35 npz:', len(list(P35_DIR.glob('*.npz'))))",
            "print('P4_DIR:', P4_DIR)",
        ]),
        code_cell([
            "# Cell 2: Verify/install Python dependencies",
            "!pip -q install -U 'transformers>=4.44.0' accelerate sentencepiece protobuf pyarrow pandas scikit-learn scipy matplotlib",
            "import torch, transformers",
            "print(f'PyTorch {torch.__version__} | CUDA={torch.cuda.is_available()} | BF16={torch.cuda.is_bf16_supported()} | Transformers {transformers.__version__}')",
        ]),
        code_cell([
            "# Cell 3 (GPU ~15 min): MASSIVE en-US BIO Missing End-to-End Baselines & CHRG_TokOnly Ablation (3 seeds)",
            "!python -B scripts/run_phase4_massive_bio_ablations.py \\",
            "    --modes Train_SemanticLoss Train_ForbiddenMass Train_CHRG_TokOnly \\",
            "    --seeds 42 43 44 \\",
            "    --batch_size 64 \\",
            "    --epochs 6 \\",
            "    --lr 3e-5 \\",
            "    --num_workers 2 \\",
            "    --out_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase4",
        ]),
        code_cell([
            "# Cell 4 (~4 min): Complete Entropy-Preserving 2D Phase Boundaries, Fair Baselines, LOSO, Transfer, Alt Bases & Exact Bootstrap",
            "!python -B scripts/run_phase4_rebuttal_suite.py \\",
            "    --p3_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase3 \\",
            "    --p35_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase35 \\",
            "    --p4_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase4",
            "",
            "from pathlib import Path",
            "from IPython.display import Image, display",
            "p4 = Path('/content/drive/MyDrive/kc_error_propagation_nlp/results/phase4')",
            "print('\\nSaved Phase 4 files on Drive:')",
            "for p in sorted(p4.rglob('*')):",
            "    if p.is_file():",
            "        print(f'  {p.relative_to(p4)} ({p.stat().st_size/1e6:.2f} MB)')",
            "for fn in ['fig1_2d_phase_boundary_entpres.png', 'fig7_rebuttal_fair_baselines.png']:",
            "    fp = p4 / 'figures' / fn",
            "    if fp.exists():",
            "        display(Image(filename=str(fp)))",
        ]),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "L4", "machine_shape": "hm"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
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
                zf.write(p, p.relative_to(ROOT).as_posix())
                n_files += 1
    print(f"[ZIP] Wrote {ZIP_PATH.name} ({n_files} files, {ZIP_PATH.stat().st_size / 1e6:.2f} MB)")


def main():
    nb = build_notebook()
    NB_PATH.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[NB]  Wrote {NB_PATH.name} ({len(nb['cells'])} cells, {NB_PATH.stat().st_size / 1e3:.1f} KB)")
    build_zip()


if __name__ == "__main__":
    main()
