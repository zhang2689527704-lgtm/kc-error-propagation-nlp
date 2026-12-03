"""
Builds the turnkey Colab L4 GPU package for Phase 5 (ACL / EMNLP Main Conference Upgrade):
  1. `colab_phase5_main_conference.ipynb` (~4–5 hours total on L4 GPU, modular & 100% resumable per cell/seed!)
  2. `colab_phase5_bundle.zip` (`src/` + `scripts/` + `data/`)

Reads frozen Phase 3 logits from:
  - `/content/drive/MyDrive/kc_error_propagation_nlp/results/phase3/`
Saves ALL Phase 5 outputs persistently to:
  - `/content/drive/MyDrive/kc_error_propagation_nlp/results/phase5/`
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "colab_phase5_main_conference.ipynb"
ZIP_PATH = ROOT / "colab_phase5_bundle.zip"


def md_cell(lines: list[str]) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [l if l.endswith("\n") else l + "\n" for l in lines]}


def code_cell(lines: list[str]) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l if l.endswith("\n") else l + "\n" for l in lines]}


def build_notebook() -> dict:
    cells = [
        md_cell([
            "# Phase 5 — ACL / EMNLP Main Conference GPU Upgrade Suite (Colab L4, ~4–5h Total, Fully Resumable)",
            "",
            "Closes **100% of all GPU-dependent Major Concerns (M2 & M4)** from Deep Research Peer Review:",
            "- **Cell 3 — Task 5A (~35 min)**: Practical few-shot LLM prior (`Qwen/Qwen2.5-7B-Instruct`, 7-shot balanced) on `GoEmotions` & `WOS-46985` (raises LLM prior from weak 3B zero-shot to practical accuracy so `Temp-Ent` cannot trivially disable constraints!).",
            "- **Cell 4 — Task 5B (~1.5–2h)**: Multi-seed (**3 seeds: 42, 43, 44**) `microsoft/deberta-v3-large` auxiliary encoders on `GoEmotions` & `WOS-46985` (FP32 master weights + BF16, eliminates single-seed limitation).",
            "- **Cell 5 — Task 5C (~1.5–2h)**: Deep-tree **`WOS-46985` (7→134) 3-seed End-to-End Training** (`Train_SemanticLoss`, `Train_ForbiddenMass`, `Train_BoundedAdd`, `Train_EntGate`, `Train_CHRG`).",
            "- **Cell 6 — Task 5D (~35–45 min)**: Real ASR Spoken SLU evaluation on **`FBK-MT/Speech-MASSIVE-test` (`ru-RU`)** transcribed with `openai/whisper-small` (genuine ASR insertions/deletions/substitutions!) across 3-seed `NoConst`, `Train_BoundedAdd`, `Train_EntGate`, `Train_CHRG_TokOnly`.",
            "- **Cell 7 — Eval (~5 min)**: Unified exact `K=10` evaluation & paired bootstraps -> `results/phase5/phase5_master_summary.json`.",
            "",
            "> **Resumable by design**: Every single `(task, mode, seed)` saves directly to Google Drive (`MyDrive/kc_error_propagation_nlp/results/phase5/`) and skips automatically if re-run after disconnect!",
            "> **Note for Cell 6 (`Speech-MASSIVE`)**: If `FBK-MT/Speech-MASSIVE-test` requires accepting terms on HuggingFace, set your `HF_TOKEN` in Cell 1 (optional for Cells 3–5).",
        ]),
        code_cell([
            "# Cell 1: Mount Google Drive, verify L4 GPU, extract Phase 5 bundle",
            "import os, shutil, zipfile",
            "from pathlib import Path",
            "from google.colab import drive",
            "",
            "drive.mount('/content/drive', force_remount=False)",
            "!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv",
            "",
            "DRIVE_ROOT = Path('/content/drive/MyDrive/kc_error_propagation_nlp')",
            "BUNDLE_ZIP = DRIVE_ROOT / 'colab_phase5_bundle.zip'",
            "P3_DIR = DRIVE_ROOT / 'results' / 'phase3'",
            "P5_DIR = DRIVE_ROOT / 'results' / 'phase5'",
            "P5_DIR.mkdir(parents=True, exist_ok=True)",
            "",
            "assert BUNDLE_ZIP.exists(), f'Please upload {BUNDLE_ZIP} to Google Drive first!'",
            "assert (P3_DIR / 'phase3_master_summary.json').exists(), f'Missing Phase 3 in {P3_DIR}!'",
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
            "# Optional: uncomment if FBK-MT/Speech-MASSIVE-test requires HF login",
            "# os.environ['HF_TOKEN'] = 'hf_...'",
            "",
            "print('Extracted WORK_DIR:', WORK_DIR, '| P5_DIR:', P5_DIR)",
            "print('Existing Phase 5 files:', len(list(P5_DIR.glob('*.npz'))))",
        ]),
        code_cell([
            "# Cell 2: Install / verify Python & audio dependencies",
            "!pip -q install -U 'transformers>=4.46.0' 'datasets>=3.0.0' accelerate sentencepiece protobuf pyarrow pandas scikit-learn scipy librosa soundfile",
            "import torch, transformers",
            "print(f'PyTorch {torch.__version__} | CUDA={torch.cuda.is_available()} | BF16={torch.cuda.is_bf16_supported()} | Transformers {transformers.__version__}')",
        ]),
        code_cell([
            "# Cell 3 — Task 5A (~35 min): Practical 7-Shot LLM Prior (`Qwen/Qwen2.5-7B-Instruct`, BF16)",
            "!python -B scripts/run_phase5_llm_fewshot.py \\",
            "    --model Qwen/Qwen2.5-7B-Instruct \\",
            "    --batch_size 8 \\",
            "    --datasets goemotions wos \\",
            "    --out_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase5",
        ]),
        code_cell([
            "# Cell 4 — Task 5B (~1.5-2h): 3-Seed `microsoft/deberta-v3-large` Aux Encoders (GoEmotions & WOS-46985)",
            "!python -B scripts/run_phase5_deberta_3seed.py \\",
            "    --seeds 42 43 44 \\",
            "    --datasets goemotions wos \\",
            "    --out_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase5",
        ]),
        code_cell([
            "# Cell 5 — Task 5C (~1.5-2h): Deep-Tree WOS-46985 (7->134) 3-Seed End-to-End Training",
            "!python -B scripts/run_phase5_wos_traintime.py \\",
            "    --modes Train_SemanticLoss Train_ForbiddenMass Train_BoundedAdd Train_EntGate Train_CHRG \\",
            "    --seeds 42 43 44 \\",
            "    --batch_size 32 --max_len 256 --epochs 4 --lr 3e-5 --num_workers 2 \\",
            "    --out_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase5",
        ]),
        code_cell([
            "# Cell 6 — Task 5D (~35-45 min): Real ASR Spoken SLU (`Speech-MASSIVE` ru-RU + `openai/whisper-small`)",
            "!python -B scripts/run_phase5_speech_massive_asr.py \\",
            "    --modes NoConst Train_BoundedAdd Train_EntGate Train_CHRG_TokOnly \\",
            "    --seeds 42 43 44 \\",
            "    --whisper_model openai/whisper-small \\",
            "    --batch_size 64 --epochs 6 --lr 3e-5 --num_workers 2 \\",
            "    --out_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase5",
        ]),
        code_cell([
            "# Cell 7 (~5 min): Unified Exact K=10 Evaluation & Paired Bootstraps -> phase5_master_summary.json",
            "!python -B scripts/run_phase5_eval_all.py \\",
            "    --p3_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase3 \\",
            "    --p5_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase5",
            "",
            "import json",
            "from pathlib import Path",
            "p5 = Path('/content/drive/MyDrive/kc_error_propagation_nlp/results/phase5')",
            "print('\\nSaved Phase 5 files on Drive:')",
            "for p in sorted(p5.glob('*')):",
            "    print(f'  {p.name} ({p.stat().st_size/1e6:.2f} MB)')",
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
