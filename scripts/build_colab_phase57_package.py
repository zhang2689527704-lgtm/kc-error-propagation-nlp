"""
Builds the self-contained Colab L4 Phase 5.7 Final Reviewer Controls Package:
  1. `colab_phase57_final_controls.ipynb` (3 modular, resumable GPU cells + Drive backup):
       - Cell 3 (~15-20 min, Task 5.7C): Qwen2.5-7B-Instruct (4-bit NF4, 7-shot balanced) on GoE & WOS
       - Cell 4 (~50-65 min, Task 5.7B): Speech-MASSIVE Native-ID Alignment + Dual-WER (whisper-large-v3 vs whisper-small)
       - Cell 5 (~60-75 min, Task 5.7A): BIO-CRF Baseline vs. CRF + BoundedAdd / EntGate / Tr-CHRG-Tok (MASSIVE en-US, 3 seeds)
  2. `colab_phase57_bundle.zip` (`src/`, `scripts/`, and `data/` files needed on Colab).
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "colab_phase57_final_controls.ipynb"
ZIP_PATH = ROOT / "colab_phase57_bundle.zip"


def md_cell(lines: list[str]) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [s + "\n" for s in lines]}


def code_cell(lines: list[str]) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [s + "\n" for s in lines]}


def build_notebook() -> dict:
    cells = [
        md_cell([
            "# Phase 5.7 — Final IEEE Access High-Impact Controls (Colab L4, ~2–2.5h Total)",
            "",
            "Three independent, 100%-resumable GPU cells — every `.npz` / `.json` is saved directly to Google Drive (`MyDrive/kc_error_propagation_nlp/results/phase57/`):",
            "- **Cell 3 (~15–20 min, Task 5.7C):** `Qwen/Qwen2.5-7B-Instruct` in **4-bit NF4** (7-shot balanced) on `GoEmotions` & `WOS-46985` — cleanly decouples 4-bit NF4 quantization from 7B → 14B scaling.",
            "- **Cell 4 (~50–65 min, Task 5.7B):** `Speech-MASSIVE` (`ru-RU` & `de-DE`) **Native `id` 1-to-1 Alignment** (zero text-lookup collisions) + **`openai/whisper-large-v3`** (low WER) vs. `openai/whisper-small` (high WER) dual-WER gradient evaluation across 3 seeds (`42–44`). *(Requires HF Read Token in Cell 1 for gated `FBK-MT/Speech-MASSIVE-test`.)*",
            "- **Cell 5 (~60–75 min, Task 5.7A):** **BIO-CRF Baseline Control** (`XLM-R + Linear-Chain CRF`: `NoConst_CRF`, `Train_BoundedAdd_CRF`, `Train_EntGate_CRF`, `Train_CHRG_TokOnly_CRF`, 3 seeds `42–44` on `MASSIVE en-US`) — proves gains & KB-drift immunity persist on top of exact Viterbi BIO transition constraints.",
        ]),
        code_cell([
            "# Cell 1 — Mount Google Drive, Check L4 GPU, Set Optional HF Token & Install Packages",
            "from google.colab import drive",
            "drive.mount('/content/drive')",
            "",
            "import os, getpass, torch",
            "print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')",
            "print('VRAM (GB):', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if torch.cuda.is_available() else 0)",
            "",
            "# Enter HF Read Token if running Cell 4 (gated FBK-MT/Speech-MASSIVE-test).",
            "# Leave blank (press Enter) if only running Cells 3 & 5.",
            "tok = getpass.getpass('HF Read Token (press Enter to skip if not running Cell 4): ').strip()",
            "if tok:",
            "    os.environ['HF_TOKEN'] = tok",
            "    print('HF_TOKEN set cleanly in runtime memory (not saved in notebook).')",
            "",
            "!pip -q install -U bitsandbytes accelerate soundfile librosa",
        ]),
        code_cell([
            "# Cell 2 — Unzip `colab_phase57_bundle.zip` & Pin Caches to /content",
            "import os, zipfile",
            "from pathlib import Path",
            "",
            "DRIVE_ROOT = Path('/content/drive/MyDrive/kc_error_propagation_nlp')",
            "BUNDLE = DRIVE_ROOT / 'colab_phase57_bundle.zip'",
            "WORK = Path('/content/kc_work_p57')",
            "WORK.mkdir(parents=True, exist_ok=True)",
            "assert BUNDLE.exists(), f'Missing {BUNDLE} — please check MyDrive/kc_error_propagation_nlp/'",
            "",
            "with zipfile.ZipFile(BUNDLE, 'r') as zf:",
            "    zf.extractall(WORK)",
            "%cd /content/kc_work_p57",
            "",
            "os.environ['HF_HOME'] = '/content/hf_cache'",
            "os.environ['HF_DATASETS_CACHE'] = '/content/hf_cache/datasets'",
            "os.environ['HUGGINGFACE_HUB_CACHE'] = '/content/hf_cache/hub'",
            "(DRIVE_ROOT / 'results' / 'phase57').mkdir(parents=True, exist_ok=True)",
            "print('Workspace ready:', sorted(p.name for p in WORK.iterdir()))",
        ]),
        code_cell([
            "# Cell 3 — Task 5.7C (~15-20 min): Matched-Precision Qwen2.5-7B-Instruct (4-bit NF4, 7-Shot) on GoEmotions & WOS",
            "!python -B scripts/run_phase57_qwen7b_nf4.py \\",
            "    --model Qwen/Qwen2.5-7B-Instruct \\",
            "    --batch_size 8 \\",
            "    --datasets goemotions wos \\",
            "    --out_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase57",
        ]),
        code_cell([
            "# Cell 4 — Task 5.7B (~50-65 min): Speech-MASSIVE Native-ID Alignment + Whisper-large-v3 vs Whisper-small (ru-RU & de-DE, 3 seeds)",
            "# Requires HF_TOKEN set in Cell 1 (FBK-MT/Speech-MASSIVE-test)",
            "!python -B scripts/run_phase57_speech_massive_v3.py \\",
            "    --locales ru-RU de-DE \\",
            "    --modes NoConst Train_BoundedAdd Train_EntGate Train_CHRG_TokOnly \\",
            "    --seeds 42 43 44 \\",
            "    --batch_size 64 --epochs 6 --lr 3e-5 --num_workers 2 \\",
            "    --out_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase57",
        ]),
        code_cell([
            "# Cell 5 — Task 5.7A (~60-75 min): BIO-CRF Baseline & CRF + Tr-CHRG-Tok on MASSIVE en-US (12 CRF models, 3 seeds)",
            "!python -B scripts/run_phase57_bio_crf.py \\",
            "    --modes NoConst_CRF Train_BoundedAdd_CRF Train_EntGate_CRF Train_CHRG_TokOnly_CRF \\",
            "    --seeds 42 43 44 \\",
            "    --batch_size 64 --epochs 6 --lr 3e-5 --crf_lr 5e-3 --num_workers 2 \\",
            "    --out_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase57",
        ]),
        code_cell([
            "# Cell 6 — Inventory Check of All Phase 5.7 Artifacts Saved on Google Drive",
            "from pathlib import Path",
            "p57 = Path('/content/drive/MyDrive/kc_error_propagation_nlp/results/phase57')",
            "files = sorted(p57.glob('*'))",
            "print(f'Total Phase 5.7 files saved on Drive: {len(files)} (expected 42: 2 LLM-NF4 + 4 Native-ID JSON + 24 Dual-WER + 12 CRF)')",
            "for f in files:",
            "    print(f'  {f.name:58s} ({f.stat().st_size / 1e6:.2f} MB)')",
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
