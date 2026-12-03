"""
Builds the self-contained Colab L4 Phase 5.5 Polish Package:
  1. `colab_phase55_polish.ipynb` (3 modular, resumable GPU cells + Drive backup):
       - Cell 3 (~45-50 min): Task 5.5A — WOS-46985 3-Seed `NoConst` Exact Noise-Seed Alignment (seed=2026 & 2055)
       - Cell 4 (~35-45 min): Task 5.5B — `Qwen/Qwen2.5-14B-Instruct` 4-bit NF4 7-Shot Balanced LLM Prior (GoE & WOS)
       - Cell 5 (~35-40 min): Task 5.5C — Second Real-ASR Language (`Speech-MASSIVE de-DE` German + `Whisper-small`)
  2. `colab_phase55_bundle.zip` (all `src/`, `scripts/`, and `data/` files needed on Colab).
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "colab_phase55_polish.ipynb"
ZIP_PATH = ROOT / "colab_phase55_bundle.zip"


def md_cell(lines: list[str]) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [s + "\n" for s in lines]}


def code_cell(lines: list[str]) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [s + "\n" for s in lines]}


def build_notebook() -> dict:
    cells = [
        md_cell([
            "# Phase 5.5 — Final Main-Conference GPU Polish (Colab L4, ~2h Total)",
            "",
            "Three independent, resumable GPU cells — every `.npz` / `.json` is saved directly to Google Drive (`MyDrive/kc_error_propagation_nlp/results/phase55/`):",
            "- **Cell 3 (~45–50 min, Task 5.5A):** 3-seed `WOS-46985 NoConst` evaluated on BOTH `seed=2026` & `seed=2055` (100% eliminates the WOS E2E `eps=30%` noise-seed caveat).",
            "- **Cell 4 (~35–45 min, Task 5.5B):** `Qwen/Qwen2.5-14B-Instruct` (4-bit NF4, 7-shot balanced) on `GoEmotions` & `WOS-46985` (completes 3B → 7B → 14B scaling curve).",
            "- **Cell 5 (~35–40 min, Task 5.5C):** Second real-ASR language (`Speech-MASSIVE de-DE` German + `openai/whisper-small` + 12 `XLM-R` models; requires HF Read token in Cell 1 for gated `FBK-MT/Speech-MASSIVE-test`).",
        ]),
        code_cell([
            "# Cell 1 — Mount Google Drive, Check L4 GPU & Install Packages (bitsandbytes + soundfile/librosa)",
            "from google.colab import drive",
            "drive.mount('/content/drive')",
            "",
            "import os, getpass, torch",
            "print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')",
            "print('VRAM (GB):', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if torch.cuda.is_available() else 0)",
            "",
            "# Optional: enter HF Read Token ONLY if running Cell 5 (Speech-MASSIVE de-DE gated dataset).",
            "# Leave blank (just press Enter) if you are only running Cells 3 & 4.",
            "tok = getpass.getpass('HF Read Token (press Enter to skip if not running Cell 5): ').strip()",
            "if tok:",
            "    os.environ['HF_TOKEN'] = tok",
            "    print('HF_TOKEN set cleanly in runtime memory (not saved in notebook).')",
            "",
            "!pip -q install -U bitsandbytes accelerate soundfile librosa",
        ]),
        code_cell([
            "# Cell 2 — Unzip `colab_phase55_bundle.zip` & Pin Caches to /content",
            "import os, zipfile",
            "from pathlib import Path",
            "",
            "DRIVE_ROOT = Path('/content/drive/MyDrive/kc_error_propagation_nlp')",
            "BUNDLE = DRIVE_ROOT / 'colab_phase55_bundle.zip'",
            "WORK = Path('/content/kc_work_p55')",
            "WORK.mkdir(parents=True, exist_ok=True)",
            "assert BUNDLE.exists(), f'Missing {BUNDLE} — please upload colab_phase55_bundle.zip to MyDrive/kc_error_propagation_nlp/'",
            "",
            "with zipfile.ZipFile(BUNDLE, 'r') as zf:",
            "    zf.extractall(WORK)",
            "%cd /content/kc_work_p55",
            "",
            "os.environ['HF_HOME'] = '/content/hf_cache'",
            "os.environ['HF_DATASETS_CACHE'] = '/content/hf_cache/datasets'",
            "os.environ['HUGGINGFACE_HUB_CACHE'] = '/content/hf_cache/hub'",
            "(DRIVE_ROOT / 'results' / 'phase55').mkdir(parents=True, exist_ok=True)",
            "print('Workspace ready:', sorted(p.name for p in WORK.iterdir()))",
        ]),
        code_cell([
            "# Cell 3 — Task 5.5A (~45-50 min): WOS-46985 3-Seed NoConst Exact Noise-Seed Alignment (seed=2026 & 2055)",
            "!python -B scripts/run_phase55_wos_noconst_align.py \\",
            "    --seeds 42 43 44 \\",
            "    --batch_size 32 --max_len 256 --epochs 4 --lr 3e-5 --num_workers 2 \\",
            "    --out_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase55",
        ]),
        code_cell([
            "# Cell 4 — Task 5.5B (~35-45 min): Qwen2.5-14B-Instruct (4-bit NF4, 7-Shot Balanced) on GoEmotions & WOS",
            "!python -B scripts/run_phase55_llm_14b_7shot.py \\",
            "    --model Qwen/Qwen2.5-14B-Instruct \\",
            "    --batch_size 4 \\",
            "    --datasets goemotions wos \\",
            "    --out_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase55",
        ]),
        code_cell([
            "# Cell 5 — Task 5.5C (~35-40 min): Second Real-ASR Language (Speech-MASSIVE de-DE German + Whisper-small)",
            "# Requires HF_TOKEN set in Cell 1 (and Terms accepted on https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE-test)",
            "!python -B scripts/run_phase55_speech_massive_de.py \\",
            "    --modes NoConst Train_BoundedAdd Train_EntGate Train_CHRG_TokOnly \\",
            "    --seeds 42 43 44 \\",
            "    --whisper_model openai/whisper-small \\",
            "    --batch_size 64 --epochs 6 --lr 3e-5 --num_workers 2 \\",
            "    --out_dir /content/drive/MyDrive/kc_error_propagation_nlp/results/phase55",
        ]),
        code_cell([
            "# Cell 6 — Quick Inventory Check of All Saved Phase 5.5 Artifacts on Google Drive",
            "from pathlib import Path",
            "p55 = Path('/content/drive/MyDrive/kc_error_propagation_nlp/results/phase55')",
            "files = sorted(p55.glob('*'))",
            "print(f'Total Phase 5.5 files saved on Drive: {len(files)}')",
            "for f in files:",
            "    print(f'  {f.name:48s} ({f.stat().st_size / 1e6:.2f} MB)')",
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
