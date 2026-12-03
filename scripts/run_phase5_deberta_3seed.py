"""
Phase 5B — Multi-Seed (3 Seeds: 42, 43, 44) Heterogeneous `microsoft/deberta-v3-large` Aux Encoders
Eliminates the single-seed external encoder limitation on GoEmotions & WOS-46985.
Uses FP32 master weights + BF16 autocast (safe under transformers 5.x).

Resumable per (dataset, seed); saves `hetero_deberta_large_{ds}_s{seed}_aux.npz` to `--out_dir`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import env_paths  # noqa: E402, F401

import torch
from data_loaders import load_goemotions, load_wos46985
from run_phase35_hetero_and_llm import train_deberta_aux


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--datasets", nargs="+", default=["goemotions", "wos"], choices=["goemotions", "wos"])
    ap.add_argument("--backbone", type=str, default="microsoft/deberta-v3-large")
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "phase5"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if "goemotions" in args.datasets:
        (tr_x, tr_ya, _), (va_x, va_ya, _), (te_x, te_ya, _), _, _, _ = load_goemotions()
        for seed in args.seeds:
            tag = f"goemotions_s{seed}"
            train_deberta_aux(
                ds_name=tag,
                tr_x=tr_x, tr_ya=tr_ya, va_x=va_x, va_ya=va_ya, te_x=te_x, te_ya=te_ya,
                n_aux=7, max_len=80, batch_size=32, grad_accum=2, epochs=3, lr=1.5e-5,
                device=device, out_dir=out_dir, seed=seed, backbone=args.backbone,
            )

    if "wos" in args.datasets:
        (tr_x, tr_ya, _), (va_x, va_ya, _), (te_x, te_ya, _), _ = load_wos46985()
        for seed in args.seeds:
            tag = f"wos_s{seed}"
            train_deberta_aux(
                ds_name=tag,
                tr_x=tr_x, tr_ya=tr_ya, va_x=va_x, va_ya=va_ya, te_x=te_x, te_ya=te_ya,
                n_aux=7, max_len=256, batch_size=16, grad_accum=2, epochs=2, lr=1.5e-5,
                device=device, out_dir=out_dir, seed=seed, backbone=args.backbone,
            )


if __name__ == "__main__":
    main()
