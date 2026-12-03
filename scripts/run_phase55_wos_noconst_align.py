"""
Phase 5.5A — Exact Noise-Seed Alignment for WOS-46985 End-to-End (`NoConst`, 3 Seeds: 42, 43, 44)
Trains 3-seed unconstrained `NoConst` on `WOS-46985` with EXACT Phase 5C hyperparameters
(`roberta-base`, max_len=256, bs=32, ep=4, lr=3e-5, lambda_aux=0.5, FP32 master + BF16)
and evaluates on BOTH `seed=2026` (Phase 3 verification) AND `seed=2055` (100% paired
sample-for-sample match with all 5 Phase 5C constrained WOS models!).

Saves `wos_noconst_aligned_s{seed}.npz` to `--out_dir` (~45-50 min total on L4).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import env_paths  # noqa: E402, F401
from env_paths import load_pretrained_local_first  # noqa: E402

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from data_loaders import load_wos46985
from noise_and_graph import TextNoiseInjector
from run_phase3_goemotions import (
    TextDualDataset,
    get_amp_config,
    make_collate,
    predict_raw_and_fused,
    set_seed,
)
from run_phase5_wos_traintime import WOSConstrainedEncoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "phase55"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype, use_scaler = get_amp_config(device)

    (tr_x, tr_ya, tr_ym), (va_x, va_ya, va_ym), (te_x, te_ya, te_ym), M_clean = load_wos46985()
    tokenizer = load_pretrained_local_first(AutoTokenizer, "roberta-base")
    inj_2026 = TextNoiseInjector(seed=2026)
    inj_2055 = TextNoiseInjector(seed=2025 + 30)
    te_x30_2026 = [inj_2026.inject(t, 0.30, "en", i) for i, t in enumerate(te_x)]
    te_x30_2055 = [inj_2055.inject(t, 0.30, "en", i) for i, t in enumerate(te_x)]

    for seed in args.seeds:
        npz_path = out_dir / f"wos_noconst_aligned_s{seed}.npz"
        if npz_path.exists():
            print(f"[Phase 5.5A WOS NoConst s{seed}] Already exists -> {npz_path}, skipping.", flush=True)
            continue

        print(f"\n=== [Phase 5.5A | WOS-46985 | NoConst Aligned | s{seed}] bs={args.batch_size}, ep={args.epochs} ===", flush=True)
        set_seed(seed)
        model = WOSConstrainedEncoder("roberta-base", n_aux=7, n_main=134, mode="NoConst", M_clean=M_clean).to(device)
        ds = TextDualDataset(tr_x, tr_ya, tr_ym)
        g = torch.Generator()
        g.manual_seed(seed)
        dl = DataLoader(
            ds, batch_size=args.batch_size, shuffle=True, generator=g,
            collate_fn=make_collate(tokenizer, args.max_len),
            num_workers=args.num_workers if sys.platform != "win32" else 0,
            pin_memory=(device.type == "cuda"),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        sched = get_cosine_schedule_with_warmup(opt, int(0.1 * len(dl) * args.epochs), len(dl) * args.epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        best_f1 = -1.0
        best_state = None
        t0 = time.perf_counter()

        for ep in range(1, args.epochs + 1):
            model.train()
            tot_loss = 0.0
            for batch in dl:
                ids = batch["input_ids"].to(device, non_blocking=True)
                attn = batch["attention_mask"].to(device, non_blocking=True)
                ya = batch["y_aux"].to(device, non_blocking=True)
                ym = batch["y_main"].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                    za, zm = model.raw_heads(ids, attn)
                    loss = model.compute_loss(za, zm, ya, ym)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss in WOS NoConst s{seed} ep={ep}")
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                tot_loss += float(loss.item())

            _, _, va_zf = predict_raw_and_fused(model, va_x, tokenizer, args.max_len, 128, device, amp_enabled, amp_dtype)
            vf1 = 100.0 * float(f1_score(va_ym, np.argmax(va_zf, 1), average="macro", zero_division=0))
            print(f"  [Ep {ep}/{args.epochs}] loss={tot_loss/len(dl):.4f} | val_f1={vf1:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
            if vf1 > best_f1:
                best_f1 = vf1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        va_za, va_zm, va_zf = predict_raw_and_fused(model, va_x, tokenizer, args.max_len, 128, device, amp_enabled, amp_dtype)
        te0_za, te0_zm, te0_zf = predict_raw_and_fused(model, te_x, tokenizer, args.max_len, 128, device, amp_enabled, amp_dtype)
        te26_za, te26_zm, te26_zf = predict_raw_and_fused(model, te_x30_2026, tokenizer, args.max_len, 128, device, amp_enabled, amp_dtype)
        te55_za, te55_zm, te55_zf = predict_raw_and_fused(model, te_x30_2055, tokenizer, args.max_len, 128, device, amp_enabled, amp_dtype)

        f0 = 100.0 * float(f1_score(te_ym, np.argmax(te0_zf, 1), average="macro", zero_division=0))
        f26 = 100.0 * float(f1_score(te_ym, np.argmax(te26_zf, 1), average="macro", zero_division=0))
        f55 = 100.0 * float(f1_score(te_ym, np.argmax(te55_zf, 1), average="macro", zero_division=0))
        print(f"  [DONE WOS NoConst s{seed}] clean={f0:.2f}% | eps30(seed=2026)={f26:.2f}% | eps30(seed=2055)={f55:.2f}%", flush=True)

        np.savez_compressed(
            npz_path,
            M_clean=M_clean.astype(np.float32),
            val_za=va_za.astype(np.float32), val_zm=va_zm.astype(np.float32),
            te_eps_00_za=te0_za.astype(np.float32), te_eps_00_zm=te0_zm.astype(np.float32),
            te_eps_30_2026_za=te26_za.astype(np.float32), te_eps_30_2026_zm=te26_zm.astype(np.float32),
            te_eps_30_2055_za=te55_za.astype(np.float32), te_eps_30_2055_zm=te55_zm.astype(np.float32),
            y_val_aux=va_ya, y_val_main=va_ym, y_test_aux=te_ya, y_test_main=te_ym,
        )
        del model
        torch.cuda.empty_cache()

    print("\n=== Phase 5.5A WOS NoConst Alignment COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
