"""
Phase 5C — Deep-Tree WOS-46985 (7 -> 134) End-to-End Constrained Training (3 Seeds: 42, 43, 44)
Trains all 5 constrained architectures (`Train_SemanticLoss`, `Train_ForbiddenMass`,
`Train_BoundedAdd`, `Train_EntGate`, `Train_CHRG`) with `roberta-base` matching Phase 3 WOS
unconstrained `NoConst` hyperparameters (`max_len=256, bs=32, epochs=4, lr=3e-5, lambda_a=0.5`).

Resumable per (mode, seed); saves `wos_{mode}_s{seed}.npz` to `--out_dir`.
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
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from data_loaders import load_wos46985
from noise_and_graph import TextNoiseInjector
from run_phase3_goemotions import (
    ConstrainedDualHeadEncoder,
    TextDualDataset,
    get_amp_config,
    make_collate,
    predict_raw_and_fused,
    set_seed,
)

ALL_WOS_MODES = [
    "Train_SemanticLoss",
    "Train_ForbiddenMass",
    "Train_BoundedAdd",
    "Train_EntGate",
    "Train_CHRG",
]


class WOSConstrainedEncoder(ConstrainedDualHeadEncoder):
    """Exact WOS-46985 variant (lambda_aux = 0.5 matching Phase 3 NoConst, FP32 master weights)."""
    def __init__(self, backbone_name: str, n_aux: int, n_main: int, mode: str, M_clean: np.ndarray, dropout: float = 0.15):
        super().__init__(backbone_name, n_aux, n_main, mode, M_clean, dropout)
        self.encoder = self.encoder.float()

    def compute_loss(self, z_aux, z_main, y_aux, y_main):
        z_out = self.fuse(z_aux, z_main)
        loss = F.cross_entropy(z_out, y_main) + 0.5 * F.cross_entropy(z_aux, y_aux)
        if self.mode == "Train_SemanticLoss":
            pi = F.softmax(z_aux.detach(), dim=-1)
            pm = F.softmax(z_main, dim=-1)
            valid_mass = (pm * (pi @ self.V_buf)).sum(dim=-1).clamp(min=1e-6, max=1.0)
            loss = loss + 0.35 * (-torch.log(valid_mass).mean())
        elif self.mode == "Train_ForbiddenMass":
            pi = F.softmax(z_aux.detach(), dim=-1)
            pm = F.softmax(z_main, dim=-1)
            forb_mass = (pm * (1.0 - (pi @ self.V_buf).clamp(0.0, 1.0))).sum(dim=-1)
            loss = loss + 0.50 * forb_mass.mean()
        return loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=ALL_WOS_MODES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "phase5"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype, use_scaler = get_amp_config(device)

    (tr_x, tr_ya, tr_ym), (va_x, va_ya, va_ym), (te_x, te_ya, te_ym), M_clean = load_wos46985()
    tokenizer = load_pretrained_local_first(AutoTokenizer, "roberta-base")
    injector = TextNoiseInjector(seed=2025 + 30)
    te_x30 = [injector.inject(t, 0.30, "en", i) for i, t in enumerate(te_x)]

    for mode in args.modes:
        for seed in args.seeds:
            npz_path = out_dir / f"wos_{mode.lower()}_s{seed}.npz"
            if npz_path.exists():
                print(f"[WOS {mode} s{seed}] Already exists, skipping.", flush=True)
                continue

            print(f"\n=== [Phase 5C | WOS-46985 | {mode} | s{seed}] bs={args.batch_size}, ep={args.epochs}, dtype={amp_dtype} ===", flush=True)
            set_seed(seed)
            model = WOSConstrainedEncoder("roberta-base", n_aux=7, n_main=134, mode=mode, M_clean=M_clean).to(device)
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
                        raise RuntimeError(f"Non-finite loss in WOS {mode} s{seed} ep={ep}!")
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

                _, _, va_zf = predict_raw_and_fused(model, va_x, tokenizer, args.max_len, args.batch_size * 2, device, amp_enabled, amp_dtype)
                vf1 = 100.0 * float(f1_score(va_ym, np.argmax(va_zf, 1), average="macro", zero_division=0))
                print(f"  [Ep {ep}/{args.epochs}] loss={tot_loss/len(dl):.4f} | val_macro_f1={vf1:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
                if vf1 > best_f1:
                    best_f1 = vf1
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            model.load_state_dict(best_state)
            va_za, va_zm, va_zf = predict_raw_and_fused(model, va_x, tokenizer, args.max_len, args.batch_size * 2, device, amp_enabled, amp_dtype)
            te0_za, te0_zm, te0_zf = predict_raw_and_fused(model, te_x, tokenizer, args.max_len, args.batch_size * 2, device, amp_enabled, amp_dtype)
            te30_za, te30_zm, te30_zf = predict_raw_and_fused(model, te_x30, tokenizer, args.max_len, args.batch_size * 2, device, amp_enabled, amp_dtype)

            f1_0 = 100.0 * float(f1_score(te_ym, np.argmax(te0_zf, 1), average="macro", zero_division=0))
            f1_30 = 100.0 * float(f1_score(te_ym, np.argmax(te30_zf, 1), average="macro", zero_division=0))
            print(f"  [DONE WOS {mode} s{seed}] te0_f1={f1_0:.2f}% | te30_f1={f1_30:.2f}%", flush=True)

            np.savez_compressed(
                npz_path,
                M_clean=M_clean.astype(np.float32),
                val_za=va_za.astype(np.float32), val_zm=va_zm.astype(np.float32), val_zf=va_zf.astype(np.float32),
                te_eps_00_za=te0_za.astype(np.float32), te_eps_00_zm=te0_zm.astype(np.float32), te_eps_00_zf=te0_zf.astype(np.float32),
                te_eps_30_za=te30_za.astype(np.float32), te_eps_30_zm=te30_zm.astype(np.float32), te_eps_30_zf=te30_zf.astype(np.float32),
                y_val_aux=va_ya, y_val_main=va_ym, y_test_aux=te_ya, y_test_main=te_ym,
            )
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
