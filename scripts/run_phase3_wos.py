"""
Phase 3 — Experiment 1: WOS-46985 (Strict-Tree Control: 7 L1 Domains -> 134 Subfields)
Trains Dual-Head Unconstrained RoBERTa-base across 3 seeds (42, 43, 44).
Compatible with BOTH Local Windows (RTX 5060) and Google Colab (T4 / L4 / A100):
  - Loads dataset directly from `data/wos46985_train.parquet`
  - Auto-selects bf16 (Ampere/Ada/Blackwell: 5060/L4/A100) or fp16 + GradScaler (T4)
  - Resumable per seed (skips existing `.npz`)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import env_paths  # noqa: E402, F401
from env_paths import load_pretrained_local_first

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from causal_engine import run_multiclass_causal_audit
from data_loaders import load_wos46985
from noise_and_graph import TextNoiseInjector

OUT_DIR = ROOT / "results" / "phase3"
BACKBONE = "roberta-base"
EPS_LIST = [0.0, 0.05, 0.10, 0.20, 0.30]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_amp_config(device: torch.device):
    if device.type != "cuda":
        return False, torch.float32, False
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


class TextDualDataset(Dataset):
    def __init__(self, texts, y_aux, y_main):
        self.texts = list(texts)
        self.y_aux = np.asarray(y_aux, dtype=np.int64)
        self.y_main = np.asarray(y_main, dtype=np.int64)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {"text": self.texts[idx], "y_aux": int(self.y_aux[idx]), "y_main": int(self.y_main[idx])}


def make_collate(tokenizer, max_len: int):
    def collate(batch):
        enc = tokenizer(
            [b["text"] for b in batch],
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        )
        enc["y_aux"] = torch.tensor([b["y_aux"] for b in batch], dtype=torch.long)
        enc["y_main"] = torch.tensor([b["y_main"] for b in batch], dtype=torch.long)
        return enc
    return collate


class DualHeadEncoder(nn.Module):
    def __init__(self, backbone_name: str, n_aux: int, n_main: int, dropout: float = 0.15):
        super().__init__()
        self.encoder = load_pretrained_local_first(AutoModel, backbone_name)
        h = self.encoder.config.hidden_size
        self.norm = nn.LayerNorm(h)
        self.drop = nn.Dropout(dropout)
        self.aux_head = nn.Linear(h, n_aux)
        self.main_head = nn.Linear(h, n_main)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        h = self.drop(self.norm(pooled))
        return self.aux_head(h), self.main_head(h)


@torch.no_grad()
def predict_logits(model, texts, tokenizer, max_len: int, batch_size: int, device, amp_enabled: bool, amp_dtype):
    model.eval()
    za_all, zm_all = [], []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[i:i + batch_size],
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            za, zm = model(enc["input_ids"], enc["attention_mask"])
        za_all.append(za.float().cpu().numpy())
        zm_all.append(zm.float().cpu().numpy())
    return np.concatenate(za_all, axis=0), np.concatenate(zm_all, axis=0)


def train_one_seed(seed, tr_pack, va_pack, te_pack, M_clean, tokenizer, injector, device, args, out_dir: Path):
    npz_path = out_dir / f"wos_roberta_s{seed}.npz"
    if npz_path.exists():
        print(f"[WOS s{seed}] Already exists -> {npz_path}, skipping.", flush=True)
        return

    amp_enabled, amp_dtype, use_scaler = get_amp_config(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    tr_x, tr_ya, tr_ym = tr_pack
    va_x, va_ya, va_ym = va_pack
    te_x, te_ya, te_ym = te_pack

    print(
        f"\n=== [WOS-46985 | Seed {seed}] Training {BACKBONE} (max_len={args.max_len}, bs={args.batch_size}, ep={args.epochs}, dtype={amp_dtype}) ===",
        flush=True,
    )
    set_seed(seed)
    model = DualHeadEncoder(BACKBONE, n_aux=7, n_main=134).to(device)
    ds = TextDualDataset(tr_x, tr_ya, tr_ym)
    g = torch.Generator()
    g.manual_seed(seed)
    dl = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, generator=g,
        collate_fn=make_collate(tokenizer, args.max_len),
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(dl) * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    ce_aux = nn.CrossEntropyLoss()
    ce_main = nn.CrossEntropyLoss()

    best_score = -1.0
    best_state = None
    history = []
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for batch in dl:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attn = batch["attention_mask"].to(device, non_blocking=True)
            ya = batch["y_aux"].to(device, non_blocking=True)
            ym = batch["y_main"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                za, zm = model(input_ids, attn)
                loss = ce_main(zm, ym) + 0.5 * ce_aux(za, ya)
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

        va_za, va_zm = predict_logits(model, va_x, tokenizer, args.max_len, 128, device, amp_enabled, amp_dtype)
        aux_acc = 100.0 * float(np.mean(np.argmax(va_za, axis=1) == va_ya))
        main_acc = 100.0 * float(np.mean(np.argmax(va_zm, axis=1) == va_ym))
        main_mf1 = 100.0 * float(f1_score(va_ym, np.argmax(va_zm, axis=1), average="macro", zero_division=0))
        elapsed = time.perf_counter() - t0
        history.append({"epoch": ep, "loss": round(tot_loss / len(dl), 4), "val_aux_acc": round(aux_acc, 2), "val_main_acc": round(main_acc, 2), "val_main_mf1": round(main_mf1, 2), "sec": round(elapsed, 1)})
        print(f"  [Ep {ep}/{args.epochs}] loss={tot_loss/len(dl):.4f} | val_aux_acc={aux_acc:.2f}% | val_main_acc={main_acc:.2f}% | val_main_mf1={main_mf1:.2f}% ({elapsed:.1f}s)", flush=True)
        if main_mf1 > best_score:
            best_score = main_mf1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    va_za, va_zm = predict_logits(model, va_x, tokenizer, args.max_len, 128, device, amp_enabled, amp_dtype)
    npz_data = {
        "y_val_aux": va_ya, "y_val_main": va_ym, "val_za": va_za.astype(np.float32), "val_zm": va_zm.astype(np.float32),
        "y_test_aux": te_ya, "y_test_main": te_ym, "M_clean": M_clean,
    }
    seed_audit = {"seed": seed, "history": history, "eps": {}}
    for eps in EPS_LIST:
        txts = te_x if eps == 0.0 else [injector.inject(t, eps, "en", i) for i, t in enumerate(te_x)]
        za, zm = predict_logits(model, txts, tokenizer, args.max_len, 128, device, amp_enabled, amp_dtype)
        tag = f"eps_{int(round(eps * 100)):02d}"
        npz_data[f"te_{tag}_za"] = za.astype(np.float32)
        npz_data[f"te_{tag}_zm"] = zm.astype(np.float32)
        audit = run_multiclass_causal_audit(za, zm, te_ya, te_ym, M_clean, gamma=1.0, alpha_add=1.25, seed=seed)
        seed_audit["eps"][tag] = audit
        ps = audit["pool_stats"]
        ra = audit["reliability_audit"]
        print(
            f"  [WOS s{seed} {tag}] AuxAcc={ps['aux_acc']:.2f}% MainF1={ps['main_macro_f1']:.2f}% SharedErr={ps['shared_err_share_of_main_err_pct']}% | "
            f"HC>=0.8={ra['hc_aux_err_ge_080_pct']}% | FlipAUROC Ent={ra['auroc_flip_helpful_vs_harmful']['aux_neg_ent']} vs Compat={ra['auroc_flip_helpful_vs_harmful']['chrg_compat_V']} | "
            f"Drop50 Fix={audit['kb_quality_sweep']['drop_50']['LogBarrier_Fix']} CHRG={audit['kb_quality_sweep']['drop_50']['CHRG_Compat']} | "
            f"Wrong40 Fix={audit['kb_quality_sweep']['wrong_rows_40']['LogBarrier_Fix']} Ent={audit['kb_quality_sweep']['wrong_rows_40']['EntGate']} CHRG={audit['kb_quality_sweep']['wrong_rows_40']['CHRG_Compat']}",
            flush=True,
        )

    np.savez_compressed(npz_path, **npz_data)
    (out_dir / f"wos_roberta_s{seed}_audit.json").write_text(json.dumps(seed_audit, indent=2), encoding="utf-8")
    del model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default=str(OUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"=== Phase 3 WOS-46985 on {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}) ===", flush=True)
    tokenizer = load_pretrained_local_first(AutoTokenizer, BACKBONE)
    injector = TextNoiseInjector(seed=2026)
    tr_pack, va_pack, te_pack, M_clean = load_wos46985()
    print(f"Loaded WOS-46985: train={len(tr_pack[0])}, val={len(va_pack[0])}, test={len(te_pack[0])}, M={M_clean.shape}", flush=True)
    for seed in args.seeds:
        train_one_seed(seed, tr_pack, va_pack, te_pack, M_clean, tokenizer, injector, device, args, out_dir)
    print("\n=== Phase 3 WOS-46985 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
