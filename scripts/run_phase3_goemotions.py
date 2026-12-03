"""
Phase 3 — Experiment 3: GoEmotions (7 Ekman -> 28 Fine Emotions)
  Part A: Unconstrained Dual-Head RoBERTa-base across 3 seeds (42, 43, 44) across 5 noise levels
  Part B: Training-Time Knowledge-Constrained Baselines across 3 seeds (42, 43, 44):
          Train_SemanticLoss, Train_ForbiddenMass, Train_BoundedAdd, Train_EntGate, Train_CHRG

Compatible with BOTH Local Windows (RTX 5060) and Google Colab (T4 / L4 / A100):
  - Loads dataset directly from `data/goemotions_*.parquet`
  - Auto-selects bf16 (5060/L4/A100) or fp16 + GradScaler (T4)
  - Resumable per mode & seed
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
import torch.nn.functional as F
from scipy.special import softmax
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from causal_engine import inject_aux_errors_multiclass, run_multiclass_causal_audit
from data_loaders import load_goemotions
from noise_and_graph import TextNoiseInjector, corrupt_knowledge_matrix

OUT_DIR = ROOT / "results" / "phase3"
BACKBONE = "roberta-base"
EPS_LIST = [0.0, 0.05, 0.10, 0.20, 0.30]
ALL_MODES = [
    "NoConst",
    "Train_SemanticLoss",
    "Train_ForbiddenMass",
    "Train_BoundedAdd",
    "Train_EntGate",
    "Train_CHRG",
]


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


class ConstrainedDualHeadEncoder(nn.Module):
    def __init__(self, backbone_name: str, n_aux: int, n_main: int, mode: str, M_clean: np.ndarray, dropout: float = 0.15):
        super().__init__()
        self.mode = mode
        self.encoder = load_pretrained_local_first(AutoModel, backbone_name)
        h = self.encoder.config.hidden_size
        self.norm = nn.LayerNorm(h)
        self.drop = nn.Dropout(dropout)
        self.aux_head = nn.Linear(h, n_aux)
        self.main_head = nn.Linear(h, n_main)
        self.register_buffer("M_buf", torch.tensor(M_clean, dtype=torch.float32))
        self.register_buffer("V_buf", torch.tensor((M_clean > 0.0).astype(np.float32), dtype=torch.float32))

    def raw_heads(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        h = self.drop(self.norm(pooled))
        return self.aux_head(h), self.main_head(h)

    def fuse(self, z_aux: torch.Tensor, z_main: torch.Tensor, M_t=None, V_t=None, pi_override=None) -> torch.Tensor:
        M_use = self.M_buf if M_t is None else M_t
        V_use = self.V_buf if V_t is None else V_t
        pi = F.softmax(z_aux, dim=-1) if pi_override is None else pi_override

        if self.mode in ("NoConst", "Train_SemanticLoss", "Train_ForbiddenMass"):
            return z_main
        prior = (pi @ M_use).clamp(min=1e-6, max=1.0)
        lp = torch.log(prior)
        if self.mode == "Train_BoundedAdd":
            return z_main + 1.25 * (pi @ M_use)
        elif self.mode == "Train_EntGate":
            p_c = pi.clamp(min=1e-8)
            ent = -(p_c * torch.log(p_c)).sum(dim=-1, keepdim=True) / np.log(pi.size(-1))
            g_ent = (1.0 - ent).clamp(0.0, 1.0)
            return z_main + g_ent * lp
        elif self.mode == "Train_CHRG":
            p_m = F.softmax(z_main.detach(), dim=-1)
            g_cmp = (p_m * (pi @ V_use)).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
            ind = prior / prior.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            m_mix = 0.5 * (p_m.clamp(min=1e-8) + ind.clamp(min=1e-8))
            kl1 = (p_m.clamp(min=1e-8) * torch.log(p_m.clamp(min=1e-8) / m_mix)).sum(dim=-1, keepdim=True)
            kl2 = (ind.clamp(min=1e-8) * torch.log(ind.clamp(min=1e-8) / m_mix)).sum(dim=-1, keepdim=True)
            g_jsd = (1.0 - 0.5 * (kl1 + kl2) / np.log(2.0)).clamp(0.0, 1.0)
            g_chrg = g_cmp * (0.5 + 0.5 * g_jsd)
            return z_main + g_chrg * lp
        raise ValueError(f"Unknown mode: {self.mode}")

    def compute_loss(self, z_aux, z_main, y_aux, y_main):
        z_out = self.fuse(z_aux, z_main)
        loss = F.cross_entropy(z_out, y_main) + 0.6 * F.cross_entropy(z_aux, y_aux)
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


@torch.no_grad()
def predict_raw_and_fused(model: ConstrainedDualHeadEncoder, texts, tokenizer, max_len: int, batch_size: int, device, amp_enabled: bool, amp_dtype):
    model.eval()
    za_all, zm_all, zf_all = [], [], []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[i:i + batch_size],
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            za, zm = model.raw_heads(enc["input_ids"], enc["attention_mask"])
            zf = model.fuse(za, zm)
        za_all.append(za.float().cpu().numpy())
        zm_all.append(zm.float().cpu().numpy())
        zf_all.append(zf.float().cpu().numpy())
    return np.concatenate(za_all, axis=0), np.concatenate(zm_all, axis=0), np.concatenate(zf_all, axis=0)


def eval_training_time_interventions(model: ConstrainedDualHeadEncoder, za, zm, y_aux, y_main, M_clean, seed: int, device) -> dict:
    p_aux = softmax(za.astype(np.float64), axis=1)
    za_t = torch.tensor(za, dtype=torch.float32, device=device)
    zm_t = torch.tensor(zm, dtype=torch.float32, device=device)

    def eval_cfg(pi_np, M_np, V_np) -> float:
        with torch.no_grad():
            pi_t = torch.tensor(pi_np, dtype=torch.float32, device=device)
            M_t = torch.tensor(M_np, dtype=torch.float32, device=device)
            V_t = torch.tensor(V_np, dtype=torch.float32, device=device)
            zf = model.fuse(za_t, zm_t, M_t=M_t, V_t=V_t, pi_override=pi_t).cpu().numpy()
        return round(100.0 * float(f1_score(y_main, np.argmax(zf, axis=1), average="macro", zero_division=0)), 2)

    V_clean = (M_clean > 0.0).astype(np.float64)
    out = {"aux_sweep": {}, "kb_sweep": {}}
    for lbl, er in [("oracle_0", 0.0), ("real", -1.0), ("err_20", 0.20), ("err_30", 0.30), ("err_50", 0.50), ("err_100", 1.0)]:
        pi_use = p_aux if er < 0 else inject_aux_errors_multiclass(p_aux, y_aux, er, seed=seed)
        out["aux_sweep"][lbl] = eval_cfg(pi_use, M_clean, V_clean)
    for lbl, m_mode, rate in [("clean_M", "clean", 0.0), ("drop_30", "drop", 0.30), ("drop_50", "drop", 0.50), ("noise_50", "noise", 0.50), ("wrong_rows_40", "wrong_rows", 0.40), ("permuted_M", "permute", 1.0)]:
        M_u, V_u = corrupt_knowledge_matrix(M_clean, m_mode, rate, seed=seed, row_normalize=True)
        out["kb_sweep"][lbl] = eval_cfg(p_aux, M_u, V_u)
    return out


def run_mode_seed(mode: str, seed: int, tr_pack, va_pack, te_pack, M_ef, tokenizer, injector, device, args, out_dir: Path):
    tag_mode = mode.lower()
    npz_path = out_dir / f"goemotions_{tag_mode}_s{seed}.npz"
    audit_path = out_dir / f"goemotions_{tag_mode}_s{seed}_audit.json"
    if npz_path.exists() and audit_path.exists():
        print(f"[GoEmotions {mode} s{seed}] Already exists, skipping.", flush=True)
        return

    amp_enabled, amp_dtype, use_scaler = get_amp_config(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    tr_x, tr_ye, tr_yf = tr_pack
    va_x, va_ye, va_yf = va_pack
    te_x, te_ye, te_yf = te_pack

    print(f"\n=== [GoEmotions | {mode} | Seed {seed}] Training {BACKBONE} (bs={args.batch_size}, ep={args.epochs}, dtype={amp_dtype}) ===", flush=True)
    set_seed(seed)
    model = ConstrainedDualHeadEncoder(BACKBONE, n_aux=7, n_main=28, mode=mode, M_clean=M_ef).to(device)
    ds = TextDualDataset(tr_x, tr_ye, tr_yf)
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
                za, zm = model.raw_heads(input_ids, attn)
                loss = model.compute_loss(za, zm, ya, ym)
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

        va_za, va_zm, va_zf = predict_raw_and_fused(model, va_x, tokenizer, args.max_len, 128, device, amp_enabled, amp_dtype)
        aux_acc = 100.0 * float(np.mean(np.argmax(va_za, axis=1) == va_ye))
        m_f1 = 100.0 * float(f1_score(va_yf, np.argmax(va_zf, axis=1), average="macro", zero_division=0))
        elapsed = time.perf_counter() - t0
        history.append({"epoch": ep, "loss": round(tot_loss / len(dl), 4), "val_aux_acc": round(aux_acc, 2), "val_main_mf1": round(m_f1, 2), "sec": round(elapsed, 1)})
        print(f"  [Ep {ep}/{args.epochs}] loss={tot_loss/len(dl):.4f} | val_aux_acc={aux_acc:.2f}% | val_main_mf1={m_f1:.2f}% ({elapsed:.1f}s)", flush=True)
        if m_f1 > best_score:
            best_score = m_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    va_za, va_zm, va_zf = predict_raw_and_fused(model, va_x, tokenizer, args.max_len, 128, device, amp_enabled, amp_dtype)

    npz_data = {
        "y_val_aux": va_ye, "y_val_main": va_yf,
        "val_za": va_za.astype(np.float32), "val_zm": va_zm.astype(np.float32), "val_zf": va_zf.astype(np.float32),
        "y_test_aux": te_ye, "y_test_main": te_yf, "M_clean": M_ef,
    }
    res_obj = {"mode": mode, "seed": seed, "history": history, "eps": {}}
    for eps in EPS_LIST:
        txts = te_x if eps == 0.0 else [injector.inject(t, eps, "en", i) for i, t in enumerate(te_x)]
        za, zm, zf = predict_raw_and_fused(model, txts, tokenizer, args.max_len, 128, device, amp_enabled, amp_dtype)
        tag = f"eps_{int(round(eps * 100)):02d}"
        npz_data[f"te_{tag}_za"] = za.astype(np.float32)
        npz_data[f"te_{tag}_zm"] = zm.astype(np.float32)
        npz_data[f"te_{tag}_zf"] = zf.astype(np.float32)

        aux_acc = round(100.0 * float(np.mean(np.argmax(za, axis=1) == te_ye)), 2)
        main_mf1 = round(100.0 * float(f1_score(te_yf, np.argmax(zf, axis=1), average="macro", zero_division=0)), 2)
        raw_mf1 = round(100.0 * float(f1_score(te_yf, np.argmax(zm, axis=1), average="macro", zero_division=0)), 2)
        inter = eval_training_time_interventions(model, za, zm, te_ye, te_yf, M_ef, seed, device)
        entry = {"aux_acc": aux_acc, "fused_macro_f1": main_mf1, "raw_macro_f1": raw_mf1, "interventions": inter}
        if mode == "NoConst":
            entry["full_audit"] = run_multiclass_causal_audit(za, zm, te_ye, te_yf, M_ef, gamma=1.0, alpha_add=1.25, seed=seed)
        res_obj["eps"][tag] = entry
        print(
            f"  [GoE {mode} s{seed} {tag}] AuxAcc={aux_acc:.2f}% FusedF1={main_mf1:.2f}% (RawF1={raw_mf1:.2f}%) | "
            f"AuxSweep ora={inter['aux_sweep']['oracle_0']} err30={inter['aux_sweep']['err_30']} err50={inter['aux_sweep']['err_50']} | "
            f"KBSweep drop50={inter['kb_sweep']['drop_50']} wrong40={inter['kb_sweep']['wrong_rows_40']} perm={inter['kb_sweep']['permuted_M']}",
            flush=True,
        )

    np.savez_compressed(npz_path, **npz_data)
    audit_path.write_text(json.dumps(res_obj, indent=2), encoding="utf-8")
    del model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", type=str, nargs="+", default=ALL_MODES)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--max_len", type=int, default=80)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default=str(OUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"=== Phase 3 GoEmotions ({args.modes}) on {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}) ===", flush=True)
    tokenizer = load_pretrained_local_first(AutoTokenizer, BACKBONE)
    injector = TextNoiseInjector(seed=2026)
    tr_pack, va_pack, te_pack, M_ef, ek_names, fine_names = load_goemotions()
    print(f"Loaded GoEmotions: train={len(tr_pack[0])}, val={len(va_pack[0])}, test={len(te_pack[0])}", flush=True)

    for mode in args.modes:
        for seed in args.seeds:
            run_mode_seed(mode, seed, tr_pack, va_pack, te_pack, M_ef, tokenizer, injector, device, args, out_dir)

    print("\n=== Phase 3 GoEmotions COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
