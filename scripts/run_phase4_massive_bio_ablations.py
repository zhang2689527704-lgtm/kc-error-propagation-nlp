"""
Phase 4 — GPU Experiment G1: Complete MASSIVE en-US BIO End-to-End Baselines & Ablation (3 Seeds)
Fills the exact two gaps raised in peer review (R1-M5, R2-M2, R3-m5):
  1. Train_SemanticLoss   : token-level Semantic Loss on valid slot support pi @ V (3 seeds)
  2. Train_ForbiddenMass  : token-level Forbidden-Mass penalty on unsupported slots (3 seeds)
  3. Train_CHRG_TokOnly   : pure token-level structural compatibility gate g = tok_cmp
                            WITHOUT the (1 - 0.5 * tok_maxp) heuristic term (3 seeds)

Also runs BOTH entropy-preserving top-2 logit swap AND one-hot internal interventions
for complete fairness with EntGate. Forces FP32 master weights + BF16 autocast (transformers 5.x safe).
Resumable per mode & seed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import env_paths  # noqa: E402, F401
from env_paths import load_pretrained_local_first

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import softmax
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from bio_causal_engine import compute_span_f1
from causal_engine import inject_aux_errors_multiclass
from data_loaders import load_massive_bio
from noise_and_graph import TextNoiseInjector, corrupt_knowledge_matrix

OUT_DIR = ROOT / "results" / "phase4"
BACKBONE = "xlm-roberta-base"
MAX_SUBWORDS = 128
ALL_MODES = ["Train_SemanticLoss", "Train_ForbiddenMass", "Train_CHRG_TokOnly"]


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


def inject_aux_errors_entropy_preserving(z_aux: np.ndarray, y_aux: np.ndarray, error_rate: float, seed: int = 42) -> np.ndarray:
    """
    Entropy-preserving causal intervention do(p_aux):
    Swaps the logit at y_aux with the argmax (if currently wrong and desired correct) or
    with the runner-up wrong class (if currently correct and desired wrong).
    Preserves the EXACT multiset of logits per sample -> EXACT identical Shannon entropy H(pi)!
    """
    z = z_aux.astype(np.float64).copy()
    N = len(z)
    rng = np.random.default_rng(seed)
    n_wrong = int(round(error_rate * N))
    wrong_mask = np.zeros(N, dtype=bool)
    if n_wrong > 0:
        wrong_mask[rng.choice(N, size=n_wrong, replace=False)] = True

    preds = np.argmax(z, axis=1)
    for i in range(N):
        yi = int(y_aux[i])
        pi_hat = int(preds[i])
        if wrong_mask[i]:
            if pi_hat == yi:
                row = z[i].copy()
                row[yi] = -1e18
                ru = int(np.argmax(row))
                z[i, yi], z[i, ru] = z[i, ru], z[i, yi]
                if z[i, ru] <= z[i, yi]:
                    z[i, ru] = z[i, yi] + 1e-6
        else:
            if pi_hat != yi:
                z[i, yi], z[i, pi_hat] = z[i, pi_hat], z[i, yi]
                if z[i, yi] <= z[i, pi_hat]:
                    z[i, yi] = z[i, pi_hat] + 1e-6
    return softmax(z, axis=1)


class MassiveBIODataset(Dataset):
    def __init__(self, words_list: List[List[str]], y_intent: np.ndarray, y_bio: List[List[int]]):
        self.words_list = words_list
        self.y_intent = y_intent
        self.y_bio = y_bio

    def __len__(self):
        return len(self.words_list)

    def __getitem__(self, idx):
        return {"words": self.words_list[idx], "y_intent": int(self.y_intent[idx]), "y_bio": self.y_bio[idx]}


def make_bio_collate(tokenizer, max_subwords: int):
    def collate(batch):
        enc = tokenizer(
            [b["words"] for b in batch],
            is_split_into_words=True, truncation=True, padding=True,
            max_length=max_subwords, return_tensors="pt",
        )
        B, T = enc["input_ids"].shape
        labels = torch.full((B, T), -100, dtype=torch.long)
        for bi, b in enumerate(batch):
            wids = enc.word_ids(batch_index=bi)
            prev_w = None
            gold_bio = b["y_bio"]
            for ti, wid in enumerate(wids):
                if wid is not None and wid != prev_w and wid < len(gold_bio):
                    labels[bi, ti] = gold_bio[wid]
                prev_w = wid
        enc["y_intent"] = torch.tensor([b["y_intent"] for b in batch], dtype=torch.long)
        enc["y_bio_tok"] = labels
        return enc
    return collate


def slot_to_bio_tensor(slot_vals: torch.Tensor, o_val: float = 0.0) -> torch.Tensor:
    B, S = slot_vals.shape
    out = slot_vals.new_full((B, 1 + 2 * S), o_val)
    out[:, 1::2] = slot_vals
    out[:, 2::2] = slot_vals
    return out


class ConstrainedJointIntentSlotBIOExtra(nn.Module):
    def __init__(self, backbone_name: str, n_intents: int, n_bio_tags: int, mode: str, M_is: np.ndarray, dropout: float = 0.15):
        super().__init__()
        self.mode = mode
        self.encoder = load_pretrained_local_first(AutoModel, backbone_name).float()
        assert next(self.encoder.parameters()).dtype == torch.float32, "Trainable encoder must use FP32 master weights!"
        h = self.encoder.config.hidden_size
        self.norm_utt = nn.LayerNorm(h)
        self.norm_tok = nn.LayerNorm(h)
        self.drop = nn.Dropout(dropout)
        self.intent_head = nn.Linear(h, n_intents)
        self.slot_head = nn.Linear(h, n_bio_tags)

        row_max = np.clip(M_is.max(axis=1, keepdims=True), 1e-6, None)
        M_rel = np.clip(M_is / row_max, 0.0, 1.0).astype(np.float32)
        V_is = (M_is > 0.0).astype(np.float32)
        self.register_buffer("M_rel_buf", torch.tensor(M_rel, dtype=torch.float32))
        self.register_buffer("V_buf", torch.tensor(V_is, dtype=torch.float32))

    def raw_heads(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq = out.last_hidden_state.float()
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (seq * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return self.intent_head(self.drop(self.norm_utt(pooled))), self.slot_head(self.drop(self.norm_tok(seq)))

    def fuse_bio(self, z_int: torch.Tensor, z_tok: torch.Tensor, M_rel_t=None, V_t=None, pi_override=None) -> torch.Tensor:
        if self.mode in ("Train_SemanticLoss", "Train_ForbiddenMass"):
            return z_tok
        M_rel = self.M_rel_buf if M_rel_t is None else M_rel_t
        V = self.V_buf if V_t is None else V_t
        pi = F.softmax(z_int, dim=-1) if pi_override is None else pi_override
        rel_sup = (pi @ M_rel).clamp(min=1e-3, max=1.0)
        lp_bio = slot_to_bio_tensor(torch.log(rel_sup), o_val=0.0).unsqueeze(1)

        if self.mode == "Train_CHRG_TokOnly":
            # Pure token-level structural compatibility gate WITHOUT (1 - 0.5 * tok_maxp)
            p_tok = F.softmax(z_tok.detach(), dim=-1)
            q_slot = p_tok[:, :, 1::2] + p_tok[:, :, 2::2]
            q_ent = (1.0 - p_tok[:, :, 0]).clamp(min=0.0, max=1.0)
            sup_V = (pi @ V).clamp(min=0.0, max=1.0)
            tok_cmp = torch.einsum("bts,bs->bt", q_slot, sup_V) / q_ent.clamp(min=1e-6)
            tok_cmp = torch.where(q_ent < 0.20, torch.ones_like(tok_cmp), tok_cmp.clamp(0.0, 1.0))
            return z_tok + tok_cmp.unsqueeze(-1) * lp_bio
        raise ValueError(f"Unknown mode: {self.mode}")

    def compute_loss(self, z_int, z_tok, y_int, y_bio_tok):
        zf = self.fuse_bio(z_int, z_tok)
        ce_bio = F.cross_entropy(zf.reshape(-1, zf.size(-1)), y_bio_tok.reshape(-1), ignore_index=-100)
        ce_int = F.cross_entropy(z_int, y_int)
        loss = ce_bio + 0.6 * ce_int
        if self.mode in ("Train_SemanticLoss", "Train_ForbiddenMass"):
            valid_tok = (y_bio_tok != -100)
            if valid_tok.any():
                pi = F.softmax(z_int.detach(), dim=-1)
                sup_V_bio = slot_to_bio_tensor((pi @ self.V_buf).clamp(0.0, 1.0), o_val=1.0).unsqueeze(1)
                p_tok = F.softmax(z_tok, dim=-1)
                valid_mass = (p_tok * sup_V_bio).sum(dim=-1)[valid_tok].clamp(min=1e-6, max=1.0)
                if self.mode == "Train_SemanticLoss":
                    loss = loss + 0.35 * (-torch.log(valid_mass).mean())
                else:
                    forb_mass = (1.0 - valid_mass).mean()
                    loss = loss + 0.50 * forb_mass
        return loss


def pad_bio_gold(y_bio_list: List[List[int]], max_words: int):
    N = len(y_bio_list)
    arr = np.zeros((N, max_words), dtype=np.int16)
    lens = np.zeros(N, dtype=np.int16)
    for i, seq in enumerate(y_bio_list):
        L = min(len(seq), max_words)
        arr[i, :L] = seq[:L]
        lens[i] = L
    return arr, lens


@torch.no_grad()
def predict_word_raw_and_fused(model, words_list, tokenizer, n_bio: int, max_words: int, batch_size: int, device, amp_enabled, amp_dtype):
    model.eval()
    N = len(words_list)
    zi_all = []
    zw_raw = np.zeros((N, max_words, n_bio), dtype=np.float32)
    zw_fus = np.zeros((N, max_words, n_bio), dtype=np.float32)
    zw_raw[:, :, 0] = 10.0
    zw_fus[:, :, 0] = 10.0
    for start in range(0, N, batch_size):
        bw = words_list[start:start + batch_size]
        enc = tokenizer(bw, is_split_into_words=True, truncation=True, padding=True, max_length=MAX_SUBWORDS, return_tensors="pt")
        ids, attn = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            zi, zt = model.raw_heads(ids, attn)
            zf = model.fuse_bio(zi, zt)
        zi_all.append(zi.float().cpu().numpy())
        zt_np, zf_np = zt.float().cpu().numpy(), zf.float().cpu().numpy()
        for bi in range(len(bw)):
            wids = enc.word_ids(batch_index=bi)
            prev_w = None
            r = start + bi
            for ti, wid in enumerate(wids):
                if wid is not None and wid != prev_w and wid < max_words:
                    zw_raw[r, wid] = zt_np[bi, ti]
                    zw_fus[r, wid] = zf_np[bi, ti]
                prev_w = wid
    return np.concatenate(zi_all, axis=0), zw_raw, zw_fus


def eval_internal_interventions(model, zi, zw_raw, y_aux, y_bio, lens, M_is, bio_tags, seed: int, device) -> dict:
    p_aux = softmax(zi.astype(np.float64), axis=1)
    zi_t = torch.tensor(zi, dtype=torch.float32, device=device)
    zw_t = torch.tensor(zw_raw, dtype=torch.float32, device=device)
    V_clean = (M_is > 0.0).astype(np.float64)

    def eval_cfg(pi_np, M_np, V_np) -> float:
        rm = np.clip(M_np.max(axis=1, keepdims=True), 1e-6, None)
        M_rel = np.clip(M_np / rm, 0.0, 1.0)
        with torch.no_grad():
            pi_t = torch.tensor(pi_np, dtype=torch.float32, device=device)
            M_t = torch.tensor(M_rel, dtype=torch.float32, device=device)
            V_t = torch.tensor(V_np, dtype=torch.float32, device=device)
            zf = model.fuse_bio(zi_t, zw_t, M_rel_t=M_t, V_t=V_t, pi_override=pi_t).cpu().numpy()
        f1v, _ = compute_span_f1(np.argmax(zf, axis=-1), y_bio, lens, bio_tags)
        return round(f1v, 2)

    out = {"aux_sweep_onehot": {}, "aux_sweep_entpres": {}, "kb_sweep": {}}
    for lbl, er in [("oracle_0", 0.0), ("real", -1.0), ("err_30", 0.30), ("err_50", 0.50), ("err_100", 1.0)]:
        pi_oh = p_aux if er < 0 else inject_aux_errors_multiclass(p_aux, y_aux, er, seed=seed)
        pi_ep = p_aux if er < 0 else inject_aux_errors_entropy_preserving(zi, y_aux, er, seed=seed)
        out["aux_sweep_onehot"][lbl] = eval_cfg(pi_oh, M_is, V_clean)
        out["aux_sweep_entpres"][lbl] = eval_cfg(pi_ep, M_is, V_clean)
    for lbl, m_mode, rate in [("clean_M", "clean", 0.0), ("drop_50", "drop", 0.50), ("noise_50", "noise", 0.50), ("wrong_rows_40", "wrong_rows", 0.40), ("permuted_M", "permute", 1.0)]:
        M_u, V_u = corrupt_knowledge_matrix(M_is, m_mode, rate, seed=seed, row_normalize=False)
        out["kb_sweep"][lbl] = eval_cfg(p_aux, M_u, V_u)
    return out


def run_mode_seed(mode: str, seed: int, tr_pack, va_pack, te_pack, M_is, intents, bio_tags, tokenizer, injector, device, args, out_dir: Path):
    tag = mode.lower()
    audit_path = out_dir / f"massive_en_bio_{tag}_s{seed}_audit.json"
    npz_path = out_dir / f"massive_en_bio_{tag}_s{seed}.npz"
    if audit_path.exists() and npz_path.exists():
        print(f"[Phase4 MASSIVE EN {mode} s{seed}] Already exists, skipping.", flush=True)
        return

    amp_enabled, amp_dtype, use_scaler = get_amp_config(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    tr_w, tr_yi, tr_yb, _ = tr_pack
    va_w, va_yi, va_yb, _ = va_pack
    te_w, te_yi, te_yb, _ = te_pack

    max_w_va = max(len(w) for w in va_w)
    max_w_te = max(len(w) for w in te_w)
    va_y_arr, va_lens = pad_bio_gold(va_yb, max_w_va)
    te_y_arr, te_lens = pad_bio_gold(te_yb, max_w_te)

    print(f"\n=== [Phase4 MASSIVE en-US BIO | {mode} | Seed {seed}] Training {BACKBONE} (bs={args.batch_size}, ep={args.epochs}) ===", flush=True)
    set_seed(seed)
    model = ConstrainedJointIntentSlotBIOExtra(BACKBONE, len(intents), len(bio_tags), mode=mode, M_is=M_is).to(device)
    ds = MassiveBIODataset(tr_w, tr_yi, tr_yb)
    g = torch.Generator()
    g.manual_seed(seed)
    n_workers = args.num_workers if (device.type == "cuda" and sys.platform != "win32") else 0
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, generator=g, collate_fn=make_bio_collate(tokenizer, MAX_SUBWORDS), num_workers=n_workers, pin_memory=(device.type == "cuda"))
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
            ids = batch["input_ids"].to(device, non_blocking=True)
            attn = batch["attention_mask"].to(device, non_blocking=True)
            yi = batch["y_intent"].to(device, non_blocking=True)
            yb = batch["y_bio_tok"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                zi, zt = model.raw_heads(ids, attn)
                loss = model.compute_loss(zi, zt, yi, yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {mode} s{seed} ep={ep}!")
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

        va_zi, _, va_zf = predict_word_raw_and_fused(model, va_w, tokenizer, len(bio_tags), max_w_va, 128, device, amp_enabled, amp_dtype)
        int_acc = 100.0 * float(np.mean(np.argmax(va_zi, axis=1) == va_yi))
        slot_f1, _ = compute_span_f1(np.argmax(va_zf, axis=-1), va_y_arr, va_lens, bio_tags)
        elapsed = time.perf_counter() - t0
        history.append({"epoch": ep, "loss": round(tot_loss / len(dl), 4), "val_intent_acc": round(int_acc, 2), "val_slot_f1": round(slot_f1, 2), "sec": round(elapsed, 1)})
        print(f"  [Ep {ep}/{args.epochs}] loss={tot_loss/len(dl):.4f} | val_int_acc={int_acc:.2f}% | val_slot_F1={slot_f1:.2f}% ({elapsed:.1f}s)", flush=True)
        comb = slot_f1 + 0.15 * int_acc
        if comb > best_score:
            best_score = comb
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    res_obj = {"mode": mode, "seed": seed, "history": history, "eps": {}}
    npz_data = {"y_test_aux": te_yi, "y_test_bio": te_y_arr, "test_lens": te_lens, "M_clean": M_is, "bio_tags": np.array(bio_tags)}

    for eps in [0.0, 0.30]:
        w_eval = te_w if eps == 0.0 else [injector.inject_words(w, eps, lang="en", sample_idx=i) for i, w in enumerate(te_w)]
        zi, zw_raw, zw_fus = predict_word_raw_and_fused(model, w_eval, tokenizer, len(bio_tags), max_w_te, 128, device, amp_enabled, amp_dtype)
        et = f"eps_{int(round(eps * 100)):02d}"
        npz_data[f"te_{et}_za"] = zi.astype(np.float32)
        npz_data[f"te_{et}_zbio_raw"] = zw_raw.astype(np.float16)
        npz_data[f"te_{et}_zbio_fus"] = zw_fus.astype(np.float16)

        int_acc = round(100.0 * float(np.mean(np.argmax(zi, axis=1) == te_yi)), 2)
        fus_f1 = round(compute_span_f1(np.argmax(zw_fus, axis=-1), te_y_arr, te_lens, bio_tags)[0], 2)
        raw_f1 = round(compute_span_f1(np.argmax(zw_raw, axis=-1), te_y_arr, te_lens, bio_tags)[0], 2)
        inter = eval_internal_interventions(model, zi, zw_raw, te_yi, te_y_arr, te_lens, M_is, bio_tags, seed, device)
        res_obj["eps"][et] = {"aux_acc": int_acc, "fused_entity_f1": fus_f1, "raw_entity_f1": raw_f1, "interventions": inter}
        print(
            f"  [MASSIVE {mode} s{seed} {et}] IntAcc={int_acc:.2f}% FusF1={fus_f1:.2f}% | "
            f"ora0_ep={inter['aux_sweep_entpres']['oracle_0']} err50_ep={inter['aux_sweep_entpres']['err_50']} | "
            f"drop50={inter['kb_sweep']['drop_50']} wrong40={inter['kb_sweep']['wrong_rows_40']} perm={inter['kb_sweep']['permuted_M']}",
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
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--out_dir", type=str, default=str(OUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f"=== Phase 4 MASSIVE en-US BIO Extra Baselines & Ablation ({args.modes}) on {device} ===", flush=True)
    tokenizer = load_pretrained_local_first(AutoTokenizer, BACKBONE)
    injector = TextNoiseInjector(seed=2026)
    tr_pack, va_pack, te_pack, M_is, intents, slots, bio_tags = load_massive_bio("en-US")

    for mode in args.modes:
        for seed in args.seeds:
            run_mode_seed(mode, seed, tr_pack, va_pack, te_pack, M_is, intents, bio_tags, tokenizer, injector, device, args, out_dir)

    print("\n=== Phase 4 MASSIVE BIO Ablations COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
