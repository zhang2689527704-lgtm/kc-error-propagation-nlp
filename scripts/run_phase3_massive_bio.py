"""
Phase 3 — Experiment 2: MASSIVE (en-US & ru-RU) Upgraded to Token-Level BIO Slot Filling
Backbone: xlm-roberta-base (multilingual)
Task: 60 Intents (Aux) <-> 55 EN / 54 RU Slot Types in word-level BIO format (111 / 109 tags)
Compatible with BOTH Local Windows (RTX 5060) and Google Colab (T4 / L4 / A100):
  - Loads dataset directly from `data/massive_{loc}_*.parquet`
  - Auto-selects bf16 (5060/L4/A100) or fp16 + GradScaler (T4)
  - Resumable per locale & seed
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
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from bio_causal_engine import compute_span_f1, run_bio_causal_audit
from chrg_calibrated import BioCHRGCalib
from data_loaders import load_massive_bio
from noise_and_graph import TextNoiseInjector

OUT_DIR = ROOT / "results" / "phase3"
BACKBONE = "xlm-roberta-base"
EPS_LIST = [0.0, 0.05, 0.10, 0.20, 0.30]
MAX_SUBWORDS = 128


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


class MassiveBIODataset(Dataset):
    def __init__(self, words_list: List[List[str]], y_intent: np.ndarray, y_bio: List[List[int]]):
        self.words_list = words_list
        self.y_intent = y_intent
        self.y_bio = y_bio

    def __len__(self):
        return len(self.words_list)

    def __getitem__(self, idx):
        return {
            "words": self.words_list[idx],
            "y_intent": int(self.y_intent[idx]),
            "y_bio": self.y_bio[idx],
        }


def make_bio_collate(tokenizer, max_subwords: int):
    def collate(batch):
        words_batch = [b["words"] for b in batch]
        enc = tokenizer(
            words_batch,
            is_split_into_words=True,
            truncation=True,
            padding=True,
            max_length=max_subwords,
            return_tensors="pt",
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


class JointIntentSlotBIO(nn.Module):
    def __init__(self, backbone_name: str, n_intents: int, n_bio_tags: int, dropout: float = 0.15):
        super().__init__()
        self.encoder = load_pretrained_local_first(AutoModel, backbone_name)
        h = self.encoder.config.hidden_size
        self.norm_utt = nn.LayerNorm(h)
        self.norm_tok = nn.LayerNorm(h)
        self.drop = nn.Dropout(dropout)
        self.intent_head = nn.Linear(h, n_intents)
        self.slot_head = nn.Linear(h, n_bio_tags)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq = out.last_hidden_state.float()
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (seq * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        z_int = self.intent_head(self.drop(self.norm_utt(pooled)))
        z_tok = self.slot_head(self.drop(self.norm_tok(seq)))
        return z_int, z_tok


@torch.no_grad()
def predict_word_logits(
    model: JointIntentSlotBIO,
    words_list: List[List[str]],
    tokenizer,
    n_bio_tags: int,
    max_words: int,
    max_subwords: int,
    batch_size: int,
    device,
    amp_enabled: bool,
    amp_dtype,
):
    model.eval()
    N = len(words_list)
    z_int_all = []
    z_word = np.zeros((N, max_words, n_bio_tags), dtype=np.float32)
    z_word[:, :, 0] = 10.0

    for start in range(0, N, batch_size):
        batch_words = words_list[start:start + batch_size]
        enc = tokenizer(
            batch_words,
            is_split_into_words=True,
            truncation=True,
            padding=True,
            max_length=max_subwords,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            zi, zt = model(input_ids, attn)
        z_int_all.append(zi.float().cpu().numpy())
        zt_np = zt.float().cpu().numpy()

        for bi in range(len(batch_words)):
            wids = enc.word_ids(batch_index=bi)
            prev_w = None
            row_idx = start + bi
            for ti, wid in enumerate(wids):
                if wid is not None and wid != prev_w and wid < max_words:
                    z_word[row_idx, wid] = zt_np[bi, ti]
                prev_w = wid

    return np.concatenate(z_int_all, axis=0), z_word


def pad_bio_gold(y_bio_list: List[List[int]], max_words: int):
    N = len(y_bio_list)
    arr = np.zeros((N, max_words), dtype=np.int16)
    lens = np.zeros(N, dtype=np.int16)
    for i, seq in enumerate(y_bio_list):
        L = min(len(seq), max_words)
        arr[i, :L] = seq[:L]
        lens[i] = L
    return arr, lens


def train_one_locale_seed(locale: str, seed: int, tr_pack, va_pack, te_pack, M_is, intents, slots, bio_tags, tokenizer, injector, device, args, out_dir: Path):
    loc_tag = locale.lower().replace("-", "_")
    npz_path = out_dir / f"massive_{loc_tag}_bio_xlmr_s{seed}.npz"
    if npz_path.exists():
        print(f"[MASSIVE {locale} s{seed}] Already exists -> {npz_path}, skipping.", flush=True)
        return

    amp_enabled, amp_dtype, use_scaler = get_amp_config(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    tr_w, tr_yi, tr_yb, _ = tr_pack
    va_w, va_yi, va_yb, _ = va_pack
    te_w, te_yi, te_yb, _ = te_pack
    lang = "ru" if locale.startswith("ru") else "en"

    max_words_va = max(len(w) for w in va_w)
    max_words_te = max(len(w) for w in te_w)
    va_y_arr, va_lens = pad_bio_gold(va_yb, max_words_va)
    te_y_arr, te_lens = pad_bio_gold(te_yb, max_words_te)

    print(
        f"\n=== [MASSIVE {locale} BIO | Seed {seed}] Training {BACKBONE} (intents={len(intents)}, bio={len(bio_tags)}, bs={args.batch_size}, ep={args.epochs}, dtype={amp_dtype}) ===",
        flush=True,
    )
    set_seed(seed)
    model = JointIntentSlotBIO(BACKBONE, n_intents=len(intents), n_bio_tags=len(bio_tags)).to(device)
    ds = MassiveBIODataset(tr_w, tr_yi, tr_yb)
    g = torch.Generator()
    g.manual_seed(seed)
    dl = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, generator=g,
        collate_fn=make_bio_collate(tokenizer, MAX_SUBWORDS),
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(dl) * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    ce_int = nn.CrossEntropyLoss()
    ce_bio = nn.CrossEntropyLoss(ignore_index=-100)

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
            yi = batch["y_intent"].to(device, non_blocking=True)
            yb = batch["y_bio_tok"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                zi, zt = model(input_ids, attn)
                loss = ce_bio(zt.reshape(-1, zt.size(-1)), yb.reshape(-1)) + 0.6 * ce_int(zi, yi)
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

        va_zi, va_zw = predict_word_logits(model, va_w, tokenizer, len(bio_tags), max_words_va, MAX_SUBWORDS, 128, device, amp_enabled, amp_dtype)
        int_acc = 100.0 * float(np.mean(np.argmax(va_zi, axis=1) == va_yi))
        slot_f1, _ = compute_span_f1(np.argmax(va_zw, axis=-1), va_y_arr, va_lens, bio_tags)
        elapsed = time.perf_counter() - t0
        history.append({"epoch": ep, "loss": round(tot_loss / len(dl), 4), "val_intent_acc": round(int_acc, 2), "val_slot_f1": round(slot_f1, 2), "sec": round(elapsed, 1)})
        print(f"  [Ep {ep}/{args.epochs}] loss={tot_loss/len(dl):.4f} | val_intent_acc={int_acc:.2f}% | val_slot_entity_F1={slot_f1:.2f}% ({elapsed:.1f}s)", flush=True)
        comb = slot_f1 + 0.15 * int_acc
        if comb > best_score:
            best_score = comb
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    va_zi, va_zw = predict_word_logits(model, va_w, tokenizer, len(bio_tags), max_words_va, MAX_SUBWORDS, 128, device, amp_enabled, amp_dtype)

    calib = BioCHRGCalib(gamma=1.0, C=0.25, power=2.0).fit(va_zi, va_zw, va_yi, va_y_arr, va_lens, M_is, seed=1000 + seed)
    print(f"  [BioCHRGCalib fitted on val] {calib.coef_dict()}", flush=True)

    npz_data = {
        "y_val_aux": va_yi, "y_val_bio": va_y_arr, "val_lens": va_lens,
        "val_za": va_zi.astype(np.float32), "val_zbio": va_zw.astype(np.float16),
        "y_test_aux": te_yi, "y_test_bio": te_y_arr, "test_lens": te_lens,
        "M_clean": M_is, "bio_tags": np.array(bio_tags), "intents": np.array(intents), "slots": np.array(slots),
    }
    seed_audit = {"locale": locale, "seed": seed, "history": history, "calib_coefs": calib.coef_dict(), "eps": {}}

    for eps in EPS_LIST:
        w_eval = te_w if eps == 0.0 else [injector.inject_words(w, eps, lang=lang, sample_idx=i) for i, w in enumerate(te_w)]
        zi, zw = predict_word_logits(model, w_eval, tokenizer, len(bio_tags), max_words_te, MAX_SUBWORDS, 128, device, amp_enabled, amp_dtype)
        tag = f"eps_{int(round(eps * 100)):02d}"
        npz_data[f"te_{tag}_za"] = zi.astype(np.float32)
        npz_data[f"te_{tag}_zbio"] = zw.astype(np.float16)

        audit = run_bio_causal_audit(
            zi, zw, te_yi, te_y_arr, te_lens, M_is, bio_tags,
            gamma=1.0, alpha_add=1.5, seed=seed, calib_gate=calib,
        )
        seed_audit["eps"][tag] = audit
        st = audit["summary_stats"]
        kb = audit["kb_quality_sweep"]
        print(
            f"  [MASSIVE {locale} s{seed} {tag}] IntAcc={st['aux_acc']:.2f}% SlotF1={st['main_entity_f1']:.2f}% | "
            f"HC>=0.8={st['hc_aux_err_ge_080_pct']}% | FlipAUROC Ent={st['auroc_flip_helpful_vs_harmful']['aux_neg_ent']} vs Compat={st['auroc_flip_helpful_vs_harmful']['chrg_compat_V']} | "
            f"Drop50 Fix={kb['drop_50']['LogBarrier_Fix']} Ent={kb['drop_50']['EntGate']} TokCHRG={kb['drop_50']['CHRG_TokCompat']} Calib={kb['drop_50'].get('CHRG_Calib')} | "
            f"PermM Fix={kb['permuted_M']['LogBarrier_Fix']} Ent={kb['permuted_M']['EntGate']} TokCHRG={kb['permuted_M']['CHRG_TokCompat']} Calib={kb['permuted_M'].get('CHRG_Calib')}",
            flush=True,
        )

    np.savez_compressed(npz_path, **npz_data)
    (out_dir / f"massive_{loc_tag}_bio_xlmr_s{seed}_audit.json").write_text(json.dumps(seed_audit, indent=2), encoding="utf-8")
    del model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--locales", type=str, nargs="+", default=["en-US", "ru-RU"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=6)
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
    print(f"=== Phase 3 MASSIVE BIO ({args.locales}) on {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}) ===", flush=True)
    tokenizer = load_pretrained_local_first(AutoTokenizer, BACKBONE)
    injector = TextNoiseInjector(seed=2026)

    for locale in args.locales:
        tr_pack, va_pack, te_pack, M_is, intents, slots, bio_tags = load_massive_bio(locale)
        print(f"Loaded MASSIVE {locale}: train={len(tr_pack[0])}, val={len(va_pack[0])}, test={len(te_pack[0])}, M={M_is.shape}, n_bio={len(bio_tags)}", flush=True)
        for seed in args.seeds:
            train_one_locale_seed(locale, seed, tr_pack, va_pack, te_pack, M_is, intents, slots, bio_tags, tokenizer, injector, device, args, out_dir)

    print("\n=== Phase 3 MASSIVE BIO COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
