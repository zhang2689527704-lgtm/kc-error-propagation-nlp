"""
Phase-2 MVP: Train Dual-Head Unconstrained RoBERTa-base on TWO Non-Medical Benchmarks
  1. MASSIVE (en-US): 60 Intents (multiclass) <-> 55 Slot Types (multi-label) [Many-to-Many Bipartite]
  2. GoEmotions: 7 Ekman (coarse) -> 28 Fine Emotions [Organic Noisy Reddit Hierarchy]

Saves all raw pre-constraint validation & noisy-test logits (eps in {0.0, 0.10, 0.20, 0.30})
and immediately runs the 4-factor causal intervention & CHRG reliability gating audit.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import env_paths  # noqa: E402, F401 - pins HF_HOME strictly to E:\Desktop\kc_error_propagation_nlp\.hf_cache

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from datasets import load_dataset
from huggingface_hub import HfApi
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from noise_and_graph import TextNoiseInjector
from causal_engine import run_multiclass_causal_audit, run_multilabel_causal_audit

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BACKBONE = "roberta-base"
EPS_LIST = [0.0, 0.10, 0.20, 0.30]
SLOT_RE = re.compile(r"\[([a-z0-9_]+)\s*:")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DualHeadDataset(Dataset):
    def __init__(self, texts, y_aux, y_main, tokenizer, max_len: int, main_is_multilabel: bool):
        self.texts = list(texts)
        self.y_aux = np.asarray(y_aux)
        self.y_main = np.asarray(y_main)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.main_is_multilabel = main_is_multilabel

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {
            "text": self.texts[idx],
            "y_aux": int(self.y_aux[idx]),
            "y_main": self.y_main[idx],
        }


def make_collate(tokenizer, max_len: int, main_is_multilabel: bool):
    def collate(batch):
        enc = tokenizer(
            [b["text"] for b in batch],
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        )
        enc["y_aux"] = torch.tensor([b["y_aux"] for b in batch], dtype=torch.long)
        if main_is_multilabel:
            enc["y_main"] = torch.tensor(np.stack([b["y_main"] for b in batch]), dtype=torch.float32)
        else:
            enc["y_main"] = torch.tensor([int(b["y_main"]) for b in batch], dtype=torch.long)
        return enc
    return collate


class DualHeadEncoder(nn.Module):
    def __init__(self, backbone_name: str, n_aux: int, n_main: int, dropout: float = 0.15):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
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
def predict_logits(model, texts, tokenizer, max_len: int, batch_size: int, device):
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
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            za, zm = model(enc["input_ids"], enc["attention_mask"])
        za_all.append(za.float().cpu().numpy())
        zm_all.append(zm.float().cpu().numpy())
    return np.concatenate(za_all, axis=0), np.concatenate(zm_all, axis=0)


def train_dual_head(
    tr_texts, tr_y_aux, tr_y_main,
    va_texts, va_y_aux, va_y_main,
    n_aux: int, n_main: int,
    main_is_multilabel: bool,
    tokenizer,
    device,
    max_len: int = 64,
    batch_size: int = 64,
    epochs: int = 5,
    lr: float = 3e-5,
    seed: int = 42,
):
    set_seed(seed)
    model = DualHeadEncoder(BACKBONE, n_aux, n_main).to(device)
    ds = DualHeadDataset(tr_texts, tr_y_aux, tr_y_main, tokenizer, max_len, main_is_multilabel)
    dl = DataLoader(
        ds, batch_size=batch_size, shuffle=True,
        collate_fn=make_collate(tokenizer, max_len, main_is_multilabel),
        num_workers=0, pin_memory=(device.type == "cuda"),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(dl) * epochs
    sched = get_cosine_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    ce_aux = nn.CrossEntropyLoss()
    loss_main = nn.BCEWithLogitsLoss() if main_is_multilabel else nn.CrossEntropyLoss()

    best_score = -1.0
    best_state = None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for batch in dl:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attn = batch["attention_mask"].to(device, non_blocking=True)
            ya = batch["y_aux"].to(device, non_blocking=True)
            ym = batch["y_main"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                za, zm = model(input_ids, attn)
                loss = loss_main(zm, ym) + 0.6 * ce_aux(za, ya)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.item())

        va_za, va_zm = predict_logits(model, va_texts, tokenizer, max_len, batch_size * 2, device)
        aux_acc = 100.0 * float(np.mean(np.argmax(va_za, axis=1) == va_y_aux))
        if main_is_multilabel:
            m_score = 100.0 * float(f1_score(va_y_main, (va_zm >= 0.0).astype(int), average="micro", zero_division=0))
        else:
            m_score = 100.0 * float(f1_score(va_y_main, np.argmax(va_zm, axis=1), average="macro", zero_division=0))
        print(f"  [Ep {ep}/{epochs}] loss={tot_loss/len(dl):.4f} | val_aux_acc={aux_acc:.2f}% | val_main_f1={m_score:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
        if m_score > best_score:
            best_score = m_score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model


def load_massive_en():
    api = HfApi()
    files = api.list_repo_files("AmazonScience/massive", repo_type="dataset", revision="refs/convert/parquet")
    data_files = {}
    for f in files:
        if f.startswith("en-US/") and f.endswith(".parquet"):
            split = f.split("/")[1]
            data_files.setdefault(split, []).append(
                f"https://huggingface.co/datasets/AmazonScience/massive/resolve/refs%2Fconvert%2Fparquet/{f}"
            )
    ds = load_dataset("parquet", data_files=data_files)
    tr, va, te = ds["train"], ds["validation"], ds["test"]

    intents = sorted(set(tr["intent"]))
    i2id = {x: i for i, x in enumerate(intents)}
    slots = sorted({sl for u in tr["annot_utt"] for sl in SLOT_RE.findall(u)})
    s2id = {x: i for i, x in enumerate(slots)}

    def encode_split(sp):
        texts = list(sp["utt"])
        yi = np.array([i2id[x] for x in sp["intent"]], dtype=np.int64)
        ys = np.zeros((len(sp), len(slots)), dtype=np.int64)
        for r, u in enumerate(sp["annot_utt"]):
            for sl in set(SLOT_RE.findall(u)):
                if sl in s2id:
                    ys[r, s2id[sl]] = 1
        return texts, yi, ys

    tr_x, tr_yi, tr_ys = encode_split(tr)
    va_x, va_yi, va_ys = encode_split(va)
    te_x, te_yi, te_ys = encode_split(te)

    # Empirical P(slot_j = 1 | intent_i) strictly from train!
    M_is = np.zeros((len(intents), len(slots)), dtype=np.float64)
    for i in range(len(intents)):
        idx = (tr_yi == i)
        if idx.sum() > 0:
            M_is[i] = tr_ys[idx].mean(axis=0)
    return (tr_x, tr_yi, tr_ys), (va_x, va_yi, va_ys), (te_x, te_yi, te_ys), M_is, intents, slots


def load_goemotions():
    ge = load_dataset("google-research-datasets/go_emotions", "simplified")
    fine_names = ge["train"].features["labels"].feature.names
    EKMAN_MAP = {
        "anger": ["anger", "annoyance", "disapproval"],
        "disgust": ["disgust"],
        "fear": ["fear", "nervousness"],
        "joy": ["joy", "amusement", "approval", "excitement", "gratitude", "love", "optimism", "relief", "pride", "admiration", "desire", "caring"],
        "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
        "surprise": ["surprise", "realization", "confusion", "curiosity"],
        "neutral": ["neutral"],
    }
    ek_names = list(EKMAN_MAP.keys())
    fine_to_ek = {fine_names.index(fn): ei for ei, ek in enumerate(ek_names) for fn in EKMAN_MAP[ek]}

    def extract_single(sp):
        texts, y_ek, y_fn = [], [], []
        for row in sp:
            if len(row["labels"]) == 1:
                fn = int(row["labels"][0])
                texts.append(row["text"])
                y_fn.append(fn)
                y_ek.append(fine_to_ek[fn])
        return texts, np.array(y_ek, dtype=np.int64), np.array(y_fn, dtype=np.int64)

    tr_x, tr_ye, tr_yf = extract_single(ge["train"])
    va_x, va_ye, va_yf = extract_single(ge["validation"])
    te_x, te_ye, te_yf = extract_single(ge["test"])

    # Empirical P(fine_j | ekman_i) strictly from train!
    M_ef = np.zeros((len(ek_names), len(fine_names)), dtype=np.float64)
    for e, f in zip(tr_ye, tr_yf):
        M_ef[e, f] += 1.0
    M_ef = M_ef / np.clip(M_ef.sum(axis=1, keepdims=True), 1e-8, None)
    return (tr_x, tr_ye, tr_yf), (va_x, va_ye, va_yf), (te_x, te_ye, te_yf), M_ef, ek_names, fine_names


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase-2 MVP on {device} (backbone={BACKBONE}, seed={SEED}) ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BACKBONE)
    injector = TextNoiseInjector(seed=2026)
    all_results = {}

    # ------------------------------------------------------------------------
    # 1. MASSIVE en-US (Intent [60] -> Slot-Presence [55] Multi-Label)
    # ------------------------------------------------------------------------
    print("\n" + "=" * 80, flush=True)
    print("[DATASET 1/2] MASSIVE (en-US): 60 Intents -> 55 Slot Types (Many-to-Many)", flush=True)
    print("=" * 80, flush=True)
    (tr_x, tr_yi, tr_ys), (va_x, va_yi, va_ys), (te_x, te_yi, te_ys), M_is, intents, slots = load_massive_en()
    print(f"Splits: train={len(tr_x)}, val={len(va_x)}, test={len(te_x)} | M_is={M_is.shape} (nnz={(M_is>0).sum()})", flush=True)

    m_massive = train_dual_head(
        tr_x, tr_yi, tr_ys, va_x, va_yi, va_ys,
        n_aux=len(intents), n_main=len(slots), main_is_multilabel=True,
        tokenizer=tokenizer, device=device, max_len=64, batch_size=64, epochs=5, lr=3e-5, seed=SEED,
    )
    npz_m = {"y_val_aux": va_yi, "y_val_main": va_ys, "y_test_aux": te_yi, "y_test_main": te_ys, "M_clean": M_is}
    va_za, va_zm = predict_logits(m_massive, va_x, tokenizer, 64, 128, device)
    npz_m["val_za"], npz_m["val_zm"] = va_za, va_zm

    massive_res = {}
    for eps in EPS_LIST:
        txts = te_x if eps == 0.0 else [injector.inject(t, eps, "en", i) for i, t in enumerate(te_x)]
        za, zm = predict_logits(m_massive, txts, tokenizer, 64, 128, device)
        tag = f"eps_{int(round(eps*100)):02d}"
        npz_m[f"te_{tag}_za"], npz_m[f"te_{tag}_zm"] = za, zm
        audit = run_multilabel_causal_audit(za, zm, te_yi, te_ys, M_is, gamma=1.0, alpha_add=1.5, seed=SEED)
        massive_res[tag] = audit
        st = audit["summary_stats"]
        print(
            f"  [MASSIVE {tag}] AuxAcc={st['aux_acc']:.2f}% MainMicroF1={st['main_micro_f1']:.2f}% | "
            f"HC>=0.8={st['hc_aux_err_ge_080_pct']}% | "
            f"FlipAUROC: Ent={st['auroc_flip_helpful_vs_harmful']['aux_neg_ent']} vs Compat={st['auroc_flip_helpful_vs_harmful']['chrg_compat_V']} | "
            f"CleanM Fix={audit['kb_quality_sweep']['clean_M']['LogBarrier_Fix']} | "
            f"Drop30 Fix={audit['kb_quality_sweep']['drop_30']['LogBarrier_Fix']} Ent={audit['kb_quality_sweep']['drop_30']['EntGate']} CHRG={audit['kb_quality_sweep']['drop_30']['CHRG_Compat']} | "
            f"PermM Fix={audit['kb_quality_sweep']['permuted_M']['LogBarrier_Fix']} Ent={audit['kb_quality_sweep']['permuted_M']['EntGate']} CHRG={audit['kb_quality_sweep']['permuted_M']['CHRG_Compat']}",
            flush=True,
        )
    np.savez_compressed(RESULTS_DIR / "mvp_massive_en_s42.npz", **npz_m)
    all_results["massive_en_intent_to_slot"] = massive_res
    del m_massive
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------------
    # 2. GoEmotions (7 Ekman -> 28 Fine Emotions, Single-Label Multiclass)
    # ------------------------------------------------------------------------
    print("\n" + "=" * 80, flush=True)
    print("[DATASET 2/2] GoEmotions (Reddit): 7 Ekman -> 28 Fine Emotions", flush=True)
    print("=" * 80, flush=True)
    (tr_x, tr_ye, tr_yf), (va_x, va_ye, va_yf), (te_x, te_ye, te_yf), M_ef, ek_names, fine_names = load_goemotions()
    print(f"Single-label splits: train={len(tr_x)}, val={len(va_x)}, test={len(te_x)} | M_ef={M_ef.shape} (nnz={(M_ef>0).sum()})", flush=True)

    m_ge = train_dual_head(
        tr_x, tr_ye, tr_yf, va_x, va_ye, va_yf,
        n_aux=len(ek_names), n_main=len(fine_names), main_is_multilabel=False,
        tokenizer=tokenizer, device=device, max_len=80, batch_size=64, epochs=4, lr=2.5e-5, seed=SEED,
    )
    npz_g = {"y_val_aux": va_ye, "y_val_main": va_yf, "y_test_aux": te_ye, "y_test_main": te_yf, "M_clean": M_ef}
    va_za, va_zm = predict_logits(m_ge, va_x, tokenizer, 80, 128, device)
    npz_g["val_za"], npz_g["val_zm"] = va_za, va_zm

    ge_res = {}
    for eps in EPS_LIST:
        txts = te_x if eps == 0.0 else [injector.inject(t, eps, "en", i) for i, t in enumerate(te_x)]
        za, zm = predict_logits(m_ge, txts, tokenizer, 80, 128, device)
        tag = f"eps_{int(round(eps*100)):02d}"
        npz_g[f"te_{tag}_za"], npz_g[f"te_{tag}_zm"] = za, zm
        audit = run_multiclass_causal_audit(za, zm, te_ye, te_yf, M_ef, gamma=1.0, alpha_add=1.25, seed=SEED)
        ge_res[tag] = audit
        ps = audit["pool_stats"]
        ra = audit["reliability_audit"]
        print(
            f"  [GoEmotions {tag}] AuxAcc={ps['aux_acc']:.2f}% MainF1={ps['main_macro_f1']:.2f}% SharedErr={ps['shared_err_share_of_main_err_pct']}% | "
            f"HC>=0.8={ra['hc_aux_err_ge_080_pct']}% | "
            f"FlipAUROC: Ent={ra['auroc_flip_helpful_vs_harmful']['aux_neg_ent']} vs JSD={ra['auroc_flip_helpful_vs_harmful']['chrg_neg_jsd']} Compat={ra['auroc_flip_helpful_vs_harmful']['chrg_compat_V']} | "
            f"Drop30 Fix={audit['kb_quality_sweep']['drop_30']['LogBarrier_Fix']} Ent={audit['kb_quality_sweep']['drop_30']['EntGate']} CHRG={audit['kb_quality_sweep']['drop_30']['CHRG_Compat']} | "
            f"Wrong40 Fix={audit['kb_quality_sweep']['wrong_rows_40']['LogBarrier_Fix']} Ent={audit['kb_quality_sweep']['wrong_rows_40']['EntGate']} CHRG={audit['kb_quality_sweep']['wrong_rows_40']['CHRG_Compat']}",
            flush=True,
        )
    np.savez_compressed(RESULTS_DIR / "mvp_goemotions_s42.npz", **npz_g)
    all_results["goemotions_ekman_to_fine28"] = ge_res

    out_json = RESULTS_DIR / "phase2_mvp_causal_results.json"
    out_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\n=== PHASE-2 MVP COMPLETE -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
