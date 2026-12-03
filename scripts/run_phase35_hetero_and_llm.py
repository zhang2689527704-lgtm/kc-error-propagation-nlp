"""
Phase 3.5 — Experiment B1: Heterogeneous Strong Auxiliary & Real Zero-Shot LLM Priors
  B1a: Independent fine-tuned `microsoft/deberta-v3-large` (435M) coarse auxiliary head
       -> paired with frozen 3-seed `roberta-base` primary heads on GoEmotions (7->28) & WOS-46985 (7->134).
       Tests whether decorrelating auxiliary errors yields REAL clean-ID net gains over NoConst!
  B1b: Off-the-shelf zero-shot `Qwen/Qwen2.5-3B-Instruct` (3B LLM, single-pass exact A-G log-prob scoring)
       -> paired with frozen 3-seed `roberta-base` primary heads on GoEmotions & WOS-46985.
       Tests real non-synthetic overconfident LLM errors, Flip-AUROC paradox, and CHRG-Calib rescue!

Saves all raw validation & test auxiliary logits (`eps_00` and `eps_30`) to `--out_dir` (resumable).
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
from env_paths import load_pretrained_local_first  # noqa: E402

import numpy as np
import torch
import torch.nn as nn
from scipy.special import softmax
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from data_loaders import load_goemotions, load_wos46985
from noise_and_graph import TextNoiseInjector

OUT_DIR = ROOT / "results" / "phase35"

WOS_L1_NAMES = [
    "Computer Science",
    "Electrical and Computer Engineering",
    "Psychology",
    "Mechanical Engineering",
    "Civil Engineering",
    "Medical",
    "Biochemistry",
]

EKMAN_NAMES = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]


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


class AuxTextDataset(Dataset):
    def __init__(self, texts: List[str], y_aux: np.ndarray):
        self.texts = list(texts)
        self.y_aux = np.asarray(y_aux, dtype=np.int64)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {"text": self.texts[idx], "y": int(self.y_aux[idx])}


class CoarseAuxEncoder(nn.Module):
    def __init__(self, backbone_name: str, n_aux: int, dropout: float = 0.15):
        super().__init__()
        # CRITICAL (transformers 5.x): DeBERTa-v3 checkpoints store fp16 weights and load as fp16
        # by default; AdamW(eps=1e-8) on fp16 master weights produces NaN on step 1! Force FP32 master weights.
        self.encoder = load_pretrained_local_first(AutoModel, backbone_name).float()
        assert next(self.encoder.parameters()).dtype == torch.float32, "Trainable encoder must use FP32 master weights!"
        h = self.encoder.config.hidden_size
        self.norm = nn.LayerNorm(h)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(h, n_aux)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return self.head(self.drop(self.norm(pooled)))


@torch.no_grad()
def predict_aux(model, texts, tokenizer, max_len: int, batch_size: int, device, amp_enabled: bool, amp_dtype):
    model.eval()
    all_z = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[i:i + batch_size], truncation=True, padding=True, max_length=max_len, return_tensors="pt"
        ).to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            z = model(enc["input_ids"], enc["attention_mask"])
        all_z.append(z.float().cpu().numpy())
    return np.concatenate(all_z, axis=0)


def train_deberta_aux(
    ds_name: str,
    tr_x, tr_ya, va_x, va_ya, te_x, te_ya,
    n_aux: int, max_len: int, batch_size: int, grad_accum: int, epochs: int, lr: float,
    device, out_dir: Path, seed: int = 2026, backbone: str = "microsoft/deberta-v3-large",
):
    npz_path = out_dir / f"hetero_deberta_large_{ds_name}_aux.npz"
    if npz_path.exists():
        print(f"[B1a {backbone} {ds_name}] Already exists -> {npz_path}, skipping.", flush=True)
        return

    print(f"\n=== [B1a] Training Heterogeneous Aux {backbone} on {ds_name} (max_len={max_len}, bs={batch_size}x{grad_accum}, ep={epochs}) ===", flush=True)
    set_seed(seed)
    amp_enabled, amp_dtype, use_scaler = get_amp_config(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    tokenizer = load_pretrained_local_first(AutoTokenizer, backbone)
    model = CoarseAuxEncoder(backbone, n_aux=n_aux).to(device)
    ds = AuxTextDataset(tr_x, tr_ya)
    g = torch.Generator()
    g.manual_seed(seed)

    def collate(batch):
        enc = tokenizer([b["text"] for b in batch], truncation=True, padding=True, max_length=max_len, return_tensors="pt")
        enc["y"] = torch.tensor([b["y"] for b in batch], dtype=torch.long)
        return enc

    n_workers = 2 if (device.type == "cuda" and sys.platform != "win32") else 0  # Windows spawn cannot pickle the collate closure
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=g, collate_fn=collate, num_workers=n_workers, pin_memory=(device.type == "cuda"))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = (len(dl) // grad_accum + 1) * epochs
    sched = get_cosine_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    ce = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for step, batch in enumerate(dl, 1):
            ids = batch["input_ids"].to(device, non_blocking=True)
            attn = batch["attention_mask"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                loss = ce(model(ids, attn), y) / grad_accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss ({loss.item()}) in {backbone} on {ds_name} ep={ep} step={step}!")
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            tot_loss += float(loss.item()) * grad_accum
            if step % grad_accum == 0 or step == len(dl):
                if use_scaler:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        va_z = predict_aux(model, va_x, tokenizer, max_len, batch_size * 2, device, amp_enabled, amp_dtype)
        va_acc = 100.0 * float(np.mean(np.argmax(va_z, axis=1) == va_ya))
        print(f"  [Ep {ep}/{epochs}] loss={tot_loss/len(dl):.4f} | val_aux_acc={va_acc:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
        if va_acc > best_acc:
            best_acc = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    maj = 100.0 * float(np.max(np.bincount(va_ya, minlength=n_aux)) / len(va_ya))
    if best_acc <= maj + 1.0:
        print(f"  [WARNING] {backbone} on {ds_name} best val acc {best_acc:.2f}% ~= majority-class rate {maj:.2f}% (possible collapse!)", flush=True)
    injector = TextNoiseInjector(seed=2026)
    va_z = predict_aux(model, va_x, tokenizer, max_len, batch_size * 2, device, amp_enabled, amp_dtype)
    te_z0 = predict_aux(model, te_x, tokenizer, max_len, batch_size * 2, device, amp_enabled, amp_dtype)
    te_x30 = [injector.inject(t, 0.30, "en", i) for i, t in enumerate(te_x)]
    te_z30 = predict_aux(model, te_x30, tokenizer, max_len, batch_size * 2, device, amp_enabled, amp_dtype)

    acc0 = 100.0 * float(np.mean(np.argmax(te_z0, axis=1) == te_ya))
    acc30 = 100.0 * float(np.mean(np.argmax(te_z30, axis=1) == te_ya))
    print(f"  [DONE {backbone} {ds_name}] test_eps00_acc={acc0:.2f}% | test_eps30_acc={acc30:.2f}%", flush=True)

    np.savez_compressed(
        npz_path,
        val_za=va_z.astype(np.float32),
        te_eps_00_za=te_z0.astype(np.float32),
        te_eps_30_za=te_z30.astype(np.float32),
        y_val_aux=va_ya,
        y_test_aux=te_ya,
    )
    del model
    torch.cuda.empty_cache()


@torch.no_grad()
def score_llm_options(
    model,
    tokenizer,
    texts: List[str],
    prompt_fn,
    option_token_ids: List[int],
    batch_size: int,
    device,
) -> np.ndarray:
    """Single-forward-pass exact next-token logits over option letters A..G (left-padded).

    NOTE: NO tokenizer truncation is applied (texts are already char-clipped inside `prompt_fn`).
    Right-side truncation would silently cut the chat-template generation suffix
    (`<|im_start|>assistant\\n`) and score the wrong position.
    Only the final hidden state is projected through `lm_head` (avoids a (B, T, |V|) logits tensor).
    """
    model.eval()
    all_logits = []
    opt_t = torch.tensor(option_token_ids, dtype=torch.long, device=device)
    decoder = model.get_decoder()
    lm_head = model.get_output_embeddings()
    t0 = time.perf_counter()
    for i in range(0, len(texts), batch_size):
        prompts = [prompt_fn(t) for t in texts[i:i + batch_size]]
        enc = tokenizer(prompts, padding=True, truncation=False, return_tensors="pt").to(device)
        assert bool((enc["attention_mask"][:, -1] == 1).all()), "Left padding violated: last position is padding!"
        h = decoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).last_hidden_state
        last_logits = lm_head(h[:, -1, :])  # left-padded -> -1 is always the final prompt token
        opt_logits = last_logits.index_select(dim=-1, index=opt_t)
        all_logits.append(opt_logits.float().cpu().numpy())
        if (i // batch_size + 1) % 50 == 0:
            print(f"    scored {min(i+batch_size, len(texts))}/{len(texts)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return np.concatenate(all_logits, axis=0)


@torch.no_grad()
def llm_sanity_check(model, tokenizer, prompts: List[str], option_token_ids: List[int], device, tag: str) -> None:
    """Prints top-5 next tokens and the probability mass captured by the 7 option letters."""
    enc = tokenizer(prompts, padding=True, truncation=False, return_tensors="pt").to(device)
    h = model.get_decoder()(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).last_hidden_state
    probs = model.get_output_embeddings()(h[:, -1, :]).float().softmax(dim=-1)
    top = torch.topk(probs, k=5, dim=-1)
    opt_mass = probs[:, option_token_ids].sum(dim=-1)
    for bi in range(len(prompts)):
        toks = [(tokenizer.decode([int(t)]), round(float(p), 3)) for t, p in zip(top.indices[bi], top.values[bi])]
        print(f"    [Sanity {tag} #{bi}] option-letter mass={float(opt_mass[bi]):.3f} | top-5={toks}", flush=True)


def run_qwen_zeroshot(
    ge_pack, wos_pack, device, out_dir: Path, llm_name: str = "Qwen/Qwen2.5-3B-Instruct"
):
    ge_path = out_dir / "llm_qwen25_3b_goemotions_aux.npz"
    wos_path = out_dir / "llm_qwen25_3b_wos_aux.npz"
    if ge_path.exists() and wos_path.exists():
        print("[B1b Qwen2.5-3B-Instruct] Both GoEmotions & WOS already cached, skipping.", flush=True)
        return

    print(f"\n=== [B1b] Loading Off-the-Shelf Zero-Shot LLM: {llm_name} (BF16) ===", flush=True)
    tokenizer = load_pretrained_local_first(AutoTokenizer, llm_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    llm_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = load_pretrained_local_first(AutoModelForCausalLM, llm_name, torch_dtype=llm_dtype).to(device)
    model.eval()

    letters = ["A", "B", "C", "D", "E", "F", "G"]
    opt_ids = []
    for ch in letters:
        ids = tokenizer.encode(ch, add_special_tokens=False)
        assert len(ids) == 1, f"Expected 1 token for {ch}, got {ids}"
        opt_ids.append(ids[0])
    print("  Option token IDs (A-G):", dict(zip(letters, opt_ids)), flush=True)

    injector = TextNoiseInjector(seed=2026)

    if not ge_path.exists():
        print("  [B1b-1] Zero-shot scoring GoEmotions (7 Ekman classes)...", flush=True)
        (_, _, _), (va_x, va_ya, _), (te_x, te_ya, _), _, _, _ = ge_pack

        def ge_prompt(txt: str) -> str:
            t_clip = txt.replace("\n", " ").strip()[:320]
            user_msg = (
                "Classify the primary Ekman emotion of this Reddit comment into exactly one option:\n"
                "A: anger\nB: disgust\nC: fear\nD: joy\nE: sadness\nF: surprise\nG: neutral\n\n"
                f"Comment: {t_clip}\n\n"
                "Respond with ONLY a single capital letter (A, B, C, D, E, F, or G)."
            )
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )

        llm_sanity_check(model, tokenizer, [ge_prompt(va_x[0]), ge_prompt(va_x[1])], opt_ids, device, "GoE")

        va_z = score_llm_options(model, tokenizer, va_x, ge_prompt, opt_ids, batch_size=32, device=device)
        te_z0 = score_llm_options(model, tokenizer, te_x, ge_prompt, opt_ids, batch_size=32, device=device)
        te_x30 = [injector.inject(t, 0.30, "en", i) for i, t in enumerate(te_x)]
        te_z30 = score_llm_options(model, tokenizer, te_x30, ge_prompt, opt_ids, batch_size=32, device=device)

        pa0 = softmax(te_z0, axis=1)
        a_ok = (np.argmax(pa0, axis=1) == te_ya)
        hc80 = 100.0 * float(np.mean(np.max(pa0, axis=1)[~a_ok] >= 0.80)) if (~a_ok).sum() > 0 else 0.0
        print(
            f"  [DONE {llm_name} GoEmotions] val_acc={100*np.mean(np.argmax(va_z,1)==va_ya):.2f}% | "
            f"te_eps00_acc={100*a_ok.mean():.2f}% (HC>=0.80 err={hc80:.1f}%) | "
            f"te_eps30_acc={100*np.mean(np.argmax(te_z30,1)==te_ya):.2f}%",
            flush=True,
        )
        np.savez_compressed(
            ge_path,
            val_za=va_z.astype(np.float32),
            te_eps_00_za=te_z0.astype(np.float32),
            te_eps_30_za=te_z30.astype(np.float32),
            y_val_aux=va_ya,
            y_test_aux=te_ya,
        )

    if not wos_path.exists():
        print("  [B1b-2] Zero-shot scoring WOS-46985 (7 Scientific Domains)...", flush=True)
        (_, _, _), (va_x, va_ya, _), (te_x, te_ya, _), _ = wos_pack

        def wos_prompt(txt: str) -> str:
            t_clip = txt.replace("\n", " ").strip()[:850]
            user_msg = (
                "Classify the primary scientific domain of this research abstract into exactly one option:\n"
                "A: Computer Science\nB: Electrical and Computer Engineering\nC: Psychology\n"
                "D: Mechanical Engineering\nE: Civil Engineering\nF: Medical\nG: Biochemistry\n\n"
                f"Abstract: {t_clip}\n\n"
                "Respond with ONLY a single capital letter (A, B, C, D, E, F, or G)."
            )
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )

        llm_sanity_check(model, tokenizer, [wos_prompt(va_x[0]), wos_prompt(va_x[1])], opt_ids, device, "WOS")

        va_z = score_llm_options(model, tokenizer, va_x, wos_prompt, opt_ids, batch_size=16, device=device)
        te_z0 = score_llm_options(model, tokenizer, te_x, wos_prompt, opt_ids, batch_size=16, device=device)
        te_x30 = [injector.inject(t, 0.30, "en", i) for i, t in enumerate(te_x)]
        te_z30 = score_llm_options(model, tokenizer, te_x30, wos_prompt, opt_ids, batch_size=16, device=device)

        pa0 = softmax(te_z0, axis=1)
        a_ok = (np.argmax(pa0, axis=1) == te_ya)
        hc80 = 100.0 * float(np.mean(np.max(pa0, axis=1)[~a_ok] >= 0.80)) if (~a_ok).sum() > 0 else 0.0
        print(
            f"  [DONE {llm_name} WOS-46985] val_acc={100*np.mean(np.argmax(va_z,1)==va_ya):.2f}% | "
            f"te_eps00_acc={100*a_ok.mean():.2f}% (HC>=0.80 err={hc80:.1f}%) | "
            f"te_eps30_acc={100*np.mean(np.argmax(te_z30,1)==te_ya):.2f}%",
            flush=True,
        )
        np.savez_compressed(
            wos_path,
            val_za=va_z.astype(np.float32),
            te_eps_00_za=te_z0.astype(np.float32),
            te_eps_30_za=te_z30.astype(np.float32),
            y_val_aux=va_ya,
            y_test_aux=te_ya,
        )

    del model
    torch.cuda.empty_cache()


def subsample_pack(pack, n: int, n_tail: int):
    """Smoke-test helper: keep the first n train and n_tail val/test examples (structure preserved)."""
    (tr_x, tr_ya, tr_ym), (va_x, va_ya, va_ym), (te_x, te_ya, te_ym) = pack[:3]
    out = [
        (tr_x[:n], tr_ya[:n], tr_ym[:n]),
        (va_x[:n_tail], va_ya[:n_tail], va_ym[:n_tail]),
        (te_x[:n_tail], te_ya[:n_tail], te_ym[:n_tail]),
    ]
    return tuple(out) + tuple(pack[3:])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default=str(OUT_DIR))
    parser.add_argument("--skip_deberta", action="store_true")
    parser.add_argument("--skip_llm", action="store_true")
    parser.add_argument("--aux_backbone", type=str, default="microsoft/deberta-v3-large")
    parser.add_argument("--llm_name", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--ge_epochs", type=int, default=3)
    parser.add_argument("--wos_epochs", type=int, default=2)
    parser.add_argument("--smoke", type=int, default=0, help="If >0, subsample to N train / N//4 val-test (CPU smoke test only)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f"=== Phase 3.5 Experiment B1 (Heterogeneous {args.aux_backbone} + Zero-Shot {args.llm_name}) on {device} ===", flush=True)
    ge_pack = load_goemotions()
    wos_pack = load_wos46985()
    if args.smoke > 0:
        ge_pack = subsample_pack(ge_pack, args.smoke, max(8, args.smoke // 4))
        wos_pack = subsample_pack(wos_pack, args.smoke, max(8, args.smoke // 4))
        print(f"  [SMOKE MODE] subsampled to {args.smoke} train examples", flush=True)

    if not args.skip_deberta:
        (tr_x, tr_ya, _), (va_x, va_ya, _), (te_x, te_ya, _), _, _, _ = ge_pack
        train_deberta_aux("goemotions", tr_x, tr_ya, va_x, va_ya, te_x, te_ya,
                          n_aux=7, max_len=80, batch_size=32, grad_accum=2, epochs=args.ge_epochs, lr=1.5e-5,
                          device=device, out_dir=out_dir, seed=2026, backbone=args.aux_backbone)
        (wtr_x, wtr_ya, _), (wva_x, wva_ya, _), (wte_x, wte_ya, _), _ = wos_pack
        train_deberta_aux("wos", wtr_x, wtr_ya, wva_x, wva_ya, wte_x, wte_ya,
                          n_aux=7, max_len=256, batch_size=16, grad_accum=2, epochs=args.wos_epochs, lr=1.5e-5,
                          device=device, out_dir=out_dir, seed=2026, backbone=args.aux_backbone)

    if not args.skip_llm:
        run_qwen_zeroshot(ge_pack, wos_pack, device, out_dir, llm_name=args.llm_name)

    print("\n=== Phase 3.5 Experiment B1 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
