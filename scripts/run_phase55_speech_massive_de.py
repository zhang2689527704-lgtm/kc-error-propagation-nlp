"""
Phase 5.5C — Second Real-ASR Language (`Speech-MASSIVE` de-DE German + `openai/whisper-small`)
Extends authentic spoken-SLU ASR evaluation from 1 locale (`ru-RU`) to 2 typologically distinct
language families (Slavic `ru-RU` + Germanic `de-DE`):
  1. Loads `AmazonScience/massive` (`de-DE`) cleanly via Parquet (`refs/convert/parquet`).
  2. Decodes `FBK-MT/Speech-MASSIVE-test` (`de-DE`) via `Audio(decode=False)` + `soundfile`/`librosa`
     (100% compatible with `datasets>=4.0`, zero `torchcodec` dependency) and transcribes with
     `openai/whisper-small` (forced German transcription, cached to JSON).
  3. Trains 3-seed (`42, 43, 44`) `NoConst`, `Train_BoundedAdd`, `Train_EntGate`, `Train_CHRG_TokOnly`
     on `MASSIVE de-DE` (`xlm-roberta-base`, FP32 master + BF16) and evaluates on clean text + real ASR.

Resumable per (mode, seed); saves `speech_massive_de_{mode}_s{seed}.npz` to `--out_dir`.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from math import gcd
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import env_paths  # noqa: E402, F401
from env_paths import load_pretrained_local_first  # noqa: E402

import numpy as np
import torch
from scipy.signal import resample_poly
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from bio_causal_engine import compute_span_f1
from data_loaders import SPAN_RE, parse_massive_annot_utt
from run_phase4_massive_bio_ablations import (
    BACKBONE,
    MAX_SUBWORDS,
    MassiveBIODataset,
    get_amp_config,
    make_bio_collate,
    pad_bio_gold,
    predict_word_raw_and_fused,
    set_seed,
)
from run_phase5_speech_massive_asr import (
    MODES_5D,
    UnifiedMassiveBIOEncoder,
    bio_to_entity_values,
    compute_asr_entity_value_f1,
    norm_text,
)


def load_massive_de_bio():
    """Load `AmazonScience/massive` `de-DE` via datasets Parquet-native API (compatible with datasets>=4.0)."""
    from datasets import load_dataset
    from huggingface_hub import HfApi

    api = HfApi()
    repo_files = api.list_repo_files("AmazonScience/massive", repo_type="dataset", revision="refs/convert/parquet")
    data_files = {}
    for sp in ["train", "validation", "test"]:
        matches = [f"hf://datasets/AmazonScience/massive@refs/convert/parquet/{f}" for f in repo_files if f.startswith(f"de-DE/{sp}/") and f.endswith(".parquet")]
        if not matches:
            matches = [f"hf://datasets/AmazonScience/massive@refs/convert/parquet/{f}" for f in repo_files if "de-DE" in f and sp in f and f.endswith(".parquet")]
        data_files[sp] = matches
    ds = load_dataset("parquet", data_files=data_files)

    tr_intents, tr_annots = list(ds["train"]["intent"]), list(ds["train"]["annot_utt"])
    va_intents, va_annots = list(ds["validation"]["intent"]), list(ds["validation"]["annot_utt"])
    te_intents, te_annots = list(ds["test"]["intent"]), list(ds["test"]["annot_utt"])

    intents = sorted(set(tr_intents))
    i2id = {x: i for i, x in enumerate(intents)}
    slot_set = set()
    for u in tr_annots:
        for m in SPAN_RE.finditer(u):
            slot_set.add(m.group(1).strip())
    slots = sorted(slot_set)
    s2id = {s: i for i, s in enumerate(slots)}
    bio_tags = ["O"] + [t for s in slots for t in (f"B-{s}", f"I-{s}")]
    b2id = {t: i for i, t in enumerate(bio_tags)}

    def encode_split(int_list, annot_list):
        words_all: List[List[str]] = []
        y_int = np.array([i2id[x] for x in int_list], dtype=np.int64)
        y_bio: List[List[int]] = []
        y_pres = np.zeros((len(int_list), len(slots)), dtype=np.int64)
        for r, u in enumerate(annot_list):
            ws, ts = parse_massive_annot_utt(u)
            if not ws:
                ws, ts = ["<empty>"], ["O"]
            words_all.append(ws)
            bids = []
            for t in ts:
                if t in b2id:
                    bids.append(b2id[t])
                    if t.startswith("B-") and t[2:] in s2id:
                        y_pres[r, s2id[t[2:]]] = 1
                else:
                    bids.append(0)
            y_bio.append(bids)
        return words_all, y_int, y_bio, y_pres

    tr_pack = encode_split(tr_intents, tr_annots)
    va_pack = encode_split(va_intents, va_annots)
    te_pack = encode_split(te_intents, te_annots)

    M_is = np.zeros((len(intents), len(slots)), dtype=np.float64)
    for i in range(len(intents)):
        idx = (tr_pack[1] == i)
        if idx.sum() > 0:
            M_is[i] = tr_pack[3][idx].mean(axis=0)
    print(f"[MASSIVE de-DE] train={len(tr_pack[0])} val={len(va_pack[0])} test={len(te_pack[0])} | M={M_is.shape} bio={len(bio_tags)}", flush=True)
    return tr_pack, va_pack, te_pack, M_is, intents, slots, bio_tags


def build_or_load_whisper_de_cache(out_dir: Path, massive_te_words: List[List[str]], whisper_model: str, device: torch.device) -> dict:
    cache_path = out_dir / "speech_massive_de_whisper_small.json"
    if cache_path.exists():
        print(f"[Phase 5.5C] Loaded cached Whisper German ASR -> {cache_path}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    import soundfile as sf
    from datasets import Audio, load_dataset
    from transformers import pipeline

    print(f"\n=== [Phase 5.5C] Loading FBK-MT/Speech-MASSIVE-test (de-DE) & running {whisper_model} ===", flush=True)
    ref_lookup: Dict[str, int] = {}
    for idx, ws in enumerate(massive_te_words):
        key = norm_text(" ".join(ws))
        if key and key not in ref_lookup:
            ref_lookup[key] = idx

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or True
    ds = load_dataset("FBK-MT/Speech-MASSIVE-test", "de-DE", split="test", token=hf_token)
    ds = ds.cast_column("audio", Audio(decode=False))

    asr = pipeline(
        "automatic-speech-recognition",
        model=whisper_model,
        device=0 if device.type == "cuda" else -1,
        dtype=torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16,
    )

    matched_indices, asr_texts, ref_texts, audio_batch, meta_batch = [], [], [], [], []

    def decode_16k(aud_dict):
        raw_b = aud_dict.get("bytes", None)
        try:
            arr, sr = sf.read(io.BytesIO(raw_b), dtype="float32") if raw_b is not None else sf.read(aud_dict["path"], dtype="float32")
        except Exception:
            import librosa
            arr, sr = librosa.load(io.BytesIO(raw_b) if raw_b is not None else aud_dict["path"], sr=16000, mono=True)
            return {"array": np.asarray(arr, dtype=np.float32), "sampling_rate": 16000}
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if sr != 16000:
            g = gcd(int(sr), 16000)
            arr = resample_poly(arr, 16000 // g, int(sr) // g).astype(np.float32)
        return {"array": np.asarray(arr, dtype=np.float32), "sampling_rate": 16000}

    def flush_batch():
        if not audio_batch:
            return
        outs = asr(audio_batch, batch_size=16, generate_kwargs={"language": "german", "task": "transcribe"})
        for o, (m_idx, r_txt) in zip(outs, meta_batch):
            matched_indices.append(m_idx)
            ref_texts.append(r_txt)
            asr_texts.append(o["text"].strip())
        audio_batch.clear()
        meta_batch.clear()

    t0 = time.perf_counter()
    for row in ds:
        r_txt = str(row.get("utt", row.get("text", "")))
        m_idx = ref_lookup.get(norm_text(r_txt))
        if m_idx is None:
            continue
        audio_batch.append(decode_16k(row["audio"]))
        meta_batch.append((m_idx, r_txt))
        if len(audio_batch) >= 64:
            flush_batch()
            if len(matched_indices) % 256 == 0:
                print(f"  Transcribed {len(matched_indices)} matched de-DE utterances ({time.perf_counter()-t0:.1f}s)", flush=True)
    flush_batch()

    tot_err = tot_ref = 0
    asr_words_list = []
    for r_txt, a_txt in zip(ref_texts, asr_texts):
        rw = norm_text(r_txt).split()
        aw = norm_text(a_txt).split()
        asr_words_list.append(aw if aw else ["<empty>"])
        dp = list(range(len(aw) + 1))
        for i, w1 in enumerate(rw, 1):
            prev = dp[0]; dp[0] = i
            for j, w2 in enumerate(aw, 1):
                cur = dp[j]
                dp[j] = prev if w1 == w2 else 1 + min(prev, dp[j], dp[j - 1])
                prev = cur
        tot_err += dp[-1]; tot_ref += max(len(rw), 1)
    wer = 100.0 * tot_err / max(tot_ref, 1)
    print(f"  [DONE Whisper DE ASR] Matched {len(matched_indices)}/{len(ds)} de-DE utterances | WER={wer:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)

    payload = {
        "whisper_model": whisper_model, "locale": "de-DE",
        "n_matched": len(matched_indices), "wer_pct": round(wer, 2),
        "matched_massive_test_indices": matched_indices,
        "ref_texts": ref_texts, "asr_texts": asr_texts, "asr_words": asr_words_list,
    }
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    del asr
    torch.cuda.empty_cache()
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=MODES_5D)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--whisper_model", type=str, default="openai/whisper-small")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "phase55"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype, use_scaler = get_amp_config(device)

    (tr_w, tr_yi, tr_yb, _), (va_w, va_yi, va_yb, _), (te_w, te_yi, te_yb, _), M_is, _, _, bio_tags = load_massive_de_bio()
    n_intents, n_bio = int(M_is.shape[0]), len(bio_tags)
    max_words_va, max_words_te = max(len(w) for w in va_w), max(len(w) for w in te_w)
    y_vb_pad, v_lens = pad_bio_gold(va_yb, max_words_va)
    y_tb_pad, t_lens = pad_bio_gold(te_yb, max_words_te)

    asr_cache = build_or_load_whisper_de_cache(out_dir, te_w, args.whisper_model, device)
    m_idxs = np.asarray(asr_cache["matched_massive_test_indices"], dtype=np.int64)
    asr_words = asr_cache["asr_words"]
    asr_lens = np.asarray([len(w) for w in asr_words], dtype=np.int16)
    max_words_asr = max(int(asr_lens.max()), 1)
    gold_bags_asr = [bio_to_entity_values(te_w[i], np.asarray(te_yb[i], dtype=np.int64), bio_tags) for i in m_idxs]
    y_asr_int = te_yi[m_idxs]

    tokenizer = load_pretrained_local_first(AutoTokenizer, BACKBONE)

    for mode in args.modes:
        for seed in args.seeds:
            npz_path = out_dir / f"speech_massive_de_{mode.lower()}_s{seed}.npz"
            if npz_path.exists():
                print(f"[Phase 5.5C DE {mode} s{seed}] Already exists, skipping.", flush=True)
                continue

            print(f"\n=== [Phase 5.5C | MASSIVE de-DE + Speech-MASSIVE ASR | {mode} | s{seed}] ===", flush=True)
            set_seed(seed)
            model = UnifiedMassiveBIOEncoder(BACKBONE, n_intents=n_intents, n_bio_tags=n_bio, mode=mode, M_is=M_is).to(device)
            ds = MassiveBIODataset(tr_w, tr_yi, tr_yb)
            g = torch.Generator(); g.manual_seed(seed)
            dl = DataLoader(
                ds, batch_size=args.batch_size, shuffle=True, generator=g,
                collate_fn=make_bio_collate(tokenizer, MAX_SUBWORDS),
                num_workers=args.num_workers if sys.platform != "win32" else 0,
                pin_memory=(device.type == "cuda"),
            )
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
            sched = get_cosine_schedule_with_warmup(opt, int(0.1 * len(dl) * args.epochs), len(dl) * args.epochs)
            scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

            best_f1, best_state = -1.0, None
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
                        raise RuntimeError(f"Non-finite loss in MASSIVE de {mode} s{seed} ep={ep}!")
                    if use_scaler:
                        scaler.scale(loss).backward(); scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(opt); scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    sched.step()
                    tot_loss += float(loss.item())
                _, _, va_zf = predict_word_raw_and_fused(model, va_w, tokenizer, n_bio, max_words_va, args.batch_size * 2, device, amp_enabled, amp_dtype)
                vf1, _ = compute_span_f1(np.argmax(va_zf, -1), y_vb_pad, v_lens, bio_tags)
                print(f"  [Ep {ep}/{args.epochs}] loss={tot_loss/len(dl):.4f} | val_f1={vf1:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
                if vf1 > best_f1:
                    best_f1 = vf1
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            model.load_state_dict(best_state)
            te_za, te_raw, te_fus = predict_word_raw_and_fused(model, te_w, tokenizer, n_bio, max_words_te, args.batch_size * 2, device, amp_enabled, amp_dtype)
            asr_za, asr_raw, asr_fus = predict_word_raw_and_fused(model, asr_words, tokenizer, n_bio, max_words_asr, args.batch_size * 2, device, amp_enabled, amp_dtype)

            clean_f1, _ = compute_span_f1(np.argmax(te_fus, -1), y_tb_pad, t_lens, bio_tags)
            asr_f1 = compute_asr_entity_value_f1(asr_words, np.argmax(asr_fus, -1), gold_bags_asr, bio_tags)
            asr_int_acc = 100.0 * float(np.mean(np.argmax(asr_za, 1) == y_asr_int))
            print(f"  [DONE DE {mode} s{seed}] clean_F1={clean_f1:.2f}% | real_ASR_F1={asr_f1:.2f}% | ASR_IntAcc={asr_int_acc:.2f}%", flush=True)

            np.savez_compressed(
                npz_path,
                M_clean=M_is.astype(np.float32),
                bio_tags=np.asarray(bio_tags, dtype=object),
                te_eps_00_za=te_za.astype(np.float32), te_eps_00_zbio_raw=te_raw.astype(np.float32), te_eps_00_zbio_fus=te_fus.astype(np.float32),
                y_test_aux=te_yi, y_test_bio=y_tb_pad, test_lens=t_lens,
                asr_za=asr_za.astype(np.float32), asr_zbio_raw=asr_raw.astype(np.float32), asr_zbio_fus=asr_fus.astype(np.float32),
                asr_lens=asr_lens, y_asr_aux=y_asr_int, matched_massive_test_indices=m_idxs,
            )
            del model
            torch.cuda.empty_cache()

    print("\n=== Phase 5.5C Speech-MASSIVE de-DE Real ASR COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
